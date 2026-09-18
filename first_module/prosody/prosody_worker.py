"""
Tier-2: prosody / accent-and-emotion detection.

Design note — why this worker is structured differently from
encoder_worker.py: SraVaani needs short, fixed-size windows for
low-latency incremental understanding. Emotion and dialect are
properties of an entire spoken utterance, not any single 480ms slice
of it, so this worker accumulates audio for the FULL duration of a
VAD-detected speech segment (from speech-start to speech-end) and
only runs the classifiers once, at the end, on the complete utterance.

This also sidesteps a real constraint: the shared ring buffer is only
sized to comfortably hold SraVaani's lookahead window (~480ms-1s), not
a multi-second utterance. Rather than growing the shared buffer just
for this one consumer, this worker keeps its own small in-memory list
of chunks while speech is ongoing, independent of the ring buffer's
capacity — it still reads from the same shared buffer as everyone
else, just continuously and cheaply (no model inference) while
talking, with the actual classification work deferred to speech-end.
"""

import threading
import time
import logging
import numpy as np

import config
from ring_buffer import AudioRingBuffer

logger = logging.getLogger("voice_stack.prosody")


class ProsodyWorker:
    def __init__(self, ring_buffer: AudioRingBuffer, detector, on_prosody=None,
                 poll_chunk_samples: int = None, max_utterance_seconds: float = 20.0):
        self._buf = ring_buffer
        self._detector = detector
        self._on_prosody = on_prosody or (lambda result: None)
        self._chunk = poll_chunk_samples or int(config.SAMPLE_RATE * 0.1)  # 100ms polling
        self._max_utterance_samples = int(config.SAMPLE_RATE * max_utterance_seconds)

        self._cursor = self._buf.new_cursor()
        self._gate_open = threading.Event()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="Prosody-Tier2", daemon=True)

        self._accumulated = []   # list of int16 chunks for the in-progress utterance
        self._accumulated_len = 0
        self._was_open = False

        self.utterances_processed = 0
        self.last_result = None
        self.last_latency_ms = 0.0

    def set_gate(self, is_open: bool):
        """Wire this to the same VAD gate-change signal encoder_worker uses —
        speech-start opens the gate, speech-end closes it and this worker
        treats closing as 'utterance complete, go classify it now'."""
        if is_open:
            self._gate_open.set()
        else:
            self._gate_open.clear()

    def start(self):
        self._detector.load()
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def _finalize_utterance(self):
        if not self._accumulated:
            return
        audio = np.concatenate(self._accumulated)
        self._accumulated = []
        self._accumulated_len = 0

        t0 = time.perf_counter()
        try:
            result = self._detector.predict(audio, sr=config.SAMPLE_RATE)
        except Exception as e:  # noqa: BLE001
            logger.warning("Prosody detection failed on a %.2fs utterance: %s",
                            len(audio) / config.SAMPLE_RATE, e)
            return
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self.utterances_processed += 1
        self.last_result = result
        self.last_latency_ms = latency_ms
        self._on_prosody(result)

    def _run(self):
        while not self._stop_event.is_set():
            is_open = self._gate_open.is_set()

            if is_open and not self._was_open:
                # Speech just started — begin a fresh accumulation, and make
                # sure we start reading from exactly "now", not stale backlog.
                self._cursor = self._buf.write_position()
                self._accumulated = []
                self._accumulated_len = 0

            if not is_open and self._was_open:
                # Speech just ended — this utterance is complete, classify it.
                self._finalize_utterance()

            self._was_open = is_open

            if not is_open:
                time.sleep(0.05)
                continue

            samples, self._cursor, dropped = self._buf.read(
                self._cursor, self._chunk, block=True, timeout=0.2
            )
            if samples is None:
                continue
            self._accumulated.append(samples)
            self._accumulated_len += len(samples)

            if self._accumulated_len >= self._max_utterance_samples:
                logger.warning(
                    "Utterance exceeded %.0fs without a speech-end — "
                    "finalizing early to avoid unbounded memory growth.",
                    self._max_utterance_samples / config.SAMPLE_RATE,
                )
                self._finalize_utterance()
