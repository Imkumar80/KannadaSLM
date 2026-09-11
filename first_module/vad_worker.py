"""
Tier-0: instant reflex layer.

Runs TEN-VAD over tiny (16ms) hops read continuously off the shared
ring buffer. This thread NEVER touches SraVaani, the adapter, or the
LLM directly — its only job is to (a) detect speech/silence per hop
at native TEN-VAD speed, and (b) raise two events for the rest of the
system to react to:

  on_speech_start()  -> fires as soon as speech is confirmed (barge-in signal)
  on_speech_end()    -> fires once confirmed silence follows speech
                         (turn-end signal -> anticipatory prefetch trigger
                         for Tier-1, per the project's existing design)

This worker is the one thread in the system that must never be starved.
It is given its own OS thread and, unlike the encoder worker, never
waits on anything except "is there a new 16ms hop yet" — it does not
wait on SraVaani, the adapter, or any downstream consumer.
"""

import threading
import time
import numpy as np
from ten_vad import TenVad

import config
from ring_buffer import AudioRingBuffer


class VadWorker:
    def __init__(
        self,
        ring_buffer: AudioRingBuffer,
        on_speech_start=None,
        on_speech_end=None,
        on_gate_change=None,
    ):
        self._buf = ring_buffer
        self._vad = TenVad(hop_size=config.VAD_HOP_SIZE, threshold=config.VAD_THRESHOLD)
        self._on_speech_start = on_speech_start or (lambda: None)
        self._on_speech_end = on_speech_end or (lambda: None)
        self._on_gate_change = on_gate_change or (lambda is_open: None)

        self._cursor = self._buf.new_cursor()
        self._speaking = False
        self._consec_speech = 0
        self._consec_silence = 0

        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="TEN-VAD-Tier0", daemon=True)

        # Latest state, readable by other threads without blocking this one.
        self.last_probability = 0.0
        self.is_speaking = False
        self.hops_processed = 0
        self.max_hop_latency_ms = 0.0

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=2.0)

    def _run(self):
        hop = config.VAD_HOP_SIZE
        while not self._stop_event.is_set():
            # Blocking read, but only ever waits for 16ms of new audio —
            # this is the single wait point in the whole reflex path.
            samples, self._cursor, dropped = self._buf.read(
                self._cursor, hop, block=True, timeout=0.5
            )
            if samples is None:
                continue  # timed out waiting for audio; loop and check stop flag

            t0 = time.perf_counter()
            probability, flag = self._vad.process(samples)
            hop_latency_ms = (time.perf_counter() - t0) * 1000.0

            self.last_probability = probability
            self.hops_processed += 1
            self.max_hop_latency_ms = max(self.max_hop_latency_ms, hop_latency_ms)

            is_speech_hop = bool(flag)
            if is_speech_hop:
                self._consec_speech += 1
                self._consec_silence = 0
            else:
                self._consec_silence += 1
                self._consec_speech = 0

            if not self._speaking and self._consec_speech >= config.VAD_ONSET_HOPS:
                self._speaking = True
                self.is_speaking = True
                self._on_gate_change(True)
                self._on_speech_start()

            elif self._speaking and self._consec_silence >= config.VAD_OFFSET_HOPS:
                self._speaking = False
                self.is_speaking = False
                self._on_gate_change(False)
                self._on_speech_end()
