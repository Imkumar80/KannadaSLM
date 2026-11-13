"""
Module 1 orchestrator: raw audio -> shared ring buffer -> {TEN-VAD, SraVaani, Prosody}.

This is the "parallel input capture" component decided on earlier:
one buffer, one writer, three independent readers, VAD-favoring
backpressure, zero awareness in the buffer itself of embeddings or
the LLM downstream.
"""

import time
import sys
import os
import logging
import threading
from collections import deque
import numpy as np

import config
from ring_buffer import AudioRingBuffer
from vad_worker import VadWorker
from encoder_worker import EncoderWorker, SraVaaniEncoder, MockSraVaaniEncoder, SraVaani1Encoder
from prosody_worker import ProsodyWorker

# Make the prosody sub-package importable from the main directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "prosody"))
from infer import MockProsodyDetector  # noqa: E402

logger = logging.getLogger(__name__)


class VoiceInputPipeline:
    def __init__(self, encoder: SraVaaniEncoder = None, prosody_detector=None):
        self.buffer = AudioRingBuffer(config.RING_BUFFER_SAMPLES)
        self.encoder = encoder or MockSraVaaniEncoder()
        self.prosody_detector = prosody_detector or MockProsodyDetector()

        self.encoder_worker = EncoderWorker(
            self.buffer,
            self.encoder,
            on_embedding=self._handle_embedding,
            on_overflow=self._handle_overflow,
        )
        self.prosody_worker = ProsodyWorker(
            self.buffer, self.prosody_detector, on_prosody=self._handle_prosody
        )
        self.vad_worker = VadWorker(
            self.buffer,
            on_speech_start=self._handle_speech_start,
            on_speech_end=self._handle_speech_end,
            on_gate_change=self._handle_gate_change,
        )

        self.embeddings_received = []  # (timestamp, latency_ms) — for demo/inspection only
        self.speech_events = []        # ("start"/"end", timestamp)
        self.overflow_events = []      # (timestamp, lag_ms, skipped_samples)
        self.prosody_results = []      # (timestamp, result_dict)
        self._event_lock = threading.Lock()
        self._speech_start_listeners = []
        self._speech_end_listeners = []
        self._turn_capture_open = False
        self._turn_embedding_windows = deque(maxlen=512)

    def add_speech_start_listener(self, listener):
        """Register a fast, nonblocking listener for confirmed VAD speech-start events."""
        with self._event_lock:
            self._speech_start_listeners.append(listener)

    def add_speech_end_listener(self, listener):
        """Register a fast, nonblocking listener for confirmed VAD speech-end events."""
        with self._event_lock:
            self._speech_end_listeners.append(listener)

    def remove_speech_start_listener(self, listener):
        with self._event_lock:
            self._speech_start_listeners = [
                registered
                for registered in self._speech_start_listeners
                if registered != listener
            ]

    def remove_speech_end_listener(self, listener):
        with self._event_lock:
            self._speech_end_listeners = [
                registered
                for registered in self._speech_end_listeners
                if registered != listener
            ]

    # --- event handlers -----------------------------------------------
    def _handle_gate_change(self, is_open: bool):
        # Both Tier-1 consumers key off the same VAD gate signal —
        # neither one blocks or waits on the other.
        self.encoder_worker.set_gate(is_open)
        self.prosody_worker.set_gate(is_open)

    def _handle_speech_start(self):
        self.speech_events.append(("start", time.perf_counter()))
        with self._event_lock:
            if not self._turn_capture_open:
                self._turn_embedding_windows.clear()
            self._turn_capture_open = True
            listeners = tuple(self._speech_start_listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:
                logger.exception("Speech-start listener failed.")

    def _handle_speech_end(self):
        self.speech_events.append(("end", time.perf_counter()))
        with self._event_lock:
            listeners = tuple(self._speech_end_listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:
                logger.exception("Speech-end listener failed.")

    def _handle_embedding(self, embedding: np.ndarray, latency_ms: float):
        self.embeddings_received.append((time.perf_counter(), latency_ms))
        with self._event_lock:
            if self._turn_capture_open:
                self._turn_embedding_windows.append(np.asarray(embedding).copy())

    def _handle_overflow(self, lag_ms: float, skipped_samples: int):
        self.overflow_events.append((time.perf_counter(), lag_ms, skipped_samples))

    def _handle_prosody(self, result: dict):
        self.prosody_results.append((time.perf_counter(), result))

    def snapshot_turn(self, turn_id: int):
        """Copy and clear captured embedding windows for a completed conversational turn."""
        from backchannel.controller import TurnData

        with self._event_lock:
            if self._turn_embedding_windows:
                windows = np.stack(tuple(self._turn_embedding_windows))
            else:
                windows = np.empty((0,), dtype=np.float32)
            self._turn_embedding_windows.clear()
            self._turn_capture_open = False
        return TurnData(
            turn_id=turn_id,
            embedding_windows=windows,
            prosody=None,
            completed_at=time.monotonic(),
        )

    # --- lifecycle -------------------------------------------------------
    def start(self):
        self.vad_worker.start()
        self.encoder_worker.start()
        self.prosody_worker.start()

    def stop(self):
        self.vad_worker.stop()
        self.encoder_worker.stop()
        self.prosody_worker.stop()

    def push_audio(self, samples: np.ndarray):
        """Feed raw PCM16 mono audio into the shared buffer. This is the
        single write point — swap in a real microphone callback
        (e.g. via `sounddevice.InputStream(callback=...)`) that calls
        this same method; nothing else in the pipeline needs to change."""
        self.buffer.write(samples)
