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
import numpy as np

import config
from ring_buffer import AudioRingBuffer
from vad_worker import VadWorker
from encoder_worker import EncoderWorker, SraVaaniEncoder, MockSraVaaniEncoder, SraVaani1Encoder
from prosody_worker import ProsodyWorker

# Make the prosody sub-package importable from the main directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "prosody"))
from infer import MockProsodyDetector  # noqa: E402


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

    # --- event handlers -----------------------------------------------
    def _handle_gate_change(self, is_open: bool):
        # Both Tier-1 consumers key off the same VAD gate signal —
        # neither one blocks or waits on the other.
        self.encoder_worker.set_gate(is_open)
        self.prosody_worker.set_gate(is_open)

    def _handle_speech_start(self):
        self.speech_events.append(("start", time.perf_counter()))

    def _handle_speech_end(self):
        self.speech_events.append(("end", time.perf_counter()))

    def _handle_embedding(self, embedding: np.ndarray, latency_ms: float):
        self.embeddings_received.append((time.perf_counter(), latency_ms))

    def _handle_overflow(self, lag_ms: float, skipped_samples: int):
        self.overflow_events.append((time.perf_counter(), lag_ms, skipped_samples))

    def _handle_prosody(self, result: dict):
        self.prosody_results.append((time.perf_counter(), result))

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
