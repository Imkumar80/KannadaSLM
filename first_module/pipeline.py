"""
Module 1 orchestrator: raw audio -> shared ring buffer -> {TEN-VAD, SraVaani}.

This is the "parallel input capture" component decided on earlier:
one buffer, one writer, two independent readers, VAD-favoring
backpressure, zero awareness in the buffer itself of embeddings or
the LLM downstream.
"""

import time
import numpy as np

import config
from ring_buffer import AudioRingBuffer
from vad_worker import VadWorker
from encoder_worker import EncoderWorker, SraVaaniEncoder, MockSraVaaniEncoder, SraVaani1Encoder


class VoiceInputPipeline:
    def __init__(self, encoder: SraVaaniEncoder = None):
        self.buffer = AudioRingBuffer(config.RING_BUFFER_SAMPLES)
        self.encoder = encoder or MockSraVaaniEncoder()

        self.encoder_worker = EncoderWorker(
            self.buffer, self.encoder, on_embedding=self._handle_embedding
        )
        self.vad_worker = VadWorker(
            self.buffer,
            on_speech_start=self._handle_speech_start,
            on_speech_end=self._handle_speech_end,
            on_gate_change=self.encoder_worker.set_gate,
        )

        self.embeddings_received = []  # (timestamp, latency_ms) — for demo/inspection only
        self.speech_events = []        # ("start"/"end", timestamp)

    # --- event handlers -----------------------------------------------
    def _handle_speech_start(self):
        self.speech_events.append(("start", time.perf_counter()))

    def _handle_speech_end(self):
        self.speech_events.append(("end", time.perf_counter()))

    def _handle_embedding(self, embedding: np.ndarray, latency_ms: float):
        self.embeddings_received.append((time.perf_counter(), latency_ms))

    # --- lifecycle -------------------------------------------------------
    def start(self):
        self.vad_worker.start()
        self.encoder_worker.start()

    def stop(self):
        self.vad_worker.stop()
        self.encoder_worker.stop()

    def push_audio(self, samples: np.ndarray):
        """Feed raw PCM16 mono audio into the shared buffer. This is the
        single write point — swap in a real microphone callback
        (e.g. via `sounddevice.InputStream(callback=...)`) that calls
        this same method; nothing else in the pipeline needs to change."""
        self.buffer.write(samples)
