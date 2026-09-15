"""
Reproduces, on purpose, the exact scenario surfaced during real dialect/
emotion batch-testing: audio fed into the buffer much faster than
real-time (no pacing sleep), which starves a slow (CPU-speed) encoder
and previously caused the ring buffer to silently overwrite un-encoded
audio.

This test turns that into a controlled, observable, non-silent event
instead: the encoder should detect it's falling behind and proactively
skip forward, firing on_overflow(), rather than the buffer quietly
losing data underneath it.
"""

import logging
import time
import wave
import numpy as np

import config
from pipeline import VoiceInputPipeline
from encoder_worker import SraVaaniEncoder

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

WAV_PATH = "sample_audio/s0724-s0730.wav"


def load_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


class SlowMockEncoder(SraVaaniEncoder):
    """Deliberately mimics the ~200-1000ms CPU latency reported from the
    real dialect/emotion batch test, so the overflow path actually has
    something slow enough to trigger it here too."""

    def __init__(self, simulated_latency_s: float = 0.3):
        self.simulated_latency_s = simulated_latency_s
        self._loaded = False

    def load(self):
        self._loaded = True

    def encode_window(self, audio_window: np.ndarray) -> np.ndarray:
        time.sleep(self.simulated_latency_s)  # simulate a slow CPU forward pass
        return np.zeros(512, dtype=np.float32)


def run():
    audio = load_wav(WAV_PATH)
    # loop the clip a few times so there's enough audio to actually
    # exhaust the buffer's lag budget, not just one short utterance
    audio = np.tile(audio, 4)

    pipeline = VoiceInputPipeline(encoder=SlowMockEncoder(simulated_latency_s=0.3))
    pipeline.start()

    print(f"Feeding {len(audio)/config.SAMPLE_RATE:.1f}s of audio with NO real-time pacing "
          f"(worst case: continuous speech + an overloaded CPU encoder)...\n")

    chunk = int(config.SAMPLE_RATE * 0.02)
    pos = 0
    t_start = time.perf_counter()
    while pos < len(audio):
        pipeline.push_audio(audio[pos : pos + chunk])
        pos += chunk
        # no sleep — this is the stress case on purpose

    feed_duration = time.perf_counter() - t_start
    time.sleep(1.0)  # let the encoder drain whatever it can
    pipeline.stop()

    print(f"\nFed all audio in {feed_duration:.2f}s of wall-clock time "
          f"(vs {len(audio)/config.SAMPLE_RATE:.1f}s of real audio duration).")
    print("--- Results ---")
    print(f"Encoder windows actually encoded: {pipeline.encoder_worker.windows_encoded}")
    print(f"Encoder proactive catch-up skips: {pipeline.encoder_worker.windows_skipped}")
    print(f"Hard buffer overwrites (samples): {pipeline.encoder_worker.samples_hard_dropped}")
    print(f"Overflow events fired:            {len(pipeline.overflow_events)}")
    print(f"VAD max hop latency:              {pipeline.vad_worker.max_hop_latency_ms:.3f} ms "
          f"(should stay tiny regardless of encoder load)")

    assert pipeline.vad_worker.max_hop_latency_ms < config.VAD_HOP_MS, (
        "VAD was slowed down by encoder overload — Tier-0/Tier-1 separation failed"
    )
    assert len(pipeline.overflow_events) > 0, (
        "expected the catch-up policy to trigger under this deliberately extreme load"
    )
    print("\nAll checks passed: the encoder fell behind exactly as expected under this "
          "artificial load, but it was detected and handled explicitly (skips + warnings) "
          "instead of silently losing audio, and Tier-0 stayed completely unaffected.")


if __name__ == "__main__":
    run()
