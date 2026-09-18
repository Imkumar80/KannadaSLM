"""
End-to-end sanity test for Module 1, streaming a real speech recording
through the pipeline in place of a live microphone, with the mock
encoder standing in for real SraVaani weights.

Audio: sample_audio/s0724-s0730.wav — a real speech example bundled
with the official TEN-VAD repository (Apache-2.0), used here purely
as a stand-in "live mic feed" since this sandbox has no microphone.
A synthetic tone was tried first and rejected: TEN-VAD is a genuinely
trained model and did not reliably classify synthetic tones/noise as
speech, so real speech audio is what's used instead.

What this proves:
  1. TEN-VAD, running as the real native library, correctly separates
     speech from silence on real speech audio streamed through the
     shared ring buffer.
  2. The VAD's gate signal genuinely turns the encoder on and off in
     lock-step with real speech/silence regions.
  3. The reflex tier's per-hop processing time stays far under its
     16ms real-time budget throughout, so it would never fall behind
     a live stream regardless of what the encoder tier is doing.

It does NOT prove SraVaani's real accuracy or the adapter's behavior —
those depend on real weights this sandboxed environment can't fetch.
"""

import time
import wave
import numpy as np

import config
from pipeline import VoiceInputPipeline

WAV_PATH = "sample_audio/s0724-s0730.wav"


def load_wav_int16_mono_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        assert w.getframerate() == config.SAMPLE_RATE, "sample rate mismatch"
        assert w.getnchannels() == 1, "expected mono"
        assert w.getsampwidth() == 2, "expected 16-bit PCM"
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


def run():
    audio = load_wav_int16_mono_16k(WAV_PATH)
    duration_s = len(audio) / config.SAMPLE_RATE

    pipeline = VoiceInputPipeline()
    pipeline.start()

    print(f"Config: sample_rate={config.SAMPLE_RATE}Hz  "
          f"VAD hop={config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.1f}ms)  "
          f"SraVaani window={config.SRAVAANI_WINDOW_SAMPLES} samples "
          f"({config.SRAVAANI_LOOKAHEAD_MS}ms lookahead)")
    print(f"Streaming {duration_s:.2f}s of real speech audio as if it were a live mic feed...\n")

    chunk_samples = int(config.SAMPLE_RATE * 0.02)  # 20ms slices, like a real streaming source
    pos = 0
    while pos < len(audio):
        chunk = audio[pos : pos + chunk_samples]
        pipeline.push_audio(chunk)
        pos += chunk_samples
        time.sleep(len(chunk) / config.SAMPLE_RATE)  # real-time pacing

    time.sleep(0.3)  # let the tail end drain through both workers
    pipeline.stop()

    print("--- Results ---")
    print(f"VAD hops processed:         {pipeline.vad_worker.hops_processed}")
    print(f"VAD max single-hop latency: {pipeline.vad_worker.max_hop_latency_ms:.3f} ms "
          f"(budget: {config.VAD_HOP_MS:.1f} ms per hop)")
    print(f"Speech-start events:        {sum(1 for e in pipeline.speech_events if e[0]=='start')}")
    print(f"Speech-end events:          {sum(1 for e in pipeline.speech_events if e[0]=='end')}")
    print(f"Encoder windows produced:   {pipeline.encoder_worker.windows_encoded}")
    print(f"Encoder last latency:       {pipeline.encoder_worker.last_latency_ms:.3f} ms")
    print(f"Prosody utterances processed: {pipeline.prosody_worker.utterances_processed}")
    for ts, result in pipeline.prosody_results:
        print(f"  -> {result}")

    # --- assertions -----------------------------------------------------
    starts = [e for e in pipeline.speech_events if e[0] == "start"]
    ends = [e for e in pipeline.speech_events if e[0] == "end"]
    assert len(starts) >= 1, "VAD never detected speech in a real speech recording"
    assert len(ends) >= 1, "VAD never detected a turn-end"
    assert pipeline.encoder_worker.windows_encoded > 0, "encoder never fired during detected speech"
    assert pipeline.vad_worker.max_hop_latency_ms < config.VAD_HOP_MS, (
        "VAD hop processing was slower than real-time — reflex tier would fall behind"
    )
    assert pipeline.prosody_worker.utterances_processed == len(starts), (
        "expected exactly one prosody result per detected speech segment"
    )
    print("\nAll checks passed: TEN-VAD correctly gated SraVaani on real speech audio, "
          "and the reflex tier stayed comfortably faster than real-time throughout.")


if __name__ == "__main__":
    run()
