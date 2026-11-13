"""
Test runner that either uses real microphone or falls back to WAV file demo.
"""

import sys
import numpy as np
import sounddevice as sd

import config
from pipeline import VoiceInputPipeline
from encoder_worker import SraVaani1Encoder, MockSraVaaniEncoder

# The mic callback was firing every 20ms (320 samples), which on Windows
# gave the OS audio driver almost no slack whenever the Python side got
# briefly held up (e.g. by the GPU encoder thread's calls) — that's what
# produced the repeated "Audio status: input overflow" messages. Firing
# less often, with a bigger buffer per callback, doesn't change VAD's own
# read granularity at all (it reads fixed 16ms hops off the ring buffer
# independently of how audio arrives), so this is a free fix with no
# downside to Tier-0's real latency.
MIC_BLOCKSIZE_SAMPLES = 2048  # ~128ms per callback, down from ~20ms


def test_with_microphone():
    """Attempt to run with real microphone."""
    print("\n" + "="*70)
    print("Testing with REAL MICROPHONE + SraVaani-1.0 Encoder")
    print("="*70 + "\n")

    print(f"Config: sample_rate={config.SAMPLE_RATE}Hz  "
          f"VAD hop={config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.1f}ms)  "
          f"SraVaani window={config.SRAVAANI_WINDOW_SAMPLES} samples "
          f"({config.SRAVAANI_LOOKAHEAD_MS}ms lookahead)")

    import time

    # Everything from here down — loading SraVaani, starting the pipeline,
    # AND opening the mic — is one fallback unit. Previously only the mic
    # line was wrapped, so a missing GPU/torch/model directory crashed the
    # whole script instead of falling back, even though that's exactly the
    # situation this fallback exists for.
    try:
        print("\n=== Initializing SraVaani-1.0 encoder ===")
        encoder = SraVaani1Encoder()

        print("\n=== Creating pipeline ===")
        pipeline = VoiceInputPipeline(encoder=encoder)
        pipeline.start()

        def audio_callback(indata, frames, time_info, status):
            """Callback called by sounddevice whenever a chunk of audio is available."""
            if status:
                print(f"Audio status: {status}")

            # indata is float32 in [-1, 1]; convert to int16
            audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
            pipeline.push_audio(audio_int16)

        print("\n" + "="*70)
        print("Microphone test: Speak now (press Ctrl+C to stop)")
        print("="*70 + "\n")

        # latency='high' gives the OS driver a bigger internal buffer before
        # it needs our callback serviced — the encoder's GPU calls and the
        # print() calls above can occasionally hold the GIL for a few ms,
        # and 'high' latency is what gives the mic driver room to absorb
        # that without overflowing. This trades a small amount of extra
        # end-to-end delay for reliability, worth it here since the
        # encoder's own latency already dominates the budget anyway.
        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            blocksize=MIC_BLOCKSIZE_SAMPLES,
            latency="high",
            callback=audio_callback,
        ):
            print("✓ Microphone stream opened successfully")
            print(f"✓ Ready to capture audio (blocksize={MIC_BLOCKSIZE_SAMPLES} samples "
                  f"~{1000*MIC_BLOCKSIZE_SAMPLES/config.SAMPLE_RATE:.0f}ms, latency=high)\n")
            print("Listening (press Ctrl+C to stop)...\n")
            try:
                # Keep the stream open; press Ctrl+C to stop
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
    except Exception as e:
        print(f"\n✗ Could not run the real microphone + SraVaani-1.0 path: {e}")
        print("  (This can be a missing mic, missing GPU/torch, or a missing "
              "model checkpoint — any of those falls back the same way.)")
        print("  Falling back to WAV file demo...\n")
        return False

    print("\n\nMicrophone stream closed.")
    time.sleep(0.3)  # let the tail end drain through both workers
    pipeline.stop()

    print_results(pipeline)
    return True


def test_with_wav_fallback():
    """Fall back to WAV file streaming for demo."""
    print("\n" + "="*70)
    print("Testing with WAV FILE + MockSraVaaniEncoder (Demo Mode)")
    print("="*70 + "\n")

    import wave
    
    WAV_PATH = "sample_audio/s0724-s0730.wav"

    def load_wav_int16_mono_16k(path: str) -> np.ndarray:
        with wave.open(path, "rb") as w:
            assert w.getframerate() == config.SAMPLE_RATE, "sample rate mismatch"
            assert w.getnchannels() == 1, "expected mono"
            assert w.getsampwidth() == 2, "expected 16-bit PCM"
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16)

    audio = load_wav_int16_mono_16k(WAV_PATH)
    duration_s = len(audio) / config.SAMPLE_RATE

    print(f"Config: sample_rate={config.SAMPLE_RATE}Hz  "
          f"VAD hop={config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.1f}ms)  "
          f"SraVaani window={config.SRAVAANI_WINDOW_SAMPLES} samples "
          f"({config.SRAVAANI_LOOKAHEAD_MS}ms lookahead)")
    
    print(f"\n=== Using Mock Encoder (no real model needed) ===")
    encoder = MockSraVaaniEncoder()
    
    print(f"\n=== Creating pipeline ===")
    pipeline = VoiceInputPipeline(encoder=encoder)
    pipeline.start()

    print(f"\nStreaming {duration_s:.2f}s of speech audio...\n")

    import time
    chunk_samples = int(config.SAMPLE_RATE * 0.02)  # 20ms slices
    pos = 0
    while pos < len(audio):
        chunk = audio[pos : pos + chunk_samples]
        pipeline.push_audio(chunk)
        pos += chunk_samples
        time.sleep(len(chunk) / config.SAMPLE_RATE)  # real-time pacing

    time.sleep(0.3)  # let the tail end drain through both workers
    pipeline.stop()

    print_results(pipeline)


def print_results(pipeline):
    """Print and validate results."""
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"VAD hops processed:         {pipeline.vad_worker.hops_processed}")
    print(f"VAD max single-hop latency: {pipeline.vad_worker.max_hop_latency_ms:.3f} ms "
          f"(budget: {config.VAD_HOP_MS:.1f} ms per hop)")
    print(f"Speech-start events:        {sum(1 for e in pipeline.speech_events if e[0]=='start')}")
    print(f"Speech-end events:          {sum(1 for e in pipeline.speech_events if e[0]=='end')}")
    print(f"Encoder windows produced:   {pipeline.encoder_worker.windows_encoded}")

    # Real distribution, not just the last sample — a single "last latency"
    # number can be a one-off GPU warm-up spike (now mitigated by
    # EncoderWorker.start() calling encoder.warmup() before this loop even
    # begins) or an outlier in either direction. This is what actually
    # tells you whether GPU is helping.
    stats = pipeline.encoder_worker.latency_stats()
    if stats["count"]:
        print(f"Encoder latency (ms):       mean={stats['mean_ms']:.1f}  "
              f"median={stats['median_ms']:.1f}  p95={stats['p95_ms']:.1f}  "
              f"max={stats['max_ms']:.1f}  min={stats['min_ms']:.1f}")
    print(f"Encoder proactive skips:    {pipeline.encoder_worker.windows_skipped}")

    # --- assertions -----------------------------------------------------
    starts = [e for e in pipeline.speech_events if e[0] == "start"]
    ends = [e for e in pipeline.speech_events if e[0] == "end"]
    
    try:
        assert len(starts) >= 1, "VAD never detected speech"
        assert len(ends) >= 1, "VAD never detected a turn-end"
        assert pipeline.encoder_worker.windows_encoded > 0, "encoder never fired during detected speech"
        assert pipeline.vad_worker.max_hop_latency_ms < config.VAD_HOP_MS, (
            "VAD hop processing was slower than real-time"
        )
        print("\n✓ All checks passed!")
        return True
    except AssertionError as e:
        print(f"\n✗ Assertion failed: {e}")
        return False


if __name__ == "__main__":
    success = test_with_microphone()
    if not success:
        test_with_wav_fallback()