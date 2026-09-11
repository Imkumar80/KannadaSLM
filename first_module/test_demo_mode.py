"""
Demo mode: tests real microphone + TEN-VAD with mock encoder,
showing the full pipeline works end-to-end.
"""

import sys
import numpy as np
import sounddevice as sd

import config
from pipeline import VoiceInputPipeline
from encoder_worker import MockSraVaaniEncoder


def test_with_microphone():
    """Attempt to run with real microphone using MOCK encoder."""
    print("\n" + "="*70)
    print("DEMO: Real MICROPHONE + Mock Encoder (no model download needed)")
    print("="*70 + "\n")

    print(f"Config: sample_rate={config.SAMPLE_RATE}Hz  "
          f"VAD hop={config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.1f}ms)  "
          f"SraVaani window={config.SRAVAANI_WINDOW_SAMPLES} samples "
          f"({config.SRAVAANI_LOOKAHEAD_MS}ms lookahead)")
    
    print("\n=== Creating pipeline with MOCK encoder ===")
    encoder = MockSraVaaniEncoder()
    
    print("\n=== Creating pipeline ===")
    pipeline = VoiceInputPipeline(encoder=encoder)
    pipeline.start()

    chunk_samples = int(config.SAMPLE_RATE * 0.02)  # 20ms slices
    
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

    import time
    try:
        # Open microphone stream with callback
        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            blocksize=chunk_samples,
            callback=audio_callback,
        ):
            print("✓ Microphone stream opened successfully")
            print("✓ TEN-VAD loaded and running")
            print("✓ Mock encoder ready (returns fake embeddings for testing)")
            print("✓ Ready to capture audio\n")
            print("Listening (press Ctrl+C to stop)...\n")
            try:
                # Keep the stream open; press Ctrl+C to stop
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
    except Exception as e:
        print(f"\n✗ Microphone error: {e}")
        print("  This is expected if no microphone is available.")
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
    print("DEMO: WAV FILE + Mock Encoder (no mic available)")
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
    print(f"Encoder last latency:       {pipeline.encoder_worker.last_latency_ms:.3f} ms")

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
    
    print("\n" + "="*70)
    print("NEXT STEPS: To use real SraVaani-1.0 model")
    print("="*70)
    print("""
1. Visit: https://huggingface.co/ARTPARK-IISc/SraVaani-1.0
2. Click "Request access" and accept the terms
3. Create HF token: https://huggingface.co/settings/tokens
4. Run: huggingface-cli login
5. Paste your token when prompted
6. Then run: python test_pipeline.py

The code is already set up to use the real model automatically!
""")
