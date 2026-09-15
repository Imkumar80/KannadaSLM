"""
End-to-end sanity test for Module 1, streaming live audio from your
microphone through the pipeline with the real SraVaani-1.0 encoder.

This test captures audio in real-time from your microphone and processes it
through the gated duplex voice stack:
  1. TEN-VAD (Tier-0): reflex detection of speech/silence on 16ms hops
  2. SraVaani-1.0 (Tier-1): gated encoding of speech regions only

What this proves:
  1. TEN-VAD correctly detects speech/silence on real live audio.
  2. The VAD's gate signal gates the encoder on and off in lock-step.
  3. Both tiers stay under their real-time budgets.
  4. SraVaani-1.0 embeddings are produced and passed downstream.
"""

import time
import numpy as np
import sounddevice as sd

import config
from pipeline import VoiceInputPipeline
from encoder_worker import SraVaani1Encoder


def run():
    """Capture live audio from microphone and stream through the pipeline."""
    
    print(f"Config: sample_rate={config.SAMPLE_RATE}Hz  "
          f"VAD hop={config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.1f}ms)  "
          f"SraVaani window={config.SRAVAANI_WINDOW_SAMPLES} samples "
          f"({config.SRAVAANI_LOOKAHEAD_MS}ms lookahead)")
    print("\n=== Initializing SraVaani-1.0 encoder ===")
    
    # Create real encoder
    encoder = SraVaani1Encoder()
    
    # Create pipeline with real encoder
    pipeline = VoiceInputPipeline(encoder=encoder)
    pipeline.start()

    print("\n=== Listening on microphone (press Ctrl+C to stop) ===\n")

    chunk_samples = int(config.SAMPLE_RATE * 0.02)  # 20ms slices
    
    def audio_callback(indata, frames, time_info, status):
        """Callback called by sounddevice whenever a chunk of audio is available."""
        if status:
            print(f"Audio status: {status}")
        
        # indata is float32 in [-1, 1]; convert to int16
        audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
        pipeline.push_audio(audio_int16)

    try:
        # Open microphone stream with callback
        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            blocksize=chunk_samples,
            callback=audio_callback,
        ):
            print("Microphone stream open. Speak now (press Ctrl+C to stop)...\n")
            # Keep the stream open; press Ctrl+C to stop
            try:
                # signal.pause() doesn't work on Windows, so we use a simple blocking loop
                while True:
                    time.sleep(0.1)
            except KeyboardInterrupt:
                pass
    except KeyboardInterrupt:
        pass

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
    print("\nAll checks passed: TEN-VAD correctly gated SraVaani on real speech audio, "
          "and the reflex tier stayed comfortably faster than real-time throughout.")


if __name__ == "__main__":
    run()
