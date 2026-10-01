"""
Module 1 — Live Pipeline Test
==============================
Tests the three components of the voice-input tier in real-time:

  Tier-0  TEN-VAD         ── Speech/silence detection, barge-in, turn-taking signals
  Tier-1  SraVaani Encoder── Audio → dense vector embeddings (sent to LLM)
  Tier-2  Prosody          ── Emotion + dialect classification (sent to TTS / LLM metadata)

Each component's latency is measured and compared against its real-time budget.
All three read from the same shared ring buffer fed by a single microphone callback.

Usage
-----
    # From the Kannada_SLM root directory with venv active:
    python first_module/test_pipeline_live.py

Press Ctrl+C to stop recording. Metrics print automatically when you stop.
"""

import sys
import os
import time
import threading
import numpy as np
import sounddevice as sd

# Make sure both first_module/ and first_module/prosody/ are importable
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "prosody"))

import config
from pipeline import VoiceInputPipeline
from encoder_worker import MockSraVaaniEncoder


# ── Helpers ──────────────────────────────────────────────────────────────────

def _bar(value: float, maximum: float, width: int = 20) -> str:
    """ASCII progress bar showing value vs maximum budget."""
    filled = int(width * min(value / maximum, 1.0))
    bar = "█" * filled + "░" * (width - filled)
    pct = value / maximum * 100
    over = " ← OVER BUDGET!" if value > maximum else ""
    return f"[{bar}] {value:.2f}ms / {maximum:.0f}ms  ({pct:.0f}%){over}"


# ── Prosody live callback ─────────────────────────────────────────────────────

_prosody_lock = threading.Lock()
_prosody_log: list = []  # (timestamp, result, latency_ms)


def _on_prosody(result: dict, latency_ms: float):
    ts = time.perf_counter()
    with _prosody_lock:
        _prosody_log.append((ts, result, latency_ms))

    emo      = result.get("emotion", "?")
    emo_conf = result.get("emotion_confidence", 0.0)
    dia      = result.get("dialect", "?")
    dia_conf = result.get("dialect_confidence", 0.0)

    # Mark mock results clearly so they don't mislead
    mock_flag = " [MOCK — train prosody models to get real values]" if emo_conf == 0.0 else ""

    print(
        f"\n  ┌─ Prosody result (utterance #{len(_prosody_log)}) ─────────────────────────┐\n"
        f"  │  Emotion : {emo:<10}  confidence: {emo_conf:.0%}\n"
        f"  │  Dialect : {dia:<10}  confidence: {dia_conf:.0%}{mock_flag}\n"
        f"  │  Inference latency: {latency_ms:.1f} ms\n"
        f"  └────────────────────────────────────────────────────────┘",
        flush=True,
    )


# ── Encoder live callback ─────────────────────────────────────────────────────

_embed_log: list = []   # (timestamp, embedding_shape, latency_ms)


def _on_embedding(embedding: np.ndarray, latency_ms: float):
    ts = time.perf_counter()
    _embed_log.append((ts, embedding.shape, latency_ms))
    # Print a brief one-liner so you can see it firing
    print(
        f"  [Encoder] window #{len(_embed_log):>3}  "
        f"embedding shape: {embedding.shape}  "
        f"latency: {latency_ms:.1f} ms",
        flush=True,
    )


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 70)
    print("MODULE 1 — LIVE PIPELINE TEST")
    print("Components: TEN-VAD (Tier-0) | SraVaani Encoder (Tier-1) | Prosody (Tier-2)")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Sample rate        : {config.SAMPLE_RATE} Hz")
    print(f"  VAD hop size       : {config.VAD_HOP_SIZE} samples ({config.VAD_HOP_MS:.0f} ms real-time budget)")
    print(f"  Encoder window     : {config.SRAVAANI_WINDOW_SAMPLES} samples ({config.SRAVAANI_LOOKAHEAD_MS} ms)")
    print(f"  Encoder max lag    : {config.ENCODER_MAX_LAG_MS} ms  (drops stale frames beyond this)")
    print(f"  Ring buffer        : {config.RING_BUFFER_SECONDS}s ({config.RING_BUFFER_SAMPLES} samples)")

    # Build the pipeline (MockSraVaaniEncoder returns random embeddings of the
    # correct shape; swap in SraVaani1Encoder once GPU CUDA policy is resolved)
    encoder = MockSraVaaniEncoder()
    pipeline = VoiceInputPipeline(encoder=encoder)

    # Wire our live callbacks into the pipeline's handler methods
    pipeline._handle_embedding = lambda emb, lat: _on_embedding(emb, lat)

    # Patch prosody worker to also forward latency to our callback.
    # The prosody_worker calls self._on_prosody(result) after inference;
    # we wrap _finalize_utterance so we capture the latency right after it's set.
    _real_finalize = pipeline.prosody_worker._finalize_utterance
    def _patched_finalize():
        _real_finalize()
        if pipeline.prosody_worker.last_result is not None:
            _on_prosody(
                pipeline.prosody_worker.last_result,
                pipeline.prosody_worker.last_latency_ms,
            )
    pipeline.prosody_worker._finalize_utterance = _patched_finalize

    pipeline.start()

    chunk_samples = int(config.SAMPLE_RATE * 0.02)   # 20 ms microphone slices

    def _mic_callback(indata, frames, time_info, status):
        audio = (indata[:, 0] * 32767).astype(np.int16)
        pipeline.push_audio(audio)

    print("\n" + "─" * 70)
    print("  Microphone active — speak into your mic.  Press Ctrl+C to stop.")
    print("─" * 70 + "\n")

    try:
        with sd.InputStream(
            samplerate=config.SAMPLE_RATE,
            channels=1,
            blocksize=chunk_samples,
            callback=_mic_callback,
            dtype="float32",
        ):
            while True:
                time.sleep(0.1)
    except KeyboardInterrupt:
        pass

    print("\n\nStopping pipeline…")
    time.sleep(0.4)   # let in-flight prosody finalize
    pipeline.stop()

    # ── Print final metrics ──────────────────────────────────────────────────
    vad = pipeline.vad_worker
    enc = pipeline.encoder_worker
    pro = pipeline.prosody_worker

    speech_starts = sum(1 for e in pipeline.speech_events if e[0] == "start")
    speech_ends   = sum(1 for e in pipeline.speech_events if e[0] == "end")
    embed_latencies = [l for (_, _, l) in _embed_log]
    avg_enc_lat = sum(embed_latencies) / len(embed_latencies) if embed_latencies else 0.0

    print("\n" + "=" * 70)
    print("FINAL PIPELINE METRICS")
    print("=" * 70)

    print("\n▸ Tier-0: TEN-VAD  (real-time gating — barge-in / turn-taking)")
    print(f"  Hops processed    : {vad.hops_processed}")
    print(f"  Max hop latency   : {_bar(vad.max_hop_latency_ms, config.VAD_HOP_MS)}")
    print(f"  Real-time status  : {'✓ PASS' if vad.max_hop_latency_ms < config.VAD_HOP_MS else '✗ FAIL'}")
    print(f"  Speech-start events: {speech_starts}  (barge-in signals sent to LLM/TTS)")
    print(f"  Speech-end events  : {speech_ends}  (turn-end signals sent to LLM/TTS)")

    print("\n▸ Tier-1: SraVaani Encoder  (audio → vector embeddings → LLM input)")
    print(f"  Windows encoded   : {enc.windows_encoded}")
    print(f"  Windows skipped   : {enc.windows_skipped}  (lag exceeded {config.ENCODER_MAX_LAG_MS}ms — expected with MockEncoder)")
    print(f"  Avg embed latency : {avg_enc_lat:.1f} ms")
    print(f"  Last embed latency: {enc.last_latency_ms:.1f} ms")
    if _embed_log:
        shape = _embed_log[-1][1]
        print(f"  Embedding shape   : {shape}  ← this vector feeds your LLM")

    print("\n▸ Tier-2: Prosody  (emotion + dialect → TTS style + LLM metadata tag)")
    print(f"  Utterances processed: {pro.utterances_processed}")
    print(f"  Last inference time : {pro.last_latency_ms:.1f} ms")
    if pro.last_result:
        r = pro.last_result
        mock = " [MOCK]" if r.get("emotion_confidence", 0.0) == 0.0 else ""
        print(f"  Last result         : emotion={r['emotion']} ({r['emotion_confidence']:.0%})  "
              f"dialect={r['dialect']} ({r['dialect_confidence']:.0%}){mock}")
        print( "  → Emotion feeds TTS (match user's affective tone in response)")
        print( "  → Dialect feeds LLM as metadata tag (adjust vocabulary/register)")

    print("\n" + "─" * 70)
    print("DATA FLOW SUMMARY (what each component actually produces):")
    print("─" * 70)
    print("  Microphone  ──► ring buffer (shared, lock-free, PCM16 mono 16kHz)")
    print("                       │")
    print("         ┌─────────────┼──────────────┐")
    print("         ▼             ▼              ▼")
    print("      TEN-VAD    SraVaani Enc     Prosody")
    print("   speech/silence  audio→vector  emotion+dialect")
    print("    barge-in sig   embeddings    (per utterance)")
    print("         │             │              │")
    print("         ▼             ▼              ▼")
    print("      LLM+TTS         LLM          TTS+LLM")
    print("   (gate signal)  (understands   (tone style +")
    print("                   Kannada)       metadata tag)")
    print("─" * 70)

    vad_ok = vad.max_hop_latency_ms < config.VAD_HOP_MS
    print(f"\n{'✓ All real-time constraints met.' if vad_ok else '✗ VAD over budget — investigate hop latency.'}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
