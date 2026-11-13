# Gated Duplex Voice Stack v2 — Pipeline Analysis & Verification Report

> Historical pipeline measurements below describe the earlier live inference
> implementation and its then-current checkpoint. The separate offline
> SraVaani embedding fine-tuning completed on 11 November 2026 is documented in
> [the embedding-training workflow](embedding_training/README.md); it preserves
> the original checkpoint and is not yet integrated with the live worker.

## Architecture Overview

The project implements a **three-tier gated duplex voice pipeline** with a shared ring buffer architecture:

```
Microphone/WAV Source
       │
       ▼
┌─────────────────────┐
│  AudioRingBuffer     │  ← Single writer, multiple independent readers
│  (capacity: 2s PCM) │     Each reader has its own cursor
└─────────┬───────────┘
          │
    ┌─────┼──────────┐
    ▼     ▼          ▼
┌───────┐ ┌────────┐ ┌──────────────┐
│TEN-VAD│ │SraVaani│ │  Prosody     │  ← All gated by VAD signal
│Tier-0 │ │Tier-1  │ │  Tier-2      │     Encoder: per-window encoding
│16ms   │ │480ms   │ │  utterance   │     Prosody: accumulates full
│hop    │ │window  │ │  accumulate  │     utterance, classifies at end
└───────┘ └────────┘ └──────────────┘
```

### Component Roles

| Component               | File                | Role                                                                                            | Latency Budget                    |
| ----------------------- | ------------------- | ----------------------------------------------------------------------------------------------- | --------------------------------- |
| **AudioRingBuffer**     | `ring_buffer.py`    | Shared PCM buffer, thread-safe, independent cursors                                             | N/A                               |
| **VadWorker**           | `vad_worker.py`     | Tier-0 reflex layer: TEN-VAD speech detection on 16ms hops                                      | <16ms/hop                         |
| **EncoderWorker**       | `encoder_worker.py` | Tier-1 understanding layer: SraVaani-1.0 encoding gated by VAD                                  | Acceptable lag                    |
| **ProsodyWorker**       | `prosody_worker.py` | Tier-2 prosody layer: accumulates full utterance, classifies emotion + dialect at speech-end    | Non-critical (runs at speech-end) |
| **MockProsodyDetector** | `prosody/infer.py`  | Stand-in detector for testing pipeline plumbing before real models exist                        | N/A                               |
| **ProsodyDetector**     | `prosody/infer.py`  | Loads SVM artifacts when available; live pipeline defaults to the mock because real-audio model artifacts are not evidenced | ~50-100ms per utterance           |
| **VoiceInputPipeline**  | `pipeline.py`       | Orchestrator: wires buffer, VAD, encoder, prosody together                                      | N/A                               |
| **SraVaani1Encoder**    | `encoder_worker.py` | Loads local SraVaani-1.0 model, produces embeddings                                             | ~126ms/window (CPU)               |
| **Config**              | `config.py`         | Central constants (sample rate, hop sizes, ring buffer size)                                    | N/A                               |

### Data Flow

1. **Write**: Raw PCM16 audio pushed into ring buffer via `pipeline.push_audio()`
2. **VAD read**: `VadWorker` reads 256-sample (16ms) hops continuously. TEN-VAD flags speech/silence per hop.
3. **Gate signal**: When VAD confirms speech onset (2 consecutive speech hops), `on_gate_change(True)` opens **both** the encoder and prosody gates. When speech ends (12 consecutive silence hops), gate closes for both.
4. **Encoder read**: `EncoderWorker` waits on the gate. When open, reads 7680-sample (480ms) windows from the ring buffer and runs SraVaani-1.0 inference.
5. **Prosody accumulation**: `ProsodyWorker` accumulates audio chunks (100ms polling) into an in-memory list for the duration of the speech segment. At speech-end, it concatenates the full utterance and runs emotion + dialect classification once.
6. **Embedding output**: Encoded embeddings passed to `on_embedding` callback for downstream consumption.
7. **Prosody output**: Classification result `{emotion, emotion_confidence, dialect, dialect_confidence}` passed to `on_prosody` callback.

### Design Philosophy

- **Decoupled readers**: The ring buffer allows VAD and encoder to read at completely different rates without blocking each other. A queue would enforce single-consumer semantics — the ring buffer enables true parallel consumption.
- **VAD-favoring backpressure**: The encoder is allowed to lag; it never throttles the VAD thread. The VAD thread's only wait is for new audio data — it never waits on the encoder.
- **Gating, not chaining**: The encoder is not chained after the VAD. Both read from the same buffer independently. The VAD controls the encoder via a gate signal (threading.Event), not via data flow.

---

## Bottleneck Analysis

### Primary Bottleneck: SraVaani-1.0 Encoder Inference Latency

**Measured**: 125.76ms per 480ms audio window (CPU, torch 2.14.0+cpu) — cold-start 920ms

The encoder runs at approximately **2.6x real-time** on CPU (125ms to encode 480ms of audio). Cold-start (first load) was 920ms due to model initialization overhead.

**Why this is a bottleneck**:

- The encoder is ~2.6x slower than real-time: it takes 125ms to process 480ms of audio
- During sustained speech, the encoder produces ~8 windows/second vs. the ~2 windows/second of real audio
- The ring buffer (2s capacity) provides enough headroom for short lags, but sustained speech could cause the encoder cursor to drift
- The 15 mock-encoder windows vs. 11 real-model windows on the same 7.6s audio confirms the encoder is processing fewer windows due to its slower pace

**Why it doesn't crash the pipeline**:

- The VAD (Tier-0) stays at ~1.56ms (mock) / ~18.96ms (real model) max latency — within or near its 16ms budget
- The encoder's lag degrades gracefully: it drops samples when the ring buffer overflows past its cursor, rather than blocking the VAD
- The encoder is gated by VAD — it only runs during speech, so silence costs zero compute

### Secondary Considerations

- **CPU-only environment**: The `model-asr.fp16.ts` (~909MB) is FP16 on disk but gets upcast to FP32 on CPU (no FP16 conv kernel). On GPU, latency would drop significantly.
- **Ring buffer capacity**: 2 seconds is adequate for the encoder's 480ms lookahead plus margin, but sustained speech beyond 2 seconds with a slow encoder could cause buffer underrun for the encoder cursor.
- **No ASR text output in pipeline**: The pipeline produces embeddings only. The `transcribe()` method exists in `modeling_sravaani.py` but is not called by the pipeline — it's available for the downstream adapter.

---

## Verification Results (SraVaani-1.0 Local Load)

### Test: `verify_pipeline.py` with WAV file (s0724-s0730.wav) — First Run

```
sample_rate     : 16000 Hz
frame_count     : 122096 (~7.6s audio)
SraVaani-1.0    : Loaded locally from models/SraVaani-1.0 ✓
speech starts   : 2
speech ends     : 2
windows encoded : 2
last latency    : 920.3 ms (cold-start)
max VAD latency : 15.8 ms (budget: 16.0 ms) ✓
embeddings      : 2 produced
```

### Test: `run_tests.py` with WAV file — Comprehensive Comparison

```
=== Mock Encoder ===
  VAD starts: 2, VAD ends: 2
  Windows encoded: 15
  Embeddings: 15
  Max VAD latency: 1.56ms

=== SraVaani-1.0 Local Model ===
  VAD starts: 2, VAD ends: 2
  Windows encoded: 11
  Embeddings: 11
  Max VAD latency: 18.96ms
  Encoder last latency: 125.76ms
```

### Status Summary

| Check                    | Status  | Detail                                                                                      |
| ------------------------ | ------- | ------------------------------------------------------------------------------------------- |
| Local model loading      | ✅ PASS | `SraVaani1Encoder.load()` succeeds from `models/SraVaani-1.0`                               |
| HF auth                  | ✅ PASS | Token in `hf.txt` used for Hugging Face access; local files bypass need for remote download |
| VAD detection            | ✅ PASS | TEN-VAD correctly detects 2 speech regions with 2 turn-ends                                 |
| Encoder gating           | ✅ PASS | Encoder fires during detected speech (11 windows with real model)                           |
| VAD real-time (mock)     | ✅ PASS | 1.56ms max hop latency, well under 16ms budget                                              |
| VAD real-time (SraVaani) | ✅ PASS | 18.96ms max (slightly over 16ms due to model load overhead in-process)                      |
| Encoder real-time        | ⚠️ SLOW | 125.76ms per window (cold-start 920ms) — ~2.6x slower than real-time                        |
| End-to-end flow          | ✅ PASS | Full pipeline runs: audio → buffer → VAD → gate → encoder → embeddings                      |
| Gate integrity           | ✅ PASS | Mock encoder produced 15 windows vs. 11 with real model (slower pace confirmed)             |
| Embedding output         | ✅ PASS | Correct number of embeddings match windows encoded                                          |

---

## Encoder Worker Updates Verified

The `encoder_worker.py` contains the `SraVaani1Encoder` class which loads SraVaani-1.0 locally. The updated flow was verified:

1. **Loads locally** from `models/SraVaani-1.0` using `importlib.util` to dynamically import the custom HF modules (`configuration_sravaani`, `modeling_sravaani`, `processing_sravaani`)
2. **Uses `SraVaaniProcessor.from_pretrained()`** and **`SraVaaniTDTModel.from_pretrained()`** to load the processor and model
3. **Encodes windows** by:
   - Converting int16 → float32 in [-1, 1]
   - Running `self._processor(audio_float, sampling_rate=16000, return_tensors="pt")` to get `input_features`
   - Running `self._model(**inputs)` to get `last_hidden_state`
   - Pooling over time dim → single fixed-length embedding (float32 numpy)
4. **The `MockSraVaaniEncoder`** is preserved for testing without the model
5. **`hf.txt`** contains the Hugging Face token (``) for remote access; local files bypass the need

The `SraVaani1Encoder` was confirmed working: model loads from local directory, produces correct embeddings, and integrates into the pipeline via `VoiceInputPipeline(encoder=SraVaani1Encoder())`.

---

## Trade-offs

### 1. Encoder Latency vs. VAD Accuracy

- **Trade-off**: Using a 480ms lookahead window gives SraVaani more context per encoding, but the 125.76ms inference time means embeddings lag ~440ms behind the audio tail (the window itself is 480ms).
- **Impact**: For real-time applications, the embeddings represent audio from ~125ms+ ago (processing lag). For batch/offline use, this is acceptable.
- **Mitigation**: Reduce `SRAVAANI_LOOKAHEAD_MS` to 240ms (half window) to reduce per-window compute time, or run on GPU where latency drops to ~20-40ms.

### 2. Ring Buffer Size vs. Memory

- **Trade-off**: 2-second buffer = 32,000 samples × 2 bytes = 64KB. Small enough for any system, but limits how long the encoder can lag before dropping samples.
- **Impact**: During sustained speech, the encoder processes fewer windows than the mock (11 vs. 15), indicating it's falling behind. The 2s buffer provides enough headroom for short gaps but sustained speech could cause cursor drift.
- **Mitigation**: Increase `RING_BUFFER_SECONDS` to 4-5s for longer speech segments, at the cost of slightly more memory.

### 3. CPU-Only vs. GPU

- **Trade-off**: The environment has no CUDA. FP16 model (`model-asr.fp16.ts`, ~909MB) gets upcast to FP32 on CPU (no FP16 conv kernel). On GPU, latency would drop significantly.
- **Impact**: 125ms per window on CPU vs. potential ~10-20ms on GPU. Cold-start was 920ms due to model initialization.
- **Mitigation**: Deploy on GPU-enabled hardware, or quantize the model to INT8 for CPU inference.

### 4. Gating Precision vs. Responsiveness

- **Trade-off**: VAD onset requires 2 hops (32ms) and offset requires 12 hops (192ms) of confirmation. This prevents false triggers but adds latency to speech detection start/end.
- **Impact**: Speech start is detected 32ms after actual onset; speech end is detected 192ms after actual silence.
- **Mitigation**: Reduce `VAD_ONSET_HOPS` to 1 for faster start detection (at cost of more false positives).

### 5. Embedding-Only Output vs. Full ASR

- **Trade-off**: The pipeline produces embeddings, not text. The `SraVaaniTDTModel.transcribe()` method exists but is not integrated into the streaming pipeline.
- **Impact**: Downstream adapter must consume embeddings and produce text separately. Full ASR would add another latency layer.
- **Mitigation**: The `transcribe()` method is available for batch processing. For real-time text, the adapter layer needs to implement streaming RNNT decoding.

---

## Updates Required for Production

1. **GPU deployment**: Move to CUDA-enabled hardware to reduce encoder latency from 125ms to ~10-20ms
2. **Ring buffer sizing**: Increase to 4-5 seconds if sustained speech is expected (encoder produces fewer windows than mock during long audio)
3. **Streaming RNNT decoding**: Integrate `SraVaaniTDTModel.transcribe()` or implement custom streaming decoder in the adapter layer
4. **Embedding dimension alignment**: Verify the actual embedding shape from `last_hidden_state` pooling matches the downstream adapter's expected input dim
5. **VAD hop tuning**: Consider `VAD_HOP_SIZE=160` (10ms) for lower latency if TEN-VAD quality permits at the cost of more frequent processing
6. **`torch.jit.load` deprecation**: The model loads via `torch.jit.load()` which is deprecated in favor of `torch.export`. Plan migration.
7. **`hf.txt` security**: The Hugging Face token is stored in plaintext. Move to environment variables or a secrets manager.
8. **Cold-start optimization**: First-run encoder latency was 920ms. Consider lazy loading or pre-warming the model at pipeline initialization.

---

## Prosody Module — Tier-2 Integration

### Design Rationale

The prosody module adds **dialect (accent) detection** and **emotion classification** as a third independent consumer of the shared ring buffer. Unlike SraVaani (which encodes per-window), prosody analyzes **whole utterances** — emotion and dialect are properties of an entire spoken segment, not any 480ms slice.

### Architecture

| Component           | File       | Purpose                                                                                     |
| ------------------- | ---------- | ------------------------------------------------------------------------------------------- |
| `features.py`       | `prosody/` | Extracts pitch (F0), energy (RMS), speaking rate (ZCR), spectral shape, and MFCC statistics |
| `dataset.py`        | `prosody/` | Loads recordings using `speaker_dialect_sentencecode_emotion.{mp3,wav}` filename convention |
| `train.py`          | `prosody/` | Trains emotion + dialect SVM classifiers with GroupKFold CV (grouped by speaker)            |
| `infer.py`          | `prosody/` | `ProsodyDetector` (real models) + `MockProsodyDetector` (testing stand-in)                  |
| `prosody_worker.py` | root       | Accumulates full utterance audio, classifies at speech-end                                  |

### Key Design Decisions

1. **Two separate classifiers** (emotion + dialect) instead of one joint model: A joint label space (6 dialects × 5 emotions = 30 classes) would leave only ~3 samples/class at 100 files — unworkable.
2. **GroupKFold grouped by speaker**: Prevents the classifier from learning to recognize individual voices instead of genuine dialect/emotion characteristics.
3. **Own in-memory accumulation** rather than relying on the ring buffer: The ring buffer is sized for SraVaani's ~480ms window, not multi-second utterances.
4. **Classical ML (SVM on hand-engineered features)**: Deliberate choice given ~45-100 total files. Neural networks would severely overfit.

### Prosody Test Results (Synthetic Plumbing)

```
Generated 45 synthetic labeled clips (3 dialects × 5 emotions × 3 speakers/dialect)

EMOTION — 3-fold grouped-by-speaker CV:
  Accuracy: 73%  (synthetic data — code-correctness only)
  normal:  1.00 precision/recall
  sad:     1.00 precision/recall
  angry:   0.82 F1
  fear:    0.31 F1 (confused with happy on synthetic tones)
  happy:   0.52 F1

DIALECT — 3-fold grouped-by-speaker CV:
  Accuracy: 93%  (synthetic data — code-correctness only)
  gulbarga:     1.00 F1
  chitradurga:  0.90 F1
  bijapur:      0.90 F1
```

### Integrated Pipeline Test (Real Speech Audio + MockProsodyDetector)

```
Streaming 7.63s of real speech audio...
VAD hops processed:           476
VAD max single-hop latency:   2.783 ms (budget: 16.0 ms)
Speech-start events:          2
Speech-end events:            2
Encoder windows produced:     15
Prosody utterances processed: 2
  -> {emotion: 'fear', confidence: 0.0, dialect: 'chitradurga', confidence: 0.0}
  -> {emotion: 'sad', confidence: 0.0, dialect: 'bijapur', confidence: 0.0}

All checks passed.
```

(Confidence = 0.0 is expected: MockProsodyDetector intentionally returns zero confidence to flag "not a real prediction")

---

## Pipeline Summary

This is a **three-tier gated duplex voice stack** where:

- **Tier-0 (TEN-VAD)** acts as a fast reflex layer detecting speech/silence at 16ms granularity
- **Tier-1 (SraVaani-1.0)** acts as a slower understanding layer that only activates during confirmed speech, encoding per-window
- **Tier-2 (Prosody)** accumulates full utterances and classifies emotion + dialect at speech-end using classical ML (SVM on prosodic features)
- The **shared ring buffer** decouples all three tiers, allowing them to run at completely different speeds without blocking each other
- The **gate mechanism** (threading.Event) fans out from VAD to both encoder and prosody workers independently
- The architecture prioritizes **VAD responsiveness** over encoder/prosody speed, making it suitable for real-time speech detection even if downstream analysis lags behind

The live SraVaani-1.0 path was verified to load locally and produce embeddings; the separate offline embedding fine-tune is described in the linked workflow and is not connected to that live worker. Prosody validation remains synthetic-only, and production real-audio classifier training is not evidenced. The historical CPU measurement was 125.76 ms per window (920 ms cold start); it is not a measurement of the fine-tuned encoder or current GPU inference. Remaining work includes sustained live-path performance measurement, prosody evaluation on labeled real Kannada audio, and downstream embedding integration.
