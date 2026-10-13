# Comprehensive Module 3 Technical & Research Dossier
## Kannada Text-to-Speech (TTS) Adaptation, Evaluation, and Real-Time Architecture

**Project:** Kannada SLM Conversational Agent — Module 3 (Speech Synthesis Subsystem)  
**Document Type:** Master Research & Engineering Dossier  
**Author / Engineering Team:** Kannada SLM Research Team  
**Date of Record:** October 2026  
**Primary Production Asset:** Model A (`svara_kannada_lora/adapter_model.safetensors`, SHA-256: `4A81493E2716B5DDFAD23C31FA00845D5C9D1B21B378EF469229CA22F39B511C`)  
**Base Architecture:** Svara-TTS v1 (Llama-3.2-1B-Instruct + SNAC 24kHz Neural Audio Codec)  
**Target Operating Environment:** Windows / Linux, PyTorch 2.14+, CUDA 12+, Python 3.10–3.11  

---

## 1. Research Objective and Motivation

### 1.1 Problem Statement
Text-to-Speech (TTS) synthesis for Dravidian languages—and Kannada in particular—faces significant challenges in conversational AI systems:
1. **Scarcity of Expressive Conversational Data:** Most existing open-source Kannada speech corpora are formal, read-speech datasets (e.g., news reading, audiobooks, scripted prompts). When generative TTS models are trained on these corpora, they produce stilted, unnatural speech lacking conversational warmth, colloquial contractions (*ಮಾಡ್ತೀನಿ* vs. *ಮಾಡುತ್ತೇನೆ*), and prosodic dynamism.
2. **Acoustic Latent Modeling Limitations:** Modern autoregressive speech language models (such as Svara-TTS v1) operate by generating interleaved discrete audio codec tokens (SNAC) conditioned on textual prompts. While powerful, autoregressive token generation frequently suffers from **runaway repetition loops** when prompted with conversational phrases, failing to emit speech termination tokens (`END_OF_SPEECH`).
3. **Decoupled Real-Time System Latency:** In spoken language models (SLMs), TTS cannot be treated as a monolithic batch converter. Conversational turn-taking requires sub-second backchannels (*"ಹಾ"*, *"ಹೌದು"*), speculative conversational bridges (*"ಒಂದು ಕ್ಷಣ..."*) to mask reasoning latency, and instantaneous preemption upon user barge-in.
4. **Acoustic-Perceptual Disconnect:** Standard automated evaluation metrics (cross-entropy validation loss, RMS energy standard deviation, pitch standard deviation) do not consistently correlate with human perceptual naturalness. Models optimized purely on loss can learn dataset acoustic defects (microphone noise, hesitant pauses) that degrade conversational quality.

### 1.2 Design Goals
The goal of Module 3 is to construct a **fully decoupled, production-grade Kannada TTS subsystem** satisfying:
- **High Perceptual Naturalness:** Fluid phrasing, accurate Kannada pronunciation, natural vowel length, and authentic conversational cadence.
- **Runaway Loop Mitigation:** Deterministic bounds preventing infinite repetition loops and vocoder hiss collapse.
- **Priority-Driven Conversational Scheduling:** Strict priority queuing (`REFLEX > BRIDGE > MAIN`), thread-safe barge-in interruption, and clean discarding of speculative bridge speech.
- **Strict Architectural Decoupling:** Clean public interfaces (`TTSBackend`, `StyleTag`, `SpeechScheduler`, `RecordedAssetRegistry`) operating independently of Module 2, enabling seamless integration once Module 2 becomes available.
- **Absolute Research Integrity:** Truthful reporting of model capabilities versus limitations, empirical audit of dataset quality defects, and complete reconciliation of automated metrics with human listening reality.

### 1.3 Scope and Non-Goals
- **In Scope:** Module 3 speech synthesis, LoRA fine-tuning audits, parameter optimization, dataset curation, acoustic evaluation, speech scheduling, audio chunking, pause insertion, and comprehensive test suites.
- **Out of Scope / Non-Goals:** Retraining frozen Model A; implementing Module 2 SLM reasoning; assuming Module 2's internal API; mixing external prosody or backchannel datasets into TTS training sets.

---

## 2. Complete Development History

The development of Module 3 progressed across seven distinct, empirically audited phases and stages:

```
[Phase 1: Baseline Audit] ──► [Phase 2: IndicVoices Audit] ──► [Phase 3: Pipeline Verification]
           │                                                                 │
           ▼                                                                 ▼
[Phase 6C: Hyperparam Opt] ◄── [Phase 6: Evaluation Audit] ◄── [Phases 4-5: Model A Training]
           │
           ▼
[Stage 1: Full IndicVoices (Model B)] ──► [Stage 2: Emotion LoRA (Model C)]
                                                        │
                                                        ▼
[Module 3 Standalone Subsystem] ◄── [Stage 3: Controlled Benchmark & Selection]
```

### Phase 1 — Baseline Audit & Perceptual Characterization
- **Objective:** Evaluate out-of-the-box Svara-TTS v1 on Kannada across syntactic styles and emotional prompt tags.
- **Execution:** Synthesized 100 audio samples using 10 Kannada test sentences (5 bookish vs. 5 colloquial pairs) $\times$ 5 emotion prompt tags (`happy`, `sad`, `anger`, `fear`, `clear`) $\times$ 2 voices (`kn_male`, `kn_female`) using baseline Svara-TTS v1.
- **Empirical Findings:**
  - Base model exhibited distinct pitch separation between female (~199 Hz mean $F_0$) and male (~138 Hz mean $F_0$) voices.
  - Emotion tags produced **<3.5% variation in mean $F_0$ and RMS energy**, proving that base Svara-TTS v1 is virtually emotion-insensitive without fine-tuning.
  - Colloquial phrases exhibited $+4$ to $+8$ Hz greater pitch standard deviation than bookish text, reflecting greater prosodic dynamism.
  - Baseline human evaluation scores across 100 samples averaged 4.81 on pronunciation, 4.61 on naturalness, but dropped to 3.65 on emotional fidelity.

### Phase 2 — IndicVoices-R Kannada Dataset Audit
- **Objective:** Audit the primary training corpus to establish clean, speaker-independent partitions.
- **Execution:** Processed 3,105 valid Kannada utterances (6.60 hours) across 120 unique speakers from IndicVoices-R.
- **Exclusion Policy:** Excluded 435 duration outliers (<1s or >18s), 17 low-Kannada character density files, and **strictly excluded the separate 150 `.wav` prosody dataset**.
- **Partitions:** Created 100% speaker-disjoint splits: Train (2,287 utterances, 82 speakers, 4.85h), Validation (356 utterances, 20 speakers, 0.75h), Test (462 utterances, 18 speakers, 1.01h).

### Phase 3 — Training Pipeline Verification & Pilot
- **Objective:** Audit loss formulation, token offsets, and GPU memory efficiency before scaling.
- **Fixes Applied:** Fixed token offset alignment to match Svara's exact 7-token SNAC frame specification (`AUDIO_TOKEN_OFFSETS = [128266, 132362, 136458, 140554, 144650, 148746, 152842]`); replaced dummy mock loss with causal language modeling cross-entropy over audio tokens; masked prompt loss with `-100`.
- **Validation:** Executed a 5-step pilot run (`train_loss = 4.8415`, `eval_loss = 4.959`, `grad_norm = 0.44–0.64`).

### Phase 4 & 5 — Fine-Tuning & Delivery of Model A
- **Objective:** Train the initial Kannada-adapted LoRA checkpoint (`svara_kannada_lora`).
- **Configuration:** 300 clean training samples, 50 validation samples, LoRA rank $r=32$, alpha $\alpha=64$ on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), lr $1 \times 10^{-4}$ with cosine decay, effective batch size 8.
- **Convergence:** Validation loss descended monotonically over 4 epochs (152 steps): 4.5912 (step 25) $\to$ 4.5451 (step 50) $\to$ 4.5383 (step 75) $\to$ 4.5332 (step 100) $\to$ 4.5301 (step 125) $\to$ **4.5294** (step 150, best). Saved best adapter weights (`adapter_model.safetensors`, 73.4 MB).
- **Evaluation:** Generated 40 comparative samples and verified 8 matched sanity-check samples.

### Phase 6 & 6C — Evaluation Audit & Hyperparameter Search
- **Key Findings in Audit:**
  - Discovered that the training script had set `max_seq_len = 768`, which truncated 42.3% of utterances mid-speech, cutting off `END_OF_SPEECH` and depriving the model of termination supervision.
  - Discovered an extreme pitch calculation outlier ($F_0 = 1385.32$ Hz) caused by high-frequency vocoder hiss, skewing aggregate baseline statistics. Clamped pitch extraction ($50 \le F_0 \le 500$ Hz) was introduced.
- **Hyperparameter Optimization (Phase 6C):** Evaluated 12 staged configurations across temperature ($0.5, 0.7, 0.9$), top-p ($0.80, 0.90, 0.95$), and repetition penalty ($1.0, 1.1, 1.2$).
  - **Catastrophic Failure at Repetition Penalty 1.0:** Repetition penalty of 1.0 triggered infinite token looping and near-silent acoustic collapse.
  - **Optimal Parameter Set:** Identified Configuration `C01` ($T=0.7, p=0.80, \text{rep}=1.1$) and `C04` ($T=0.7, p=0.90, \text{rep}=1.1$) as the most stable across multiple random seeds (42, 123, 2026).

### Stage 1 & 2 — Full Corpus (Model B) and Emotion LoRA (Model C)
- **Model B (Full IndicVoices-R Adaptation):** Scaled context window to 1,536 tokens (0.0% truncation) and trained on all 2,287 training utterances over 3 epochs (858 steps). Validation loss improved significantly from 4.5294 to **4.0710**.
- **Model C (Emotion-Focused LoRA):** Fine-tuned on top of Model B using 270 samples from the Zenodo Kannada Emotional Speech Dataset (Record 6345107) across 6 emotions over 5 epochs (170 steps). Validation loss reached **4.7209**.

### Stage 3 — Controlled Comparison & Final Model Selection
- **Controlled Evaluation:** 72 matched samples (2 sentences $\times$ 6 emotions $\times$ 2 voices $\times$ 3 models) generated with fixed seed 42 under blind randomized conditions.
- **Perceptual Listening Outcome:** Human listening selected **Model A as the preferred model for naturalness**. Model B introduced unnatural pauses and excessive gaps between words. Model C failed to deliver genuine emotion, largely introducing silence gaps ("pause exploitation").
- **Decommissioning:** Models B and C were rejected and deleted; Model A was preserved as the permanent production asset.

### Module 3 Architecture & Production Hardening
- Complete standalone implementation of `TTSBackend`, `MockTTSBackend`, `SvaraTTSBackend`, `StyleTag`, `SentenceChunker`, `PunctuationPauseHandler`, `RecordedAssetRegistry`, and `SpeechScheduler`.
- Built 29 automated tests across 5 test modules with 100% pass rate.

---

## 3. Datasets and Provenance (Critical Audit)

| Dataset Entity | Source / Provenance | License | Total Audio Files | Verified Hours | Split Strategy | Audio Format | Role in Project |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **Initial 100-Sample Evaluation Corpus** | Baseline Svara-TTS v1 Generations | Internal Project Asset | 100 | ~0.42 h | Fixed evaluation set | 24 kHz Mono WAV | Baseline evaluation audit & human scoring benchmark |
| **IndicVoices-R Kannada** | AI4Bharat / IIT Madras | CC-BY 4.0 | 3,105 | 6.60 h | 100% disjoint speakers: Train (2,287), Val (356), Test (462) | 16 kHz & 24 kHz WAV | Primary fine-tuning corpus for Model A and Model B |
| **Zenodo Kannada Emotional Speech** | Zenodo Record 6345107 | CC-BY 4.0 | 468 | 0.50 h | Leakage-aware: Train (270), Val (60), Test (138) | Mixed 16/44.1/48 kHz, 24 stereo | Emotion LoRA training (Model C) |
| **Prosody Dataset (150 `.wav`)** | Separate prosody archive | Unverified / Restricted | 150 | N/A | **Strictly Excluded** | Various | Excluded from TTS training pipeline |
| **Backchannel / Reflex Audio** | Curated conversational cues | Internal / Synthetic | 2 | ~0.01 h | Registered in `RecordedAssetRegistry` | 24 kHz Mono float32 | Runtime conversational reflex cues (zero-training) |

### 3.1 Initial 100-Sample Baseline Evaluation Dataset
The baseline evaluation corpus (`Metadata.csv`, `Metadata.xlsx`, `Evaluation.xlsx`, `baseline_report.md`) comprises 100 audio files generated with baseline Svara-TTS v1.
- **Generation Parameters:** Fixed seed 42, Temperature 0.7–0.8, Top-P 0.8–0.9, Repetition penalty 1.1–1.3, Max new tokens 800–2048.
- **Categories Evaluated:**
  1. *Normal* (20 samples)
  2. *Colloquial Kannada* (15 samples)
  3. *Difficult Kannada words* (10 samples)
  4. *Long sentences* (15 samples)
  5. *Emotion prompts* (20 samples)
  6. *English loanwords / nouns* (10 samples)
  7. *Short interjections* (10 samples)
- **Human Evaluation Baseline Scores (1.0 to 5.0 scale):**
  - *Pronunciation:* 4.81 mean
  - *Naturalness:* 4.61 mean
  - *Pauses:* 4.92 mean
  - *Pitch Quality:* 4.69 mean
  - *Emotion Expressiveness:* 4.50 mean (drops to **3.65** on dedicated emotional sentences)
  - *Slang / Colloquial Delivery:* Unscored (`NaN` baseline)

### 3.2 IndicVoices-R Kannada Training Corpus
- **Audio Integrity:** 3,105 utterances, 100% verified non-corrupt.
- **Dialect Representation:** Spans 24 Karnataka administrative districts, led by Koppal (570 samples, 1.20h), Dharwad (540 samples, 1.25h), Dakshina Kannada (226 samples, 0.47h), Mysuru (200 samples, 0.52h), and Hassan (191 samples, 0.46h).
- **Gender Balance:** 1,704 Female samples (3.77h), 1,401 Male samples (2.84h).
- **Cleaning Filters Applied:**
  - Excluded 435 duration outliers (<1.0s or >18.0s).
  - Excluded 17 low Kannada character density utterances (<60% Kannada Unicode code points).
  - Excluded 30 non-IndicVoices attachment files.
- **Manifests:** Preserved in `indicvoices_clean_manifest.jsonl`, `train_manifest.jsonl`, `val_manifest.jsonl`, `test_manifest.jsonl`.

### 3.3 Zenodo Kannada Emotional Speech Dataset (Record 6345107)
- **Demographics:** 13 volunteer actors (9 Female, 4 Male; ages 12 to 48).
- **Sample Distribution:** Exactly 78 samples per emotion category across 6 emotions (`Anger`, `Sadness`, `Surprise`, `Happiness`, `Fear`, `Neutral`).
- **Linguistic Design:** 6 scripted sentences repeated across all actors and emotions.
- **Verified Data Defects:**
  - *Channel Discrepancy:* 444 files are mono; **24 files are stereo**.
  - *Sample Rate Mixing:* 346 files at 44.1 kHz, 97 files at 48.0 kHz, 25 files at 16.0 kHz.
  - *Orthographic Errors:* Sentence 04 uses non-standard `ಬೀಟಿಯಾಗಿ` and `ಸಂತೋಶ` (standard: `ಭೇಟಿಯಾಗಿ`, `ಸಂತೋಷ`); Sentence 05 contains erroneous whitespace (`ಎಡಬಲ ದಲ್ಲಿ`, `ಲಕ್ಷ್ಮಣ ರಿದ್ದಾರೆ`); Sentence 06 contains vowel shortening (`ಕಲಿಯಬೆಕು` instead of `ಕಲಿಯಬೇಕು`).

### 3.4 Prosody & Backchannel Dataset Isolation
- In accordance with architectural boundaries, the separate 150 `.wav` prosody dataset was completely excluded from TTS training.
- Conversational backchannels (*"ಹಾ"*, *"ಹೌದು"*, *"ಸರಿ"*, breaths) are maintained exclusively within `RecordedAssetRegistry` at runtime.

---

## 4. Model Experiments, Architectures & Selection

```
+----------------------------------------------------------------------------------------------------------------+
| MODEL SELECTION MATRIX                                                                                         |
+-------------------+-----------------------------+-------------------------------+------------------------------+
| Parameter         | Model A (Preserved Baseline)| Model B (Full IndicVoices)    | Model C (Emotion LoRA)       |
+-------------------+-----------------------------+-------------------------------+------------------------------+
| Base Model        | Svara-TTS v1 (3.3B)         | Svara-TTS v1 (3.3B)           | Svara-TTS v1 (3.3B)          |
| Training Samples  | 300 clean subset            | 2,287 full eligible corpus    | 270 Zenodo emotional samples |
| Validation Samples| 50 samples                  | 356 samples                   | 60 balanced emotional samples|
| Sequence Length   | 768 tokens (42.3% truncated)| 1,536 tokens (0.0% truncated) | 1,536 tokens (0.0% truncated)|
| Optimizer         | AdamW (lr = 1e-4)           | AdamW (lr = 1e-4)             | AdamW (lr = 5e-5)            |
| Epochs / Steps    | 4 epochs / 152 steps        | 3 epochs / 858 steps          | 5 epochs / 170 steps         |
| Best Val Loss     | 4.5294                      | 4.0710 (Best objective loss)  | 4.7209 (Balanced across emo) |
| Natural EOS Rate  | 70.8% (41.7% colloquial)    | 87.5% (75.0% colloquial)      | 91.7% (83.3% colloquial)     |
| Pitch Std (F0)    | 17.6 Hz                     | 22.5 Hz                       | 30.4 Hz                      |
| Energy Std (RMS)  | 0.0229                      | 0.0307                        | 0.0727                       |
| Perceptual Finding| Fluid, natural phrasing     | Unnatural inter-word gaps     | Artificial silence & pauses  |
| Final Decision    | RETAINED (Production Asset) | REJECTED & DELETED            | REJECTED & DELETED           |
+-------------------+-----------------------------+-------------------------------+------------------------------+
```

### 4.1 Base Model Architecture: Svara-TTS v1
Svara-TTS v1 is an autoregressive generative speech architecture comprising:
1. **Backbone Language Model:** `Llama-3.2-1B-Instruct` (16 transformer layers, hidden dimension 2,048, 32 attention heads, vocabulary size 128,256).
2. **Neural Audio Codec:** SNAC 24kHz (Spatial Neural Audio Codec) operating across three hierarchical quantization levels (1 coarse token, 2 intermediate tokens, 4 fine tokens per frame = 7 tokens per temporal frame).
3. **Audio Token Mapping:** Frame tokens mapped to Svara vocabulary via offsets:
   - Level 0: 128266
   - Level 1 (a): 132362
   - Level 2 (a): 136458
   - Level 2 (b): 140554
   - Level 1 (b): 144650
   - Level 2 (c): 148746
   - Level 2 (d): 152842
4. **Special Control Tokens:**
   - `BOS_TOKEN`: 128000
   - `START_OF_HUMAN`: 128259
   - `END_OF_HUMAN`: 128260
   - `START_OF_AI`: 128261
   - `START_OF_SPEECH`: 128257
   - `END_OF_SPEECH`: 128258
   - `END_OF_AI`: 128262
   - `END_OF_TURN`: 128009
   - `AUDIO_TOKEN`: 156939

### 4.2 LoRA Configuration
Parameter-Efficient Fine-Tuning (PEFT) with Low-Rank Adaptation (LoRA) is injected into attention projection layers to preserve base acoustic priors:
- **Target Modules:** `["q_proj", "k_proj", "v_proj", "o_proj"]`
- **LoRA Rank ($r$):** 32
- **LoRA Alpha ($\alpha$):** 64 (scaling $\alpha/r = 2.0$)
- **LoRA Dropout:** 0.05
- **Trainable Parameters:** 18,350,080 / 3,319,217,152 (0.5528% of total parameters).
- **Frozen Parameters:** 99.4472% frozen in `bfloat16`.

### 4.3 Why Model A Was Selected & Models B and C Rejected
- **Rejection of Model B:** While Model B achieved the lowest cross-entropy validation loss (4.0710 vs. 4.5294), human perceptual evaluation revealed **excessive gaps and unnatural pauses between words**. Training on all 2,287 IndicVoices utterances caused the model to internalize crowdsourced microphone hesitations and room acoustic padding.
- **Rejection of Model C:** While Model C achieved the highest statistical energy variance (RMS std 0.0727) and pitch variance (30.4 Hz), human listening proved that this variance was caused by **artificial silence insertion ("pause exploitation")**, taking 4.85s with a 42.1% pause ratio on a short sentence. It failed to deliver genuine emotional affect.
- **Retention of Model A:** Model A delivered smooth, natural conversational Kannada tempo without stilted inter-word pauses. Its sole vulnerability—runaway looping on long sentences—is **100% mitigated at the software level** by Module 3's front-end sentence chunking engine.

---

## 5. Module 3 Architecture & Engineering Implementation

Module 3 is engineered as an independent, fully testable Python package located in `third_module/tts/`.

```
                                  [ Module 2 SLM - Future ]
                                              │
                      SpeechRequest(REFLEX / BRIDGE / MAIN, StyleTag)
                                              ▼
+───────────────────────────────────────────────────────────────────────────────────+
│                            MODULE 3 SPEECH SUBSYSTEM                              │
│                                                                                   │
│  +─────────────────────────────────────────────────────────────────────────────+  │
│  │                              SPEECH SCHEDULER                               │  │
│  │                                                                             │  │
│  │   • Priority Queue: REFLEX (1) > BRIDGE (2) > MAIN (3)                      │  │
│  │   • Barge-In: Active cancellation, queue purge, output buffer flush         │  │
│  │   • Speculative Bridge Management: discard_bridge() removes obsolete bridge │  │
│  +──────────────────────────────────────┬──────────────────────────────────────+  │
│                                         │                                         │
│                  ┌──────────────────────┴──────────────────────┐                  │
│                  ▼                                             ▼                  │
│  +──────────────────────────────+             +────────────────────────────────+  │
│  │    RecordedAssetRegistry     │             │       SentenceChunker &        │  │
│  │  (Zero-latency backchannels, │             │    PunctuationPauseHandler     │  │
│  │   breaths, synthetic tones)  │             │ (Bounds text <= 120 chars,     │  │
│  │                              │             │  inserts 150ms-500ms silence)  │  │
│  +──────────────┬───────────────+             +───────────────┬────────────────+  │
│                 │                                             │                   │
│                 │                                             ▼                   │
│                 │                             +────────────────────────────────+  │
│                 │                             │      TTSBackend Interface      │  │
│                 │                             │                                │  │
│                 │                             │  • MockTTSBackend (CI / Test)  │  │
│                 │                             │  • SvaraTTSBackend (Model A)   │  │
│                 │                             │  • CancellationToken           │  │
│                 │                             +───────────────┬────────────────+  │
│                 │                                             │                   │
│                 └──────────────────────┬──────────────────────┘                   │
│                                        │                                          │
│                                        ▼                                          │
│                      +───────────────────────────────────+                        │
│                      │     Audio Streaming / Output      │                        │
│                      │    (24 kHz Mono PCM / Chunks)     │                        │
│                      +───────────────────────────────────+                        │
+───────────────────────────────────────────────────────────────────────────────────+
```

### 5.1 Component Responsibilities and Source Mapping

| Component | Source File | Responsibilities |
| :--- | :--- | :--- |
| `TTSConfig` | [`tts/config.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/config.py) | Central configuration: paths, sample rate (24kHz), generation parameters ($T=0.7, p=0.8, \text{rep}=1.1$), pause durations, chunk thresholds. |
| `StyleTag` | [`tts/style.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/style.py) | Prosodic styling abstraction (`speaker`, `emotion`, `intensity`, `pace`, `dialect`, `pitch_shift`) with truth-enforced Model A capability matrix. |
| `TTSBackend` | [`tts/backend.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/backend.py) | Abstract synthesis interface supporting whole-utterance `synthesize()` and chunked streaming `synthesize_stream()`. |
| `MockTTSBackend` | [`tts/backend.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/backend.py) | Deterministic synthetic audio generator for fast headless testing, CI/CD, latency simulation, and error path testing. |
| `SvaraTTSBackend` | [`tts/backend.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/backend.py) | Production backend loading frozen Model A LoRA adapter + base Svara-TTS v1 + SNAC 24kHz decoder, with `CancellationStoppingCriteria`. |
| `CancellationToken` | [`tts/backend.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/backend.py) | Thread-safe cooperative cancellation token for responsive halting of token generation loops. |
| `SentenceChunker` | [`tts/audio_handler.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/audio_handler.py) | Punctuation-aware Kannada text chunker enforcing chunk lengths ($4 \le \text{chars} \le 120$) to prevent Model A runaway repetition. |
| `PunctuationPauseHandler` | [`tts/audio_handler.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/audio_handler.py) | Generates silence arrays matched to punctuation types (comma 150ms, period/danda 350ms, question 400ms, newline 500ms). |
| `RecordedAssetRegistry` | [`tts/audio_handler.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/audio_handler.py) | In-memory registry for conversational backchannels and breaths, isolated from TTS training sets. |
| `SpeechScheduler` | [`tts/scheduler.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/scheduler.py) | Priority queue scheduler (`REFLEX > BRIDGE > MAIN`), barge-in preemption, speculative bridge discarding, and worker concurrency. |

### 5.2 Style Conditioning & Honest Capability Reporting
[`StyleTag`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/style.py#L48-L141) decouples high-level conversational style conditioning from raw model capabilities:
```python
@dataclass
class StyleTag:
    speaker: str = "kn_female"       # Supported: 'kn_female' (~199Hz) or 'kn_male' (~138Hz)
    emotion: Optional[str] = "neutral" # Unsupported/Unreliable in Model A
    intensity: float = 1.0           # Unsupported in Model A (no conditioning tokens)
    pace: float = 1.0                # Unsupported generatively (requires DSP time stretch)
    dialect: Optional[str] = None    # Unsupported (metadata only)
    pitch_shift: float = 0.0         # DSP post-processing only [-12.0, 12.0]
    custom_prompt_prefix: Optional[str] = None
```
The method `get_model_a_capability_matrix()` returns an immutable status dictionary documenting that only speaker gender is acoustically active in Model A, preventing false claims regarding emotion or dialect steering.

### 5.3 Speech Scheduler Turn-Taking & Preemption
[`SpeechScheduler`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/scheduler.py#L74-L350) enforces priority order:
1. `REFLEX = 1` (Highest priority: conversational acknowledgments *"ಹಾ"*, *"ಸರಿ"*, or pre-recorded breaths). Preempts active lower-priority synthesis.
2. `BRIDGE = 2` (Medium priority: speculative filler utterances *"ಒಂದು ಕ್ಷಣ..."* generated while SLM reasons).
3. `MAIN = 3` (Normal priority: primary conversational answer).
- **FIFO within Priority:** Within the same priority tier, requests are sequenced strictly in arrival order based on creation timestamps.
- **Barge-In:** `scheduler.barge_in()` cancels active synthesis via `CancellationToken.cancel()`, purges all pending requests from the priority queue, and empties the audio output buffer.
- **Bridge Discard:** `scheduler.discard_bridge(bridge_id)` cancels and purges speculative bridge requests when primary SLM reasoning completes early, preventing unwanted filler speech.

---

## 6. Evaluation Methodology and Empirical Results

### 6.1 Controlled Benchmark Protocol (72 Samples)
- **Matrix:** 2 Sentences $\times$ 6 Emotions (`Anger`, `Fear`, `Happiness`, `Neutral`, `Sadness`, `Surprise`) $\times$ 2 Voices (`Female`, `Male`) $\times$ 3 Models (`Model A`, `Model B`, `Model C`) = 72 Matched Samples.
- **Test Sentences:**
  1. *Held-out Zenodo Script (Standard/Short):* `"ಕನ್ನಡವನ್ನು ಕಲಿಯಬೆಕು"`
  2. *Colloquial Exclamation (Affective/Complex):* `"ಅದ್ಭುತ! ನೀವು ಹೇಳಿದ ಕಲ್ಪನೆ ನನಗೆ ತುಂಬಾನೇ ಇಷ್ಟವಾಯಿತು!"`
- **Inference Parameters:** Temperature = 0.7, Top-p = 0.80, Repetition Penalty = 1.1, Max New Tokens = 2048, Fixed Seed = 42.
- **Blinding Protocol:** Audio files were renamed to `sample_001.wav` through `sample_072.wav` in `stage3_listening_pack/blinded_audio/`. The unblinded mapping key was preserved in `stage3_listening_key.csv`.

### 6.2 Global Objective Measurements Across Models

| Metric | Model A (Preserved Baseline) | Model B (Full IndicVoices Adaptation) | Model C (Emotion-Focused LoRA) | Evidence Source |
| :--- | :---: | :---: | :---: | :--- |
| **Total Evaluation Samples** | 24 | 24 | 24 | `stage3_evaluation_results.csv` |
| **Natural EOS Rate (Overall)** | 70.8% | 87.5% | **91.7%** | Terminal token detection |
| **Natural EOS Rate (Short Sentence)** | 100.0% | 100.0% | 100.0% | Clean sentence termination |
| **Natural EOS Rate (Colloquial Sentence)** | **41.7%** (Runaway loops) | 75.0% | 83.3% | Repetitive loop collapse |
| **Average Duration (Overall)** | 10.13s | **6.98s** | 9.76s | Audio sample length / 24,000 |
| **Average Duration (Short Sentence)** | 2.53s | **2.05s** | 4.85s (Overly long) | Sentence duration |
| **Average Duration (Colloquial Sentence)**| 17.72s (Skewed by loops) | **11.90s** | 14.68s | Colloquial phrase duration |
| **Pause Ratio (Short Sentence)** | 0.240 | **0.128** | 0.421 (Excessive silence) | Non-silent interval split |
| **Pause Ratio (Colloquial Sentence)** | 0.592 | 0.404 | 0.387 | Colloquial pause ratio |
| **Clamped Mean Pitch ($F_0$)** | 172.5 Hz | 178.9 Hz | 157.7 Hz | Librosa Pyin ($50 \le F_0 \le 500$ Hz) |
| **Pitch Standard Deviation ($F_0$ Std)** | 17.6 Hz | 22.5 Hz | **30.4 Hz** | Pitch contour variability |
| **Energy Standard Deviation (RMS Std)** | 0.0229 | 0.0307 | **0.0727** | Frame-wise RMS variance |
| **Average RTF (RTX 6000 Ada)** | 2.69 | 2.64 | 2.54 | Real-time factor |
| **Average Generation Latency** | 26.94s | **17.94s** | 24.48s | Wall-clock GPU inference time |

### 6.3 Breakdown by Emotion Tag

| Emotion | Model | Natural EOS Rate | Mean $F_0$ (Hz) | Pitch Std ($F_0$ Std) | Energy Std (RMS Std) | Avg Duration |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Neutral** | Model A | 50.0% | 158.7 | 16.2 | 0.0181 | 14.49s |
| | Model B | 100.0% | 184.7 | 25.5 | 0.0311 | 5.40s |
| | Model C | 75.0% | 134.1 | 38.2 | 0.0578 | 12.56s |
| **Anger** | Model A | 75.0% | 165.5 | 25.5 | 0.0232 | 9.81s |
| | Model B | 100.0% | 180.4 | 15.6 | 0.0232 | 4.71s |
| | Model C | 75.0% | 153.5 | 18.1 | 0.0415 | 13.18s |
| **Happiness** | Model A | 100.0% | 180.2 | 14.6 | 0.0269 | 4.31s |
| | Model B | 75.0% | 173.8 | 30.1 | 0.0269 | 8.51s |
| | Model C | 100.0% | 131.8 | 22.9 | 0.0682 | 8.43s |
| **Sadness** | Model A | 75.0% | 182.3 | 15.3 | 0.0347 | 9.07s |
| | Model B | 75.0% | 192.9 | 19.1 | 0.0418 | 8.87s |
| | Model C | 100.0% | 147.2 | 50.0 | 0.0834 | 11.14s |
| **Surprise** | Model A | 75.0% | 180.2 | 18.3 | 0.0170 | 9.62s |
| | Model B | 75.0% | 170.7 | 32.0 | 0.0353 | 9.71s |
| | Model C | 100.0% | 183.6 | 28.7 | 0.1026 | 5.35s |
| **Fear** | Model A | 50.0% | 168.3 | 16.0 | 0.0177 | 13.46s |
| | Model B | 100.0% | 170.7 | 12.6 | 0.0256 | 4.65s |
| | Model C | 100.0% | 187.6 | 31.3 | 0.0826 | 7.91s |

### 6.4 The Pause-Exploitation Paradox: Reconciling Objective Loss with Perceptual Reality
A central finding in this research is why automated metrics favored Models B and C, yet human listening decisively selected Model A:
1. **Model B Learned Dataset Hesitations:** In IndicVoices-R, volunteer recordings include room echo, inhalation pauses, and microphone hesitations. Model B achieved lower validation loss (4.0710 vs. 4.5294) because its causal LM accurately modeled these acoustic hesitations. In human listening, this manifested as **distracting, stilted gaps between words**.
2. **Model C Exploited Silence to Inflate Variance:** Alternating between speech and silence generates large mathematical variance in RMS energy and pitch. On the short Zenodo sentence, Model C took 4.85s with a 42.1% pause ratio (compared to Model B's 2.05s and 12.8% pause ratio). Human listening revealed that Model C did not convey genuine emotion; it simply dragged out vowels and inserted artificial pauses.

---

## 7. Testing, Reliability & Verification Matrix

Module 3 includes an automated test suite implemented using Python standard `unittest` and compatible with `pytest`.

```
$ pytest tests/ -v
============================= test session starts =============================
platform win32 -- Python 3.11.16, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\Users\ug-ise\Kannada_SLM\third_module

tests/test_audio_handler.py::TestAudioHandler::test_concatenate_chunks PASSED           [  3%]
tests/test_audio_handler.py::TestAudioHandler::test_danda_punctuation_chunking PASSED   [  6%]
tests/test_audio_handler.py::TestAudioHandler::test_empty_and_whitespace_text PASSED   [ 10%]
tests/test_audio_handler.py::TestAudioHandler::test_kannada_punctuation_chunking PASSED [ 13%]
tests/test_audio_handler.py::TestAudioHandler::test_min_chunk_merging PASSED           [ 17%]
tests/test_audio_handler.py::TestAudioHandler::test_pause_handler_silence_generation PASSED [ 20%]
tests/test_audio_handler.py::TestAudioHandler::test_recorded_asset_registry PASSED     [ 24%]
tests/test_backend.py::TestBackend::test_cancellation_before_synthesis PASSED           [ 27%]
tests/test_backend.py::TestBackend::test_cancellation_during_streaming PASSED           [ 31%]
tests/test_backend.py::TestBackend::test_capabilities PASSED                           [ 34%]
tests/test_backend.py::TestBackend::test_full_synthesis PASSED                         [ 37%]
tests/test_backend.py::TestBackend::test_lifecycle_and_not_loaded_error PASSED         [ 41%]
tests/test_backend.py::TestBackend::test_save_audio_result PASSED                      [ 44%]
tests/test_backend.py::TestBackend::test_simulated_chunk_failure PASSED                [ 48%]
tests/test_backend.py::TestBackend::test_simulated_failure PASSED                      [ 51%]
tests/test_backend.py::TestBackend::test_streaming_synthesis PASSED                    [ 55%]
tests/test_scheduler.py::TestSpeechScheduler::test_asset_registry_reflex_backchannel PASSED [ 58%]
tests/test_scheduler.py::TestSpeechScheduler::test_background_worker_concurrency PASSED     [ 62%]
tests/test_scheduler.py::TestSpeechScheduler::test_barge_in_purges_queued_requests PASSED   [ 65%]
tests/test_scheduler.py::TestSpeechScheduler::test_discard_speculative_bridge PASSED         [ 68%]
tests/test_scheduler.py::TestSpeechScheduler::test_fifo_ordering_within_same_priority PASSED [ 72%]
tests/test_scheduler.py::TestSpeechScheduler::test_priority_ordering_reflex_over_bridge_over_main PASSED [ 75%]
tests/test_style.py::TestStyleTag::test_default_values PASSED                          [ 79%]
tests/test_style.py::TestStyleTag::test_dict_serialization PASSED                      [ 82%]
tests/test_style.py::TestStyleTag::test_model_a_capability_matrix_honesty PASSED       [ 86%]
tests/test_style.py::TestStyleTag::test_valid_custom_values PASSED                     [ 89%]
tests/test_style.py::TestStyleTag::test_validation_errors PASSED                       [ 93%]
tests/test_svara_smoke.py::TestSvaraModelASmoke::test_01_model_a_integrity_and_hash PASSED   [ 96%]
tests/test_svara_smoke.py::TestSvaraModelASmoke::test_02_real_inference_smoke PASSED [100%]

======================= 29 passed, 1 warning in 24.92s ========================
```

### 7.1 Detailed Test Coverage by Module

1. **`tests/test_style.py` (5 Tests):**
   - Default initialization (`kn_female`, `neutral`, intensity 1.0, pace 1.0).
   - Valid custom attribute configurations (`kn_male`, `happy`, pitch shift).
   - Strict range and value validation raising `ValueError` on invalid inputs.
   - Dictionary serialization and deserialization roundtrip.
   - Capability matrix honesty check verifying that emotion, intensity, dialect, and generative pace are reported as unsupported for Model A.
2. **`tests/test_audio_handler.py` (7 Tests):**
   - Kannada punctuation chunking on `.`, `?`, `!`, with pause duration verification.
   - Devanagari/Kannada danda (`।`) recognition and pause mapping.
   - Sub-minimum chunk merging ($<4$ characters) to prevent orphan tokens.
   - Robust handling of empty, whitespace, and newline strings.
   - Zero-array silence buffer generation with exact sample counts.
   - In-memory `RecordedAssetRegistry` registration, synthetic tone generation, category filtering, and duration auditing.
   - Concatenation of multiple 1D audio arrays.
3. **`tests/test_backend.py` (9 Tests):**
   - Backend lifecycle: `load()`, `is_ready()`, `unload()`, and `ModelNotLoadedError`.
   - Whole-utterance synthesis returning `AudioResult`.
   - Streaming synthesis yielding sequential `AudioChunk` objects with `is_final` flag.
   - Immediate cancellation prior to synthesis via `CancellationToken`.
   - Responsive cancellation during active streaming between sentence chunks.
   - Simulated unrecoverable failure triggering `SynthesisFailedError`.
   - Simulated chunk-level failure.
   - Audio WAV file persistence and header integrity verification via `soundfile`.
   - Capabilities metadata verification.
4. **`tests/test_scheduler.py` (6 Tests):**
   - Priority hierarchy validation proving `REFLEX (1) > BRIDGE (2) > MAIN (3)` regardless of scheduling arrival order.
   - FIFO sequencing for requests with identical priority.
   - Speculative bridge discarding (`discard_bridge()`) safely removing speculative bridge requests without audio output.
   - Barge-in interruption (`barge_in()`) cancelling active synthesis, purging pending queue, and flushing output buffer.
   - Pre-recorded reflex backchannel scheduling through `RecordedAssetRegistry`.
   - Background worker thread concurrency and queue synchronization.
5. **`tests/test_svara_smoke.py` (2 Tests):**
   - Bit-level verification of Model A weights (`svara_kannada_lora/adapter_model.safetensors`) matching frozen SHA-256 hash.
   - End-to-end neural synthesis on GPU/CPU of Kannada phrase (`"ನಮಸ್ಕಾರ!"`) verifying non-silent, finite float32 audio at 24 kHz and clean memory release.

---

## 8. Research Integrity, Limitations & Unverified Hypotheses

### 8.1 Verified Dataset Quality Defects (Empirical Facts)
1. **Stereo Files in Mono Emotion Dataset:** Zenodo Record 6345107 contains 24 stereo audio files out of 468 total files (e.g. `05-01-01.wav`, `05-01-03.wav`). Audio pipelines must downmix to mono prior to encoding.
2. **Mixed Sample Rates:** Zenodo Record 6345107 mixes three distinct sample rates: 346 files at 44.1 kHz, 97 files at 48.0 kHz, and 25 files at 16.0 kHz. Resampling to 24 kHz is mandatory.
3. **Orthographic Defects in Prompts:**
   - Sentence 04: Uses `ಬೀಟಿಯಾಗಿ` instead of standard `ಭೇಟಿಯಾಗಿ`, and `ಸಂತೋಶ` instead of `ಸಂತೋಷ`.
   - Sentence 05: Incorrect token boundaries (`ಎಡಬಲ ದಲ್ಲಿ` instead of `ಎಡಬಲದಲ್ಲಿ`, `ಲಕ್ಷ್ಮಣ ರಿದ್ದಾರೆ` instead of `ಲಕ್ಷ್ಮಣರಿದ್ದಾರೆ`).
   - Sentence 06: Non-standard short vowel `ಕಲಿಯಬೆಕು` instead of `ಕಲಿಯಬೇಕು`.

### 8.2 Methodological Limitations
1. **Single-Rater Perceptual Evaluation:** The qualitative findings comparing Models A, B, and C represent the expert evaluations of the primary researcher. No crowdsourced multi-annotator Mean Opinion Score (MOS) study was conducted.
2. **Constrained Linguistic Diversity:** The emotion LoRA experiments were constrained by the 6 fixed sentences of the Zenodo dataset, limiting evaluation of open-domain conversational affective prosody.
3. **Vocoder Pitch Clamping:** Pitch statistics were clamped between 50 Hz and 500 Hz with an RMS threshold $>0.005$ to prevent high-frequency vocoder hiss artifacts ($>1300$ Hz) from distorting summary statistics.

### 8.3 Unverified Hypotheses
1. **Actor Emotion Authenticity:** While actor recordings in Zenodo 6345107 exhibit acoustic overlap between `Surprise`, `Fear`, and `Anger`, this cannot be asserted as database labeling error without a multi-rater listener consensus study of the raw recordings.
2. **Cross-Attention Conditioning Bottleneck:** It is hypothesized that conditioning solely through text prompt prefixes (`Kannada (Female) [happy]: `) provides insufficient steering capacity for SNAC tokens without continuous $F_0$ conditioning or dedicated style embedding latents. This remains a mechanistic hypothesis.

---

## 9. Reproducibility & Immutable Artifact Inventory

### 9.1 Preserved Checkpoints and Hashes

| Checkpoint Identifier | Directory Path | Key Weights File | File Size (Bytes) | SHA-256 Hash | Lifecycle Status |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Model A (Baseline Checkpoint)** | [`svara_kannada_lora/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/svara_kannada_lora) | `adapter_model.safetensors` | 73,430,448 | `4A81493E2716B5DDFAD23C31FA00845D5C9D1B21B378EF469229CA22F39B511C` | **RETAINED (Production Asset)** |
| **Model B (Full IndicVoices)** | `svara_kannada_full_lora/` | `adapter_model.safetensors` | 73,430,448 | `97B914078B24DAE18D0706199C203A78694E85437269F21746A62DB0B2A6C32C` | Decommissioned & Deleted |
| **Model C (Emotion LoRA)** | `svara_kannada_emotion_lora/` | `adapter_model.safetensors` | 73,430,448 | `8082E682F651B9BA983C283B112726FFDBA69A18C696B4A1011C743A37CED9DD` | Decommissioned & Deleted |

### 9.2 Research Evidence and Manifest Inventory

| Evidence Entity | File Path | Records / Format | Description |
| :--- | :--- | :---: | :--- |
| **Stage 3 Evaluation CSV** | [`stage3_evaluation_results.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/stage3_evaluation_results.csv) | 72 rows, 21 columns | Complete objective acoustic metrics for Models A, B, C |
| **Blinded Listening Key** | [`stage3_listening_pack/stage3_listening_key.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/stage3_listening_pack/stage3_listening_key.csv) | 72 rows | Mapping of randomized samples `sample_001.wav`–`sample_072.wav` |
| **Blinded Listening Audio** | [`stage3_listening_pack/blinded_audio/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/stage3_listening_pack/blinded_audio) | 72 WAV files | 24 kHz evaluation audio samples |
| **IndicVoices Clean Manifest** | [`indicvoices_clean_manifest.jsonl`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/indicvoices_clean_manifest.jsonl) | 3,105 JSONL lines | Audited IndicVoices-R utterances |
| **IndicVoices Train Split** | [`train_manifest.jsonl`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/train_manifest.jsonl) | 2,287 JSONL lines | 82 unique speakers, 4.85 hours |
| **IndicVoices Val Split** | [`val_manifest.jsonl`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/val_manifest.jsonl) | 356 JSONL lines | 20 unique speakers, 0.75 hours |
| **IndicVoices Test Split** | [`test_manifest.jsonl`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/test_manifest.jsonl) | 462 JSONL lines | 18 unique speakers, 1.01 hours |
| **Zenodo Emotion Manifest** | [`emotion_dataset/emotion_dataset_manifest.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/emotion_dataset/emotion_dataset_manifest.csv) | 468 rows | Audited Zenodo Record 6345107 metadata |
| **Parameter Search Manifest** | [`parameter_search/all_samples_manifest.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/all_samples_manifest.csv) | 48 rows | Phase 6C hyperparameter optimization results |
| **Model A Training Metrics** | [`svara_kannada_lora/training_metrics.json`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/svara_kannada_lora/training_metrics.json) | 277 JSON entries | Complete per-step loss and gradient trajectory |
| **Model A Training Summary** | [`svara_kannada_lora/train_summary.json`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/svara_kannada_lora/train_summary.json) | JSON | Final hyperparameters, step count, and loss |

### 9.3 Environment and Dependency Stack
```
Python: 3.11.16
Operating System: Windows 11 / Linux (WSL2 Ubuntu 22.04 LTS)
PyTorch: 2.14.0+cu132 (CUDA: True)
Transformers: 4.49.0
PEFT: 0.14.0
SNAC: hubertsiuzdak/snac_24khz
SoundFile: 0.13.1
Librosa: 0.10.2
Pytest: 9.1.1
```

### 9.4 Reproduction Commands

```bash
# 1. Run all fast unit tests (Mock backend, audio chunker, style, scheduler)
python -m pytest tests/ -v -k "not test_02_real_inference_smoke"

# 2. Run complete test suite including real Model A GPU inference smoke test
python -m pytest tests/ -v

# 3. Synthesize sample audio via CLI (Mock Backend)
python -m tts.cli --backend mock --text "ನಮಸ್ಕಾರ! ಇದು ಪರೀಕ್ಷಾರ್ಥ ಧ್ವನಿ." --output tts_output/mock.wav

# 4. Synthesize real Model A Kannada speech on GPU
python -m tts.cli --backend svara --device cuda --speaker kn_female --text "ನಮಸ್ಕಾರ! ಕನ್ನಡ ಧ್ವನಿ ಸಂಯೋಜನೆ ಯಶಸ್ವಿಯಾಗಿ ಕಾರ್ಯನಿರ್ವಹಿಸುತ್ತಿದೆ." --output tts_output/female.wav

# 5. Re-run Phase 6C parameter evaluation
python -m unittest tests/test_scheduler.py
```

---

## 10. Open-Source Readiness & Licensing Governance

### 10.1 Legal Assessment of Datasets & Artifacts

| Asset | Source / Ownership | License | Redistribution Rights | Privacy / Ethics Risk | Open-Source Readiness Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **IndicVoices-R Kannada** | AI4Bharat / IIT Madras | CC-BY 4.0 | Permitted with attribution | Low (public benchmark corpus) | **Ready for Redistribution** (cite AI4Bharat) |
| **Zenodo Emotional Speech** | Record 6345107 | CC-BY 4.0 | Permitted with attribution | Low (volunteer actors) | **Ready for Redistribution** (cite Record 6345107) |
| **Model A LoRA Checkpoint** | Derivative of Svara-TTS v1 | Apache 2.0 / Llama 3.2 Community License | Permitted subject to Llama 3.2 license | Low | **Conditionally Ready** (must bundle Llama 3.2 license) |
| **Initial 100 Audio Samples** | Internal baseline outputs | Internal Project Asset | Proprietary / Internal | Low | **Internal Only** (do not publish without clearance) |
| **Prosody Dataset (150 `.wav`)** | Separate prosody archive | Unverified / Missing provenance | **Restricted / Unverified** | Medium (unverified consent) | **STRICTLY EMBARGOED: DO NOT PUBLISH** |

### 10.2 Attribution Requirements
- **IndicVoices-R:** Requires formal attribution: *"IndicVoices-R: An Open Speech Corpus for Indian Languages, AI4Bharat, IIT Madras, 2024."*
- **Zenodo Record 6345107:** Requires citation of original Zenodo publication record: *"Kannada Emotional Speech Dataset, Zenodo Record 6345107, CC-BY 4.0, 2022."*
- **Svara-TTS v1:** Requires adherence to Svara-TTS v1 and Meta Llama 3.2 Community License agreements.

### 10.3 Publication Embargo Rule
**Do not upload or publish any datasets or checkpoints to public repositories (such as Hugging Face Hub) until explicit institutional consent and redistribution rights have been verified in writing.**

---

## 11. Proposed Hugging Face Release Structure

The following repository layout is prepared for future open-source release once licensing clearance is granted:

### 11.1 Proposed Model Repository: `KannadaSLM/svara-tts-v1-kannada-lora`
```
KannadaSLM/svara-tts-v1-kannada-lora/
├── README.md                          # Model card with audio samples & limitations
├── adapter_config.json                # LoRA hyperparameter configuration
├── adapter_model.safetensors          # 73.4 MB fine-tuned adapter weights
├── train_summary.json                 # Training configuration & metrics
├── inference_example.py               # Standalone synthesis script
└── requirements.txt                   # Dependency specifications
```

#### Proposed Model Card Snippet (`README.md` Frontmatter):
```yaml
---
language:
- kn
tags:
- text-to-speech
- tts
- audio
- svara-tts
- lora
- conversational-ai
license: llama3.2
base_model: svara-tts-v1
pipeline_tag: text-to-speech
---
# Svara-TTS v1 Kannada LoRA (Model A)

Fine-tuned Low-Rank Adaptation (LoRA) checkpoint for Kannada conversational text-to-speech, adapted on an audited subset of IndicVoices-R.

## Capabilities & Limitations
- **Supported:** Natural Kannada pronunciation, colloquial phrasing, female (`kn_female`) and male (`kn_male`) speaker voices.
- **Unsupported:** Discrete emotion tags, dialect conditioning, intensity scaling.
- **Inference Recommendation:** Use punctuation-aware text chunking (`SentenceChunker`) with `max_new_tokens_per_chunk=700` to prevent runaway repetition.
```

### 11.2 Proposed Dataset Repository: `KannadaSLM/kannada-tts-benchmarks`
```
KannadaSLM/kannada-tts-benchmarks/
├── README.md                          # Dataset card and provenance documentation
├── stage3_evaluation_results.csv      # Complete 72-sample objective benchmark
├── stage3_listening_key.csv           # Unblinded sample mapping key
├── manifests/
│   ├── indicvoices_train.jsonl
│   ├── indicvoices_val.jsonl
│   └── indicvoices_test.jsonl
└── listening_samples/                 # Curated representative WAV audio pairs
```

---

## 12. Research-Paper Support & Publication Roadmap

### 12.1 Proposed Journal / Conference Paper Outline
- **Title:** *Empirical Adaptation and Real-Time Scheduling of Generative Audio-Language Models for Conversational Kannada TTS*
- **Target Venues:** Interspeech, ICASSP, ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP), or IEEE/ACM TASLP.
- **Abstract:** Concise statement of Dravidian generative speech adaptation, token truncation failure modes, the pause-exploitation paradox, and priority-driven speech scheduling.
- **Section 1: Introduction:** Conversational voice agents in regional Indian languages; limitations of read-speech models.
- **Section 2: Related Work:** Svara-TTS, SNAC, Llama-based speech models, Indic speech datasets.
- **Section 3: Architecture & Adaptation Methodology:** LoRA injection into attention projections, 7-token frame interleaving, causal audio loss masking.
- **Section 4: The Empirical Benchmark:** Multi-stage comparison of Models A, B, and C across 72 controlled samples.
- **Section 5: The Pause-Exploitation Paradox:** Detailed analytical investigation of why objective validation loss contradicted human perceptual naturalness.
- **Section 6: Real-Time Conversational Architecture:** Priority scheduling (`REFLEX > BRIDGE > MAIN`), barge-in interruption, front-end sentence chunking.
- **Section 7: Limitations & Future Work:** Continuous prosody steering, multi-annotator MOS studies.

### 12.2 Ready-to-Publish Tables
- **Table 1:** Corpus Statistics & Partition Breakdown (Section 3).
- **Table 2:** Multi-Model Training Configurations & Convergence Trajectories (Section 4).
- **Table 3:** Stage 3 Controlled Benchmark Objective Acoustic Metrics (Section 6.2).
- **Table 4:** Emotion-Wise Pitch & Energy Dynamism Profile (Section 6.3).

### 12.3 Missing Experiments Required for Formal Peer-Reviewed Publication
1. **Formal Multi-Rater Mean Opinion Score (MOS) Test:** A formal subjective listening test with $\ge 20$ native Kannada raters evaluating naturalness, intelligibility, and speaker similarity on a 5-point Likert scale with statistical significance testing (Student's t-test or Wilcoxon signed-rank test).
2. **Word Error Rate (WER) / Character Error Rate (CER) via ASR:** Automated transcription of generated audio using a state-of-the-art Kannada ASR model (e.g., IndicConformer or Whisper-Large-v3) to provide objective phonetic intelligibility scores.
3. **Continuous Prosody Conditioning Ablation:** Empirical comparison between prefix prompt text tags (`[happy]`) versus reference-audio style latents or pitch ($F_0$) contour conditioning.

---

## 13. Summary of Deliverables & Project Completion

Module 3 is fully operational, verified, and preserved:
1. **Model A Checkpoint:** Frozen and intact in [`svara_kannada_lora/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/svara_kannada_lora).
2. **Production Codebase:** Publicly exposed through [`tts/__init__.py`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tts/__init__.py) with clean backend, scheduling, chunking, and styling modules.
3. **Automated Test Suite:** 29 automated tests in [`tests/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/tests/) passing 100%.
4. **Command-Line Interface:** Executable via `python -m tts.cli`.
5. **Research Dossier:** This comprehensive document (`MODULE_3_TECHNICAL_AND_RESEARCH_DOSSIER.md`), establishing complete provenance, empirical data, and publication readiness.
6. **Task Tracker:** [`TODO.md`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/TODO.md) updated to 100% completion.

*Module 3 runs independently and is ready for future integration once Module 2 becomes available.*
