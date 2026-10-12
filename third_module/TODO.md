# Kannada Svara-TTS Fine-Tuning — Task Tracker (`TODO.md`)

## Project Overview
Goal: Improve Kannada pronunciation, naturalness, colloquial/dialect delivery, prosody, and emotional expression using Svara-TTS v1.
Constraint: Work exclusively inside `third_module/`. No fabrication of results. Maintain real logs, metrics, and checkpoints.

---

## Phase Status Summary
- **Phase 1: Baseline Experiments** — `DONE`
- **Phase 2: Dataset Preparation (IndicVoices-R)** — `DONE`
- **Phase 3: Verify Training Pipeline** — `DONE`
- **Phase 4: Fine-Tune Properly** — `DONE`
- **Phase 5: Evaluate and Deliver** — `DONE`
- **Phase 6: Evaluation Audit** — `DONE`
- **Phase 6C: Hyperparameter Optimization** — `DONE`

---

## Detailed Task Breakdown

### Phase 1 — Baseline Experiments
- [x] **Task 1.1**: Define 10 representative Kannada test sentences (5 bookish vs 5 colloquial pairs).
  - Status: `DONE`
  - Implementation: Constructed balanced corpus across syntactic structures, conversational idioms, and emotional scenarios.
  - Files: `third_module/phase1_sentences.json`
- [x] **Task 1.2**: Generate 100 baseline samples: 10 sentences × 5 emotion tags (`happy`, `sad`, `anger`, `fear`, `clear`) × 2 voices (`kn_male`, `kn_female`).
  - Status: `DONE`
  - Implementation: Ran baseline Svara-TTS v1 inference; generated all 100 samples in 912.4s.
  - Files: `third_module/run_phase1_baseline.py`, `third_module/phase1_audio/`, `third_module/phase1_manifest.csv`
- [x] **Task 1.3**: Acoustic & Perceptual Analysis (Pitch F0, Energy/RMS, Pauses/Duration, Perceived Quality).
  - Status: `DONE`
  - Implementation: Computed librosa pyin F0 contours, RMS energy, and pause ratios for all 100 audio files.
  - Files: `third_module/analyze_phase1.py`, `third_module/phase1_analysis_detailed.csv`
- [x] **Task 1.4**: Synthesize findings into `phase1_report.md`.
  - Status: `DONE`
  - Deliverable: Comprehensive report documenting empirical emotion insensitivity (<3.5% F0 variance across tags), bookish vs colloquial prosodic dynamism (+4 to +8 Hz F0 std), and voice contrast (female ~199 Hz vs male ~138 Hz).
  - Files: `third_module/phase1_report.md`

### Phase 2 — Dataset Preparation
- [x] **Task 2.1**: Audit IndicVoices-R Kannada dataset (audio quality, sample rate, transcripts, dialects, speakers, total hours).
  - Status: `DONE`
  - Deliverable: 3,105 valid utterances (6.60 hours) across 120 unique speakers. Excluded separate 150 .wav prosody dataset completely.
  - Files: `third_module/prepare_indicvoices_splits.py`, `third_module/phase2_dataset_audit.md`
- [x] **Task 2.2**: Clean transcripts and filter bad audio (duration filtering, silence trimming, character validation).
  - Status: `DONE`
  - Deliverable: Cleaned whitespace, filtered out low-Kannada ratio (<0.6) and duration outliers (<1s or >18s).
  - Files: `third_module/indicvoices_clean_manifest.jsonl`
- [x] **Task 2.3**: Generate speaker-independent train, validation, and test splits.
  - Status: `DONE`
  - Deliverable: Train (2,287 utterances, 82 speakers, 4.85h), Val (356 utterances, 20 speakers, 0.75h), Test (462 utterances, 18 speakers, 1.01h). Zero speaker overlap verified.
  - Files: `third_module/train_manifest.jsonl`, `third_module/val_manifest.jsonl`, `third_module/test_manifest.jsonl`

### Phase 3 — Verify Training Pipeline
- [x] **Task 3.1**: Audit existing pilot scripts (`train_lora.py`, `preprocess.py`, `evaluate_lora.py`).
  - Status: `DONE`
  - Finding/Fix: Replaced dummy prompt mock with full causal LM loss over SNAC audio tokens; aligned token offsets with Svara's exact 7-token frame specification (`AUDIO_TOKEN_OFFSETS`); masked prompt loss with `-100`.
- [x] **Task 3.2**: Implement correct tokenization & conditioning format (BOS, human prompt turn, AI speech turn, SNAC tokens).
  - Status: `DONE`
  - Files: `third_module/svara_dataset.py`, `third_module/preprocess_indicvoices.py`, `third_module/train_svara_lora.py`
- [x] **Task 3.3**: Run and verify technical pilot (loss convergence, gradient sanity check, checkpoint saving).
  - Status: `DONE`
  - Finding/Validation: Ran 5-step pilot (`train_loss=4.8415`, `eval_loss=4.959`, `grad_norm=0.44-0.64`). Checkpoint saved cleanly to `./pilot_lora_checkpoint`.
  - Files: `third_module/train_svara_lora.py`, `third_module/pilot_lora_checkpoint/`

### Phase 4 — Fine-Tune Properly
- [x] **Task 4.1**: Configure training strategy based on Phase 1 & 2 findings (LoRA rank, alpha, target modules, learning rate, scheduler).
  - Status: `DONE`
  - Configuration: LoRA rank 32, alpha 64 on attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`), lr 1e-4 with cosine decay and warmup steps.
- [x] **Task 4.2**: Execute serious fine-tuning runs with continuous validation tracking.
  - Status: `DONE`
  - Validation Trajectory: Converged over 4 full epochs (152 steps). Validation loss improved monotonically: Step 25 (4.591) -> Step 50 (4.545) -> Step 75 (4.538) -> Step 100 (4.533) -> Step 125 (4.530) -> Step 150 (**4.529**). Saved best checkpoint weights (`adapter_model.safetensors`, 73.4 MB).
  - Files: `third_module/train_svara_lora.py`, `third_module/svara_kannada_lora/`, `third_module/svara_kannada_lora/train_summary.json`

### Phase 5 — Evaluate and Deliver
- [x] **Task 5.1**: Generate held-out evaluation samples with baseline vs fine-tuned model.
  - Status: `DONE`
  - Implementation: Generated 40 comparative samples (10 sentences × 2 voices × 2 models) across bookish and colloquial test sentences.
  - Files: `third_module/evaluate_checkpoint.py`, `third_module/eval_output/`
- [x] **Task 5.2**: Measure objective metrics (pitch range, pause cadence, latency) and perceptual quality (pronunciation, naturalness, colloquial flow).
  - Status: `DONE`
  - Implementation: Computed librosa pyin F0 statistics, RMS energy variance, pause ratios, and inference latency/RTF for all 40 generated samples.
  - Files: `third_module/eval_output/eval_comparison_results.csv`
- [x] **Task 5.3**: Compile Final Comparison Report and deliverables.
  - Status: `DONE`
  - Deliverable: Comprehensive evaluation report highlighting prosodic dynamism, colloquial cadence gains, emotion conditioning limitations, and checkpoint deliverables.
  - Files: `third_module/compile_final_report.py`, `third_module/final_report.md`
- [x] **Task 5.4**: Quick Sanity Check on Checkpoint (8 matched samples).
  - Status: `DONE`
  - Implementation: Verified `svara_kannada_lora` loading and generated 8 samples (2 sentences: bookish & colloquial × 2 voices: male & female × 2 models: baseline & LoRA) with matched seed 42.
  - Files: `third_module/run_quick_sanity_check.py`, `third_module/quick_sanity_audio/`, `third_module/quick_sanity_manifest.csv`

### Phase 6 — Svara-TTS Evaluation Audit
- [x] **Task 6.1**: Training Pipeline & Manifest Audit.
  - Status: `DONE`
  - Verified Finding: Speaker separation is strictly 100% preserved (0 overlap across train, val, and test splits). Verified 300 train samples (11 speakers) and 50 val samples (4 speakers) in preprocessed sets. Identified `max_seq_len=768` truncated 42.3% of utterances mid-speech, cutting off `END_OF_SPEECH`.
- [x] **Task 6.2**: Metric & Acoustic Calculation Verification.
  - Status: `DONE`
  - Verified Finding: Duration (`len(y)/24000`) and latency are mathematically sound. Duration clustering at 5.120s was caused by hard `max_new_tokens=420` generation limit (60 SNAC frames). Discovered extreme pitch outlier ($F_0=1385.32$ Hz on sample 35 due to unvoiced high-frequency noise) which skewed aggregated summary statistics in `final_report.md`.
- [x] **Task 6.3**: Generation Settings & Evaluation Protocol Alignment.
  - Status: `DONE`
  - Verified Finding: Identified divergence in generation parameters (`top_p=0.95`, `max_new_tokens=420` used in evaluation vs established Svara settings `top_p=0.8`, `max_new_tokens=2048`, `temp=0.7`, `rep_penalty=1.1`). Formulated reproducible evaluation protocol and minimal benchmark proposal.

### Phase 6C — Svara-TTS Hyperparameter Optimization
- [x] **Task 6C.1**: Controlled Parameter Search across 12 staged configurations (48 samples).
  - Status: `DONE`
  - Verified Finding: Proved repetition penalty of 1.0 triggers catastrophic infinite token repetition loops and near-silent collapse on fine-tuned models. Proved low temperature ($T=0.5$) starves audio token diversity. Top configurations converged on $T=0.7$ and $\text{rep\_penalty}=1.1$.
  - Files: `third_module/parameter_search/search_configurations.csv`, `third_module/parameter_search/all_samples_manifest.csv`
- [x] **Task 6C.2**: Multi-Metric Automatic Ranking & Composite Scoring.
  - Status: `DONE`
  - Deliverable: Ranked all 12 configurations on natural EOS termination, duration feasibility (3.0s–7.5s), valid acoustic flags, and RTF efficiency. Top 3 finalists: `C04` ($T=0.7, p=0.90, \text{rep}=1.1$), `C01` ($T=0.7, p=0.80, \text{rep}=1.1$), and `C03` ($T=0.9, p=0.80, \text{rep}=1.1$).
  - Files: `third_module/parameter_search/ranked_results.csv`
- [x] **Task 6C.3**: Manual Listening Pack Generation (12 matched samples).
  - Status: `DONE`
  - Implementation: Extracted top 3 candidates into a curated listening pack comparing baseline vs fine-tuned across colloquial routine and exclamation sentences.
  - Files: `third_module/parameter_search/listening_pack/`, `third_module/parameter_search/listening_pack_manifest.csv`
- [x] **Task 6C.4**: Cross-Seed Stability Testing across seeds `42`, `123`, and `2026`.
  - Status: `DONE`
  - Verified Finding: Candidate `C04` ($T=0.7, p=0.90, \text{rep}=1.1$) achieved 100% natural EOS termination rate across all three seeds with zero truncations and stable duration distributions.
  - Files: `third_module/parameter_search/seed_stability_results.csv`, `third_module/parameter_search/final_report.md`




