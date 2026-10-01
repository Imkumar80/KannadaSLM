# Lumma 100M CPT Experiment — Implementation Plan

## Goal

Run a **100M character** CPT on `FrontiersMind/Lumma-0.6B-Base` with scientifically rigorous tracking, using **fresh data only** (no overlap with the 10M run), and produce evidence for whether Lumma's tokenizer advantage translates into real Kannada quality at scale.

## Data Overlap Problem

> [!CAUTION]
> **Confirmed:** `train_100m.jsonl` (36,486 docs) contains `train_10m.jsonl` (3,517 docs) as a prefix — identical doc_ids in the same order. Training on `train_100m.jsonl` as-is would re-expose the model to the exact same 10M data, risking overfitting and making it impossible to attribute improvements to scale vs. memorization.

### Solution: Build a fresh 100M corpus

We have **376,347 source documents** in `data/final/train.jsonl` (~2 GB). We'll:
1. Extract the 3,517 doc_ids already used in `train_10m.jsonl`
2. Sample **new** documents from the remaining ~372K docs until we reach 100M characters
3. Save as `data/cpt/train_100m_fresh.jsonl`

---

## Proposed Changes

### 1. Data Preparation

#### [NEW] [build_lumma_100m_corpus.py](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/scripts/build_lumma_100m_corpus.py)

Script to build a deduplicated 100M-character corpus:
- Reads `train_10m.jsonl` to collect excluded doc_ids
- Reads `data/final/train.jsonl` as the source pool
- Shuffles (seed=42) and selects docs until 100M character budget is met
- Validates zero overlap with 10M data
- Saves to `data/cpt/train_100m_fresh.jsonl`
- Outputs corpus stats JSON to `evaluations/corpus_stats/lumma_100m_corpus_stats.json`

---

### 2. Training Configuration

#### [NEW] [lumma_100m_cpt.yaml](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/configs/lumma_100m_cpt.yaml)

```yaml
model:
  name: "FrontiersMind/Lumma-0.6B-Base"
  trust_remote_code: true
  torch_dtype: "bfloat16"

data:
  train_file: "data/cpt/train_100m_fresh.jsonl"
  validation_file: "data/cpt/validation_fixed.jsonl"
  text_column: "text"

tokenizer:
  max_length: 1024
  add_special_tokens: false

training:
  output_dir: "checkpoints/lumma/M1-Lumma-100M"
  num_train_epochs: 1.0
  learning_rate: 2.0e-5
  lr_scheduler_type: "cosine"
  warmup_steps: 200
  per_device_train_batch_size: 2
  per_device_eval_batch_size: 2
  gradient_accumulation_steps: 4
  weight_decay: 0.01
  bf16: true
  logging_steps: 50
  save_steps: 500
  eval_steps: 500
  save_total_limit: 3
  report_to: "none"
```

> [!IMPORTANT]
> **Key differences from 10M config:**
> - `warmup_steps: 200` (longer warmup for 10x data)
> - `logging_steps: 50` (less frequent logging to reduce overhead)
> - `save_steps/eval_steps: 500` (fewer checkpoints, each covers more data)
> - `save_total_limit: 3` (keep more checkpoints for analysis)
> - Points to `train_100m_fresh.jsonl` (no overlap)

---

### 3. Training Script Enhancement

#### [MODIFY] [train_cpt.py](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/scripts/cpt/train_cpt.py)

Add to the training summary output:
- `tokens_per_second`: total tokens / training time
- `total_train_tokens`: number of packed tokens actually trained on
- `total_train_chars`: sum of character counts from the raw JSONL
- `effective_context_coverage`: fraction of 1024-token windows that are fully packed (no padding waste)
- `steps_per_second`: training steps / time

These will be computed from the Trainer's log history and saved into `training_summary.json`.

---

### 4. Comprehensive Post-Training Evaluation

#### [NEW] [evaluate_lumma_100m.py](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/scripts/evaluation/evaluate_lumma_100m.py)

A single script that runs **all 8 evaluation dimensions** after training completes:

| # | Dimension | What it measures | How |
|---|---|---|---|
| 1 | **Validation Loss/PPL** | Language modeling quality (tokenizer-aware) | Run `evaluate_cpt.py`, also compute **per-character** cross-entropy to enable fair comparison with Qwen |
| 2 | **Kannada Eval v1** | Generation quality across 11 categories | Run `evaluate_baseline.py` with the 100M checkpoint |
| 3 | **Repetition Rate** | Degeneration detection | Compute bigram/trigram repetition rate across all generations |
| 4 | **Generation Samples** | Qualitative inspection | Save 10 curated prompts + outputs for manual review |
| 5 | **Throughput** | Training efficiency | tokens/sec, steps/sec from training_summary.json |
| 6 | **Character Exposure** | Data efficiency | Total raw characters trained on, chars/token ratio |
| 7 | **Context Coverage** | Sequence utilization | Avg tokens per 1024-window, padding waste |
| 8 | **10M vs 100M Delta** | Scaling behavior | Side-by-side comparison of all metrics against M1-Lumma-10M |

Outputs to: `evaluations/lumma/M1-Lumma-100M_comprehensive.json`

---

### 5. Comparison Visualization

#### [NEW] [visualize_lumma_scaling.py](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/scripts/evaluation/visualize_lumma_scaling.py)

Generates comparison charts:
1. **Loss curve**: Baseline → 10M → 100M progression
2. **Repetition rate**: 10M vs 100M bigram/trigram rates
3. **Kannada Eval radar**: 10M vs 100M across all eval categories
4. **Throughput dashboard**: tokens/sec, effective context, training time
5. **Per-character cross-entropy**: Fair comparison with Qwen (normalizing for tokenizer)

All saved to `evaluations/visualization/`

---

## Execution Order

1. **Build corpus** — `build_lumma_100m_corpus.py` (~5 min)
2. **Train** — `train_cpt.py --config configs/lumma_100m_cpt.yaml` (~hours, GPU dependent)
3. **Evaluate** — `evaluate_lumma_100m.py` (~10 min)
4. **Visualize** — `visualize_lumma_scaling.py` (~1 min)

## Verification Plan

### Automated Checks
- Corpus script validates **zero doc_id overlap** between 10M and 100M-fresh
- Corpus script prints character count, doc count, and source distribution
- Post-training eval asserts checkpoint loads successfully before running full battery

### Manual Verification
- Review generation samples in the comprehensive JSON for coherence improvements
- Compare repetition rates to confirm degeneration is reduced at 100M scale

## Open Questions

> [!IMPORTANT]
> 1. **Learning rate**: Should we keep `2e-5` (same as 10M) or reduce to `1e-5` for the longer run? Lower LR is common for larger-scale CPT to avoid catastrophic forgetting.
> 2. **Validation set**: Should we use the same `validation_fixed.jsonl` (for direct comparison with 10M) or create a fresh validation set too?
> 3. **Character budget**: Your source data is ~2GB (~2 billion chars). A 100M **character** corpus at ~3.82 chars/token for Lumma = ~26M tokens. Want to confirm: is the target 100M *characters* or 100M *Lumma tokens* (~382M characters)?
