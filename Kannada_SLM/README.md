# KannadaSLM

A Kannada-focused Small Language Model research project.

## Research Question

> How does Kannada language adaptation differ when starting from a general-purpose
> foundation (Qwen2.5-1.5B) versus an Indic-oriented foundation (Lumma-0.6B)?

## Experiment Architecture

```
                 KannadaSLM
                     │
        ┌────────────┴────────────┐
        ↓                         ↓
 Qwen2.5-1.5B Base          Lumma-0.6B Base
        │                         │
 Qwen tokenizer             Indic tokenizer
        │                         │
        ├── 10M CPT ────────┐    ├── 10M CPT
        │                   │    │
        └── 100M CPT        │    │
            (existing)      │    │
                            ↓    ↓
                         Eval v1
                            │
                            ↓
                    compare adaptation
```

Reference baseline (not a CPT starting point):
```
Lumma-0.6B-Instruct → Eval v1
```

## Experiments

| ID | Foundation       | Tokenizer | CPT Data | Checkpoint                   | Status   |
|----|------------------|-----------|----------|------------------------------|----------|
| A1 | Qwen2.5-1.5B     | Qwen BPE  | 10M      | `checkpoints/qwen/M1-Qwen-10M`   | Planned  |
| A2 | Qwen2.5-1.5B     | Qwen BPE  | 100M     | `checkpoints/qwen/M1-Qwen-100M`  | Done     |
| B1 | Lumma-0.6B-Base  | Lumma     | 10M      | `checkpoints/lumma/M1-Lumma-10M`  | Next     |

Controlled comparison: **A1 vs B1** (same corpus, same sequence length, same optimizer,
same learning rate policy, same number of tokens, same evaluation set).

## Tokenizer Efficiency

Measured on the Kannada Eval v1 prompt corpus:

| Metric               | Qwen2.5-1.5B | Lumma-0.6B |
|----------------------|---------------|------------|
| Tokens / word        | ~10.5         | ~1.86      |
| Tokens / character   | (TBD)         | (TBD)      |
| Characters / token   | (TBD)         | (TBD)      |

> On our sampled Kannada benchmark, Lumma produced substantially fewer tokens
> than Qwen for equivalent text. Full efficiency analysis (training throughput,
> GPU memory, inference tok/s) is part of the evaluation plan.

## Repository Structure

```
Kannada_SLM/
├── configs/                  # YAML training configs (tracked)
│   ├── qwen_cpt.yaml
│   └── lumma_cpt.yaml
│
├── models/                   # Lightweight model documentation (tracked)
│   ├── qwen/model_profile.md
│   └── lumma/model_profile.md
│
├── scripts/
│   ├── cpt/train_cpt.py      # Unified CPT runner (config-driven)
│   ├── evaluation/
│   │   ├── test_battery.py    # Kannada Eval v1 definitions
│   │   ├── evaluate_baseline.py  # Generation + efficiency metrics
│   │   └── evaluate_cpt.py   # Validation loss / perplexity
│   └── sft/                  # Upcoming SFT stage
│
├── evaluations/              # Evaluation results (tracked)
│   ├── qwen/
│   └── lumma/
│
├── checkpoints/              # Model weights (.gitignored)
│   ├── qwen/
│   └── lumma/
│
├── data/                     # Training/validation data (.gitignored)
│   └── cpt/
│       ├── train_10m.jsonl
│       ├── train_100m.jsonl
│       └── validation_fixed.jsonl  # Fixed held-out eval corpus
│
└── README.md
```

## Usage

### Run CPT

```bash
python scripts/cpt/train_cpt.py --config configs/lumma_cpt.yaml
python scripts/cpt/train_cpt.py --config configs/qwen_cpt.yaml
```

### Evaluate on Kannada Eval v1

```bash
# Generation + efficiency metrics
python scripts/evaluation/evaluate_baseline.py \
    --model FrontiersMind/Lumma-0.6B-Base \
    --label lumma-base \
    --output evaluations/lumma/baseline_base_eval.json \
    --trust-remote-code

# Validation loss / perplexity
python scripts/evaluation/evaluate_cpt.py \
    --model FrontiersMind/Lumma-0.6B-Base \
    --label lumma-base \
    --output evaluations/lumma/baseline_base_loss.json \
    --trust-remote-code
```

## Research Stages

Each stage answers a different question:

| Stage                   | Question                                                        |
|-------------------------|-----------------------------------------------------------------|
| Qwen vs Lumma (10M)    | Foundation/tokenizer differences in Kannada adaptation          |
| 10M vs 100M CPT        | How does Kannada adaptation scale with data?                    |
| Base vs CPT             | Does Kannada CPT actually improve the model?                    |
| CPT vs SFT              | Does instruction tuning fix the behavior gap?                   |
| Tokenizer analysis      | How does Kannada tokenization affect training/inference cost?   |

## Hardware

- GPU: NVIDIA RTX 6000 Ada Generation (48 GB VRAM)
- PyTorch: 2.14.0+cu132
- Transformers: 5.17.0

## License

Research project. Models used under their respective licenses (Apache 2.0).
