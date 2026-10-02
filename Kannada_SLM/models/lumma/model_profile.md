# FrontiersMind/Lumma-0.6B — Model Profile

## Identity
- **Model**: `FrontiersMind/Lumma-0.6B-Base`
- **Instruct variant**: `FrontiersMind/Lumma-0.6B-Instruct` (reference baseline only)
- **Organization**: FrontiersMind
- **License**: Apache 2.0
- **Role in KannadaSLM**: Experiment B — Indic-oriented foundation

## Architecture
- **Parameters**: ~600 Million
- **Type**: Decoder-only Transformer (`LummaForCausalLM`)
- **Hidden size**: 1440
- **Layers**: 30
- **Attention heads**: 16 (query), 8 (key/value — GQA)
- **Head dimension**: 90
- **Feed-forward**: SwiGLU, intermediate size 3280
- **Context length**: 12,288 tokens (RoPE, theta=1e6)
- **Vocabulary**: 131,072 tokens
- **Special features**:
  - Shared KV attention (KV derived from shared latent)
  - Factorized tied embeddings (rank 512)
  - QK normalization with RMSNorm
- **Precision**: bfloat16
- **VRAM**: ~1.2 GB (inference, bf16)
- **Requires**: `trust_remote_code=True`

## Tokenizer Characteristics (Kannada)
- **Type**: Custom (Indic-optimized)
- **Vocabulary**: 131,072 tokens
- **Kannada fertility**: ~1.86 tokens/word (measured on Kannada eval corpus)
- **Observation**: Lumma's tokenizer was designed with Indic languages as a first-class
  target. Kannada words are typically encoded as 1–2 tokens, yielding ~5× fewer tokens
  than Qwen for equivalent Kannada text. This has direct implications for sequence
  length, training throughput, and inference cost.

## Pretraining
- Trained **from scratch** on **1 Trillion tokens**.
- Natively supports 11 languages: English, Hindi, Bengali, Tamil, Telugu,
  Kannada, Malayalam, Marathi, Gujarati, Punjabi, Odia.
- Kannada is part of the primary pretraining objective, not an afterthought.

## Instruct Variant (Reference Baseline)
- `Lumma-0.6B-Instruct` was further trained with SFT + DPO (pre-RL checkpoint).
- We evaluate it on Kannada Eval v1 to answer: "What does the already
  instruction-tuned Lumma do on Kannada before our CPT/SFT?"
- It is **not** used as a CPT starting point.

## Experiments Using This Model
| Experiment | Data     | Checkpoint                        | Notes                              |
|------------|----------|-----------------------------------|------------------------------------|
| B1         | 10M CPT  | `checkpoints/lumma/M1-Lumma-10M`  | Initial run, 3,517 docs            |
| B2         | 100M CPT | `checkpoints/lumma/M1-Lumma-100M` | Fresh data, zero overlap with B1   |

## Key Differences from Qwen

| Property              | Qwen2.5-1.5B         | Lumma-0.6B           |
|-----------------------|----------------------|----------------------|
| Parameters            | ~1.5B                | ~0.6B                |
| Pretraining tokens    | Not disclosed        | 1T                   |
| Indic-native          | No                   | Yes                  |
| Kannada tokens/word   | ~10.5                | ~1.86                |
| Context length        | 131K                 | 12K                  |
| VRAM (bf16 inference) | ~3.5 GB              | ~1.2 GB              |

> **Note**: These two models differ in parameter count, architecture, pretraining
> corpus, tokenizer design, and vocabulary. A comparative experiment between them
> measures the combined effect of all these differences on Kannada adaptation,
> not any single variable in isolation.
