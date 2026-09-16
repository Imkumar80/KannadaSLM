# Qwen2.5-1.5B — Model Profile

## Identity
- **Model**: `Qwen/Qwen2.5-1.5B`
- **Organization**: Alibaba Cloud (Qwen Team)
- **License**: Apache 2.0
- **Role in KannadaSLM**: Experiment A — General-purpose foundation

## Architecture
- **Parameters**: ~1.5 Billion
- **Type**: Decoder-only Transformer
- **Hidden size**: 1536
- **Layers**: 28
- **Attention heads**: 12 (with GQA)
- **KV heads**: 2
- **Context length**: 131,072 tokens (RoPE)
- **Vocabulary**: 151,665 tokens

## Tokenizer Characteristics (Kannada)
- **Type**: BPE (tiktoken-based)
- **Kannada fertility**: ~10.5 tokens/word (measured on Kannada eval corpus)
- **Observation**: Qwen's tokenizer was not designed with Indic scripts as a priority.
  Kannada text is fragmented into many small sub-word pieces, increasing
  sequence length and training/inference cost for Kannada workloads.

## Pretraining
- Trained on a large multilingual corpus (details in Qwen2.5 technical report).
- Kannada is present but as a small fraction of the total training mix.
- The model has general multilingual capability but limited Kannada fluency.

## Experiments Using This Model
| Experiment | Data     | Checkpoint            |
|------------|----------|-----------------------|
| A1         | 10M CPT  | `checkpoints/qwen/M1-Qwen-10M`  |
| A2         | 100M CPT | `checkpoints/qwen/M1-Qwen-100M` |
