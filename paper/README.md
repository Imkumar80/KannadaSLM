# Paper Research Log

This directory contains the reproducibility layer for the KannadaSLM technical report.

## Current paper thesis

The project studies efficient Kannada adaptation of a small foundation model through tokenizer analysis, continual pretraining, and targeted SFT.

The central methodological question is whether improvements in language-modeling proxies translate into useful Kannada task behavior.

## Files

- `EVALUATION_PROTOCOL.md` — frozen evaluation rules
- `EXPERIMENT_REGISTRY.csv` — experiment inventory and status
- `RESULTS_SCHEMA.md` — required fields for paper-ready results

## Rules

1. Freeze evaluation before the final SFT comparison.
2. Keep raw generations and large result files out of Git.
3. Record the Git commit for every experiment.
4. Never replace failed runs with retrospective edits.
5. Distinguish completed, in-progress, planned, and exploratory experiments.
6. Do not turn hypotheses into conclusions.
7. Cite the exact experiment ID behind every paper claim.

## Planned final figure set

1. Tokenization efficiency comparison.
2. CPT scaling: validation PPL/loss versus training tokens.
3. Proxy metrics versus task correctness.
4. Repetition/EOS behavior across checkpoints.
5. Final model comparison: Base vs Instruct vs CPT vs CPT+SFT.
