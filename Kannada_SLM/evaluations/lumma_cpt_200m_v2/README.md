# Lumma 200M CPT generation evaluation

## Result

The completed one-epoch checkpoint is **not recommended for assistant-style downstream use** based on the current fixed 18-prompt generation battery. Its held-out causal loss improves, while generated responses show more immediate stops and repetition. This battery is automatic and small; semantic correctness and Kannada fluency have not been reviewed by people.

The comparison used the pinned `FrontiersMind/Lumma-0.6B-Base` revision `b7c0fcf5997614e74d629c5f4991d02b518e7959`, the same validation bytes (SHA-256 `252e763c7d7016cd58a8af37b3613cf03128c33367aa70aed6c493b96691feda`), the same Kannada Eval v1 battery, greedy decoding, and 64 new tokens. The base and CPT outputs in `generation_token_diagnostics.json` were matched against `fixed_generation_suite.json` by category and prompt/turn identity; both sets of text match. The earlier comparison flag had compared different category serialization orders and was corrected without running inference again.

| Measure | Base Lumma | 200M CPT |
|---|---:|---:|
| Held-out loss | 3.087415 | 2.760876 |
| Perplexity | 21.9203 | 15.8137 |
| Empty responses | 5/18 (27.78%) | 12/18 (66.67%) |
| Mean bigram repetition | 0.4868 | 0.6859 |
| Mean trigram repetition | 0.4354 | 0.6344 |
| Mean unique-word ratio | 0.4212 | 0.2473 |

Lower held-out loss means better next-token fit on this validation corpus; it does not establish better instruction following or user-facing generation.

## Token-level diagnosis

`generation_token_diagnostics.json` contains the prompts, input IDs, decoded prompt, generated IDs and token strings, first generated ID/token, EOS/PAD positions, raw and postprocessed decode, and stopping reason for base and CPT. For all 12 empty CPT outputs, the model generated token ID `0` (`<|endoftext|>`) as its first and only token. EOS is removed by `skip_special_tokens=True`, which correctly yields empty displayed text. Thus the empty output is not caused by stripping ordinary text or a faulty stop condition. The base emitted immediate EOS on five prompts. The six nonempty CPT responses all consumed the 64-token budget; several show repeated text.

The generation helper retains the existing prompt API and greedy decoding behavior. It now records token-level evidence and chooses the PAD ID with an explicit `None` check. Lumma has PAD ID 3 in this run, so the PAD change did not cause or explain the observed results. Both base and CPT report the same tokenizer backend signature. The decoded prompts begin with `<|im_start|>`, as produced by the Lumma wrapper.

Training used raw source-document text, with that same wrapper behavior and one terminal EOS per document; the training records do not use user/assistant role turns. The fixed battery uses instruction-like prompts without an assistant chat template. This task/format gap and increased learned document-ending behavior are plausible explanations for immediate EOS and repetition, but the available evidence does not isolate causation. No decoding constraint is presented as a repair.

The retained training trajectory has 24,533 steps and 25 logged validation evaluations. Validation loss fell from 2.810060 at step 1,000 to 2.748794 at the end, reaching 2.748780 at step 23,000. Generation diagnostics at checkpoints 23,000 and 24,000 already show 12/18 immediate-EOS empties, identical to the final checkpoint. Only the last three checkpoints were retained, so the first step at which generation quality regressed is unknown.

## What changed and verification

The diagnostic runner is `scripts/evaluation/diagnose_lumma_generation.py`; token-level helpers are in `scripts/evaluation/evaluate_baseline.py`. The changes add evidence capture and correct PAD-ID handling when the ID is zero. They do not alter the prompt, decoding settings, training data, model weights, or evaluation outputs. Tests are in `scripts/evaluation/test_generation_diagnostics.py`.

The dataset freeze, audit manifest, training waiver, and historical status are unchanged. The waiver covered the user's authorized run only; the historical training-time bytes remain unverifiable. This evaluation does not make the historical audit pass and does not alter its gate.

## Follow-up before another training run

First have Kannada reviewers assess a versioned prompt set for instruction following, factual adequacy, fluency, and continuation quality. Then run a small, disposable pilot from the pinned base checkpoint with checkpoints saved at the start and at several early token fractions. At each point, evaluate both raw-document continuation and the instruction-style battery with identical tokenizer and decoding settings. Keep training data, EOS policy, and prompts fixed for the first pilot so the progression is observable. If immediate EOS rises early, a separately controlled EOS/document-boundary ablation can test that mechanism; if only instruction prompts degrade, test a task-format-matched adaptation separately. Set a pre-registered stop rule requiring no increase in empty generations, no material repetition regression, and no human-rated relevance/fluency regression versus base. Keep the current final checkpoint as a read-only comparison and do not continue training from it. No retraining was started for this evaluation.
