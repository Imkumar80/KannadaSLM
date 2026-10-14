# KannadaSLM SFT Distillation Rollout

This document is the operating plan for growing Gemma 3 teacher-generated instruction data from the current 3K pilot to 10K and then 30K examples. It describes target quotas; it does **not** claim those datasets have already been generated.

## 1. Stage targets

The script's stage configuration is the source of truth for *pool-level* quotas:

| Stage | Behavior | Grounded | Multi-turn | Code-mixed / code | Facts | Total |
|---|---:|---:|---:|---:|---:|---:|
| 3K pilot | 1,350 | 600 | 600 | 300 | 150 | 3,000 |
| 10K expansion | 4,000 | 2,500 | 2,000 | 1,000 | 500 | 10,000 |
| 30K full run | 10,500 | 7,500 | 6,000 | 4,500 | 1,500 | 30,000 |

Stage transitions are designed to be cumulative. Keep the **same `--out-dir`** and `raw.jsonl` while moving from `3k` to `10k` to `30k`; the generator counts accepted rows already in `raw.jsonl` and adds only the pool deficits for the selected stage. Do not delete or overwrite `raw.jsonl` between stages.

Task types are sampled within each pool from available task banks. The table above enforces pool totals, not an exact quota for every task type; inspect `dataset_report.json` to see the actual task distribution.

## 2. Pools and validation

- **Behavior:** rewrite, advice, letters/messages, simple explanations, small talk and translation.
- **Grounded:** QA and summaries where the relevant passage is included in the user turn and checked against the answer.
- **Multi-turn:** contextual recall, correction, refinement and follow-up conversations. The expansion step accepts JSON arrays of 2–4 user turns; the generator creates an assistant response after every user turn.
- **Code-mixed/code:** natural Kannada with useful English technical terms. Latin characters are accepted for translation prompts, code prompts and code-mixed prompts, but the assistant response is validated according to the task's configuration.
- **Facts:** the fixed keyword-checked fact seeds plus passage-backed fact extraction. Passage-backed answers are checked for lexical grounding and numeric consistency.

Automated checks cannot establish that Kannada sounds natural. Review a random sample from every pool, particularly colloquial, multi-turn and code-mixed outputs, with a fluent Kannada speaker before training.

## 3. Prepare the teacher endpoint

Run the teacher in the environment where Gemma 3 is already available. The script supports both Ollama and OpenAI-compatible vLLM endpoints.

- Ollama defaults: `--host localhost --port 11434 --model gemma3:27b`
- vLLM: pass `--port 8000` and the **exact model ID** returned by `GET /v1/models`.

Do not assume a model ID. Verify it from the running server before starting a long job.

## 4. Generate the passage pool once

From the `Kannada_SLM/` directory:

```bash
python scripts/sft/distill_pools.py passages --n 7500 --out-dir data/sft_pools
```

7,500 passages provide bank capacity for the 30K stage's 7,500 grounded rows and can also supply passage-backed examples in the facts pool. Wikipedia text is licensed CC BY-SA; preserve required attribution and review the source/license before redistribution.

## 5. Expand prompts

Use the checked-in starter topic file. Example for vLLM:

```bash
python scripts/sft/distill_pools.py expand \
  --out-dir data/sft_pools \
  --host localhost --port 8000 --model <EXACT_MODEL_ID> \
  --k 12 --rounds 2 --topics-file configs/sft_topic_expansion.json \
  --eval-file evaluations/sft_eval_v1.json
```

For Ollama, use `--port 11434 --model gemma3:27b`.

The prompt bank is intentionally resumable: new accepted prompts are appended to `expanded_prompts.jsonl`; exact duplicate prompts/sequences are skipped. To add more capacity later, append new topic strings to a JSON file keyed by task kind (for example `mt_followup`, `codemixed`, `advice`) and run `expand` again. You can also rerun with a larger `--k`; earlier prompts are deduplicated. Inspect a sample of `expanded_prompts.jsonl` before generation, and avoid treating the starter catalog as enough for 30K without checking capacity.

A starter held-out benchmark is checked in at `evaluations/sft_eval_v1.json` (65 prompts across colloquial conversation, rewriting, advice, explanations, translation, code-mixed help, factual QA, grounded reading, multi-turn context and safety). Each case has an expected-behavior rubric, not a single gold answer. Have a fluent Kannada speaker review the wording and scoring rubrics before using it for model selection.

Pass `--eval-file evaluations/sft_eval_v1.json` to **both** `expand` and `generate`. The loader reads prompts under the JSON `cases` key and ignores metadata/rubric text. Keep the benchmark unchanged while comparing checkpoints; if you revise it later, save a new version rather than silently changing v1.

## 6. Smoke test, then 3K pilot

Smoke test uses a separate `data/sft_pools/smoke/` output folder, so it does not contaminate the main dataset:

```bash
python scripts/sft/distill_pools.py generate \
  --stage 3k --smoke-test --smoke-n 30 \
  --out-dir data/sft_pools \
  --passages-file data/sft_pools/passages.jsonl \
  --host localhost --port 8000 --model <EXACT_MODEL_ID> \
  --eval-file evaluations/sft_eval_v1.json
```

Then run the actual pilot into the main output folder:

```bash
python scripts/sft/distill_pools.py generate \
  --stage 3k --out-dir data/sft_pools \
  --passages-file data/sft_pools/passages.jsonl \
  --host localhost --port 8000 --model <EXACT_MODEL_ID> \
  --eval-file evaluations/sft_eval_v1.json --workers 4
python scripts/sft/distill_pools.py finalize --out-dir data/sft_pools
```

For Ollama, replace the endpoint/model arguments as described above. Use a conservative worker count until you observe GPU utilization and server stability.

After generation, inspect `data/sft_pools/generation_report.json`. **Do not train on the pilot unless `target_pool_quotas_met` is true, the pool counts are acceptable, malformed-row warnings are resolved, and a human review of Kannada quality passes.** The report identifies shortages rather than silently transferring a missing pool's quota to another pool.

## 7. Evaluate before scaling

Compare these checkpoints on the same fixed, held-out evaluation prompts:

1. 100M-token CPT checkpoint (baseline).
2. CPT + 3K SFT.
3. CPT + 10K SFT.

Assess instruction following, colloquial naturalness, Kannada fluency, contextual follow-ups, code-switching, factuality, repetition and end-of-turn behavior. The evaluation prompts must not be included in the generated training data. Prefer paired human ratings for naturalness rather than relying solely on a script-based Kannada-character threshold.

## 8. Grow to 10K, then 30K

Before each stage, expand the prompt bank and passage bank as necessary. Then run the cumulative command against the **same** `data/sft_pools` folder:

```bash
# Add more topics/prompts first if generation_report.json showed any shortage.
python scripts/sft/distill_pools.py expand \
  --out-dir data/sft_pools --host localhost --port 8000 \
  --model <EXACT_MODEL_ID> --k 24 --rounds 3 \
  --topics-file configs/sft_topic_expansion.json \
  --eval-file evaluations/sft_eval_v1.json

python scripts/sft/distill_pools.py generate \
  --stage 10k --out-dir data/sft_pools \
  --passages-file data/sft_pools/passages.jsonl \
  --host localhost --port 8000 --model <EXACT_MODEL_ID> \
  --eval-file evaluations/sft_eval_v1.json --workers 4
python scripts/sft/distill_pools.py finalize --out-dir data/sft_pools
```

After evaluation shows that CPT + 10K SFT is better than CPT + 3K SFT with no material regression in repetition, fluency or turn-taking, expand the bank further and run:

```bash
python scripts/sft/distill_pools.py expand \
  --out-dir data/sft_pools --host localhost --port 8000 \
  --model <EXACT_MODEL_ID> --k 24 \
  --topics-file configs/sft_topic_expansion.json

python scripts/sft/distill_pools.py generate \
  --stage 30k --out-dir data/sft_pools \
  --passages-file data/sft_pools/passages.jsonl \
  --host localhost --port 8000 --model <EXACT_MODEL_ID> --workers 4
python scripts/sft/distill_pools.py finalize --out-dir data/sft_pools
```

Replace the endpoint arguments for Ollama if needed. If `generation_report.json` shows pool shortfalls, do not interpret a smaller dataset as a completed 10K/30K run. Add topics or passages, rerun expansion/generation, and check the report again. Use `--rounds` to repeat the topic catalog with a different-generation hint. This improves prompt-bank capacity but does not guarantee novelty; deduplication and the expansion report are authoritative. With `--k 24`, the expansion model may truncate outputs; review accepted-row counts and skipped reasons instead of assuming the requested count was produced. For a 30K run, repeat expansion with additional topic files until the capacity report shows enough prompts for the remaining quotas. Do not expect only three rounds to always be sufficient.

## 9. Outputs

- `raw.jsonl`: resumable teacher-generated message records with pool/task/model metadata.
- `rejected.jsonl`: rejection reasons and a bounded sample of rejected outputs.
- `expanded_prompts.jsonl`: generated one-turn prompts or multi-turn user-turn arrays.
- `generation_report.json`: requested target, pool quotas, accepted totals and pool shortfalls.
- `train_pools.jsonl`, `val_pools.jsonl`: final ChatML-compatible messages used by SFT.
- `dataset_report.json`: final counts by pool/task and dropped-record reasons.
- `evaluations/sft_eval_v1.json`: fixed held-out prompt suite with expected-behavior rubrics.

Finalization groups related variants by `meta.base_id` for the train/validation split. The small `val_pools.jsonl` generated by `finalize` is a training-time validation split; keep a separate fixed, human-reviewed benchmark for model selection.
