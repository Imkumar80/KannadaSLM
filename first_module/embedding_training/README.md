# SraVaani embedding fine-tuning

This package fine-tunes the SraVaani-1.0 acoustic encoder to align speech
embeddings with frozen multilingual text embeddings. It is not a transcription
system: it does not train an RNNT/CTC decoder or optimize WER.

## Verified inputs and outputs

- Dataset: `ai4bharat/IndicVoices`, Kannada subset, pinned to Hub commit
  `c96f9088f138cf89d419da7e8e643e1f05c00a87`.
- Raw shards: `data/indicvoices/kannada/kannada/` (90 Parquet files: 88 train,
  2 validation; approximately 36.36 GB). The dataset is already present and
  verified. The downloader checks each local file against its Hub size and
  SHA-256, skips verified files, and uses the Hugging Face cache's resumable
  partial downloads for missing or damaged shards.
- Prepared data: `data/first_module_embedding/`. `train.jsonl` has 313,221
  entries and `validation.jsonl` has 4,126. Each entry points to one FLAC file
  under `audio/train/` or `audio/valid/` and carries its transcript, speaker
  and source-audio hash metadata. All 317,347 examples decoded successfully
  and were written as mono, 16 kHz, PCM-16 FLAC.
- Statistics: 616.18 train hours and 7.03 validation hours; 2,131 train and
  220 validation speakers, with 218 speakers shared across splits. There are
  41,591 repeated train transcripts, 485 repeated validation transcripts, and
  205 validation transcripts also present in train. Source-audio hashes are
  unique within each split. See `data/first_module_embedding/dataset_stats.json`
  for per-split counts, duration ranges, manifest hashes and separation
  details. The speaker and transcript overlap limits claims of independent
  generalization.

The prepared manifests and audio, Hugging Face cache, logs, run directories,
metrics, and checkpoints are generated data under `data/` and are excluded
from Git. Do not copy model or dataset artifacts into source directories.

## Baseline and model compatibility

The original checkpoint at `first_module/models/SraVaani-1.0/` is not changed.
Training reads a separate, verified backup at
`data/model_backups/SraVaani-1.0-baseline-20261111/`; the TorchScript encoder
hash is
`789A21B6DF8B0BB2EA2CC1C120EDBFD4B898D3A26E6C6673CCA45D14B64A47F2`.
The backup's checkpoint hash is verified before training and benchmarking.
The saved fine-tuned model is separate and retains the 1,024-dimensional
encoder output. The original and backup hashes were rechecked during this
documentation update and match exactly. The baseline checkpoint is also
already tracked by earlier Git history; ignore rules cannot untrack it, and
this task does not stage or modify it.

## Reproducible workflow

Run from the repository root with `.venv` active. Install dependencies from
`first_module/embedding_training/requirements.txt` if needed. The preparation
command downloads only absent or hash-mismatched shards at the pinned revision;
it reuses all 90 verified shards already on disk.

```powershell
python -m first_module.embedding_training.prepare_dataset

# Required smoke gate on a small subset before a full run.
python -m first_module.embedding_training.train --run-id smoke-$(Get-Date -Format yyyyMMdd-HHmmss) --max-train-samples 16 --max-validation-samples 16 --epochs 1 --batch-size 32

# Full corpus: the recorded run used batch size 32, one epoch, BF16 and the
# config's AdamW learning rate (1e-5), weight decay (0.01) and seed.
$runId = "full-b32-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m first_module.embedding_training.train --run-id $runId --epochs 1 --batch-size 32

# Compare the immutable baseline and this run on every validation example.
python -m first_module.embedding_training.benchmark --fine-tuned-dir "data/first_module_embedding/runs/$runId/model" --output "data/first_module_embedding/runs/$runId/benchmark.json" --batch-size 4
```

Training refuses to start the full-corpus run unless prepared counts are
exactly 313,221 / 4,126 and CUDA/BF16 are available. The smoke run should
complete with finite loss, gradients, validation metrics and a loadable model
before proceeding. Each `--run-id` must be new; completed or existing runs are
not overwritten. Training logs, metrics and periodic checkpoints are saved
inside that run directory. To resume an interrupted run, pass a checkpoint
from that run (for example
`--resume-checkpoint data/first_module_embedding/runs/<run-id>/checkpoints/step-00005000.pt`)
and the same `--run-id` and training settings. The trainer validates the
checkpoint's run directory and critical configuration before appending logs
or saving additional checkpoints. Step checkpoints are written every 5,000
steps by default.

Use `--skip-download` only when intentionally preparing from local Parquet
files without Hub verification; the resulting stats mark that source as
`local-unverified`. To use another Hub revision, pass `--revision <commit>` to
the preparation command and record that revision with the resulting
`dataset_stats.json`.

## Objective and training design

The frozen `intfloat/multilingual-e5-large` teacher maps each normalized
Kannada transcript to a 1,024-dimensional semantic vector. The SraVaani
encoder produces a masked mean-pooled 1,024-dimensional audio vector. A
duplicate-aware symmetric in-batch InfoNCE objective treats matching
transcripts and source-audio hashes as multiple positives. It adds no
projection head and preserves the embedding dimension. It is a paired
audio/text alignment objective, not evidence that the dataset supplies human
semantic judgments.

The shipped TorchScript forward is inference-oriented. The training wrapper
loads its exported encoder submodule and enables gradients for its parameters;
the smoke test exercises the actual optimizer path. The decoder, tokenizer,
and preprocessing artifacts are carried forward unchanged. Do not substitute
an English Conformer or overwrite the baseline.

## Recorded full-run results and limitations

The completed run is
`data/first_module_embedding/runs/full-multipos-b32-20261111/`: one epoch,
9,789 steps, batch size 32. The fine-tuned TorchScript file is
`model/model-asr.fp16.ts` (SHA-256
`94BC218A251A6F568D0E8FE0212F247F8EE1EE3857ED00D488E8D9E63A7D8E96`);
the step and final checkpoints are
`checkpoints/step-00005000.pt` and
`checkpoints/final-step-00009789.pt`. Its training log, metrics, and model
metadata are alongside those artifacts. The run's `config.json` predates the
dataset-revision pin; `dataset_stats.json` records the actual verified Hub
revision used. New preparations read the pinned revision from the package
config. The
baseline-versus-fine-tuned comparison is in its `benchmark.json`:

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Embedding dimension | 1,024 | 1,024 |
| Audio→text Recall@1 | 0.073% | 78.60% |
| Text→audio Recall@1 | 0.024% | 76.66% |
| Audio→text Recall@5 | 0.242% | 86.19% |
| Text→audio Recall@5 | 0.727% | 86.33% |

These are paired-retrieval results against the frozen E5 teacher on the
overlapping-speaker validation split, not ASR/WER or downstream LLM scores.
The recorded batch-timed encoder latency is hardware- and load-dependent;
benchmark it again on the target deployment GPU before making latency claims.
The mean cosine to baseline is 0.0036, so representation drift is substantial
despite the unchanged output dimension. No audio-to-LLM adapter or
task-labeled downstream evaluation has been implemented, so impact on actual
LLM tasks is unmeasured. The fine-tuned encoder is not yet wired into the
legacy live microphone pipeline.
