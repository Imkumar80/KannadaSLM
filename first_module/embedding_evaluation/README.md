# First Module: SraVaani embedding evaluation

An evaluation-only package, separate from the live pipeline and training run.
It never trains a model, modifies a checkpoint, or falls back to a mock
encoder. Every experiment creates a new run directory and records checkpoint
hashes, dataset-manifest hash, environment, and measured results.

## What is available locally

- Baseline SraVaani-1.0 at `data/model_backups/SraVaani-1.0-baseline-20261111/`.
  TorchScript SHA-256:
  `789A21B6DF8B0BB2EA2CC1C120EDBFD4B898D3A26E6C6673CCA45D14B64A47F2`.
- Fine-tuned SraVaani at
  `data/first_module_embedding/runs/full-multipos-b32-20261111/model/`.
  TorchScript SHA-256:
  `94BC218A251A6F568D0E8FE0212F247F8EE1EE3857ED00D488E8D9E63A7D8E96`.
- The baseline config declares `enc_d_model=1024`. A direct runtime probe
  returned `[1, 1024, 7]` and `encoder_lengths=[6]` for a 480 ms input, which
  confirms the true channel dimension is 1,024 and only six time frames are
  valid.
- The legacy `SraVaani1Encoder.encode_window` currently averages dimension 1
  on this `[batch, channels, time]` output, returning 7 values, not the
  configured 1,024. This discrepancy was measured but is intentionally not
  changed in this isolated evaluation task. This package pools the time axis
  using encoder lengths and verifies a 1,024-dimensional output. Do not treat
  the legacy wrapper's vectors as valid evaluation embeddings until separately
  corrected and tested.
- `first_module/attachments/` contains 30 candidate emotion clips named for
  two speakers (`rahul`, `siddu`), a single Gulbarga dialect, and five
  filename-derived emotion tags. The local pilot-manifest audit decoded 27;
  three files failed decoding and are listed in the builder output. The 27
  decoded files are 48 kHz stereo, total about 0.0323 hours, with durations
  from 1.056 to 6.744 seconds. None has a transcript, semantic annotation,
  recording-condition label, consent record, or verified redistribution
  license. This is an exploratory local pilot, not a publication dataset.
- Existing IndicVoices preparation has 313,221 train and 4,126 validation
  rows, but those splits share 218 speakers and 205 validation transcripts
  also appear in train. The fine-tuned model was trained on the full training
  set, so that validation set is not a held-out speaker test. Do not describe
  it as such or as human-labeled semantic ground truth.

## Install and run

Use the project's Python environment with the evaluation dependencies
available. From the repository root:

```powershell
python -m pip install -r first_module\embedding_evaluation\requirements.txt

# Make a local, explicitly unreviewed manifest for the current 30 prosody clips.
# This writes only metadata; it does not copy or alter source recordings.
python -m first_module.embedding_evaluation.dataset_builder `
  --audio-root first_module\attachments `
  --data-root . `
  --output data\first_module_embedding_evaluation\manual_pilot.jsonl

# The pilot is useful only for integrity and exploratory robustness; semantic
# retrieval is skipped because transcripts and reviewed semantic pairs are absent.
python -m first_module.embedding_evaluation.evaluate `
  --manifest data\first_module_embedding_evaluation\manual_pilot.jsonl `
  --data-root . `
  --baseline-dir data\model_backups\SraVaani-1.0-baseline-20261111 `
  --fine-tuned-dir data\first_module_embedding\runs\full-multipos-b32-20261111\model
```

The evaluation pipeline was also run locally on the 27 decodable pilot clips
(batch size 4). Both checkpoints produced finite, non-zero 1,024-D
embeddings. Measured mean/p95 encoder latency was 313.97/544.55 ms for the
baseline and 275.86/463.18 ms for the fine-tuned model on the available CUDA
device. This tiny two-speaker pilot has no transcript or reviewed semantic
labels, so these integrity and latency measurements do **not** show semantic
quality or downstream benefit. The local run output is
`data/first_module_embedding_evaluation/runs/pilot-baseline-vs-finetuned-smoke/`.

An optional local text model can be passed via `--text-model-dir`; the loader
uses `local_files_only=True` and does not download one. An optional JSONL
semantic-pair file may be passed with `--semantic-pairs`; only human-reviewed
pairs should be interpreted as semantic evidence. Each run uses a unique
`--run-id` under `data/first_module_embedding_evaluation/runs/`; reusing a run
ID fails instead of overwriting.

The evaluator saves per-model 1,024-dimensional vectors, per-utterance
integrity/latency CSVs, `config.json`, `report.json`, and `report.md`.
Retrieval treats duplicate normalized transcripts/audio hashes as multiple
positives, evaluates Recall@1/5/10 in both directions, and limits similarity
claims to measured vector relations. A local text model is required for the
retrieval experiment. Semantic-pair results require a reviewed pair manifest.

## Research dataset policy

The annotation schema is in `annotation_schema.json`. Required provenance,
rights, consent and review fields are checked by `audit_manifest`. Dataset
release is blocked unless every example has verified redistribution rights,
documented consent (or a validated public-source basis), and no withdrawn
permission. `create_grouped_splits` keeps each speaker and each semantic group
in a single split and refuses to create three splits from fewer than three
independent components. `write_grouped_splits` emits split JSONL manifests and
speaker, utterance, semantic-group, and split-report JSON files in a new
directory, and refuses to overwrite an existing one. Pair labels follow
`semantic_pair_schema.json` and require human review by at least two annotators
with confidence >= 0.8.

Do not manufacture transcripts, speaker identities, meanings, licenses or
consent. A publication-scale dataset is not present. Collection must first
secure consent and licenses, then human-review transcripts and semantic pairs,
and must validate sample-level audio quality and leakage before a release.
See `DATASET_CARD.md` for current readiness and collection requirements.

## Independent-consumer audio buffer

`IndependentAudioBuffer` is an evaluation-side fan-out timeline. Each consumer
has its own bounded queue and cursor, with sequence/timestamp/sample-rate
metadata. The default live-friendly overflow policy drops the oldest chunk per
slow consumer and records exact gap ranges; `drop_newest` and producer-visible
`raise` policies are also available. Consumers can inspect queue depth, lag,
coverage, queued duration and sequence gaps. The buffer shares immutable
sample arrays between queues and does not call encoder, VAD or prosody
inference from the producer. `RecordedAudioReplay` feeds a WAV through
independent consumer callbacks and reports producer publish latency, consumer
lag/coverage, overflow gaps, and timestamp alignment.

The buffer is an instrumentable component, not yet a replacement for the
production audio path. The current legacy ring buffer does overwrite data and
the current encoder worker explicitly counts both proactive skips and hard
drops. The generic replay runner measures the fan-out layer but does not itself
instantiate TEN-VAD, the SraVaani worker, or the prosody worker; their
component-level timing results remain **not tested** by this package. A full
live capture/VAD/prosody timing comparison requires a live microphone run on
the target machine.

## Results status

Run the evaluation CLI to create a fresh evidence directory. Existing
`embedding_training` benchmark results remain the only measured audio-text
retrieval result; they use 4,126 validation utterances with speaker overlap
and are not a clean generalization test. No new semantic-similarity or
speaker-disjoint retrieval claim is made by this package until appropriate
annotations and held-out speakers are available.
