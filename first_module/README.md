# First Module: Kannada Voice Input and Speech Representations

**Status:** research prototype, not a complete voice-first assistant

**Evidence snapshot:** 12 November 2026

This guide describes what is implemented and measured in First Module, what
remains an experiment, and what is only proposed. The intended research
direction is to use speech representations in conversational reasoning rather
than making transcription the only input. The current pipeline extracts
embeddings and turn/prosody signals; it has no connected LLM/reasoner that
consumes those signals.

## Contents

- [Motivation and scope](#motivation-and-scope)
- [Architecture](#architecture)
- [SraVaani encoder and embeddings](#sravaani-encoder-and-embeddings)
- [Embedding fine-tuning](#embedding-fine-tuning)
- [Embedding evaluation package](#embedding-evaluation-package)
- [Audio buffers and real-time evidence](#audio-buffers-and-real-time-evidence)
- [Native SraVaani decoder investigation](#native-sravaani-decoder-investigation)
- [Kannada ASR baseline candidate](#kannada-asr-baseline-candidate)
- [Backchannel subsystem](#backchannel-subsystem)
- [Prosody research](#prosody-research)
- [Datasets, ethics, and evaluation splits](#datasets-ethics-and-evaluation-splits)
- [Developer setup and commands](#developer-setup-and-commands)
- [Tests and reproducibility](#tests-and-reproducibility)
- [Implementation status](#implementation-status)
- [Research paper preparation](#research-paper-preparation)
- [Roadmap](#roadmap)
- [References](#references)

## Motivation and scope

First Module investigates a voice-first Kannada conversation path:

> Audio → speech representations → conversational reasoning → response
> generation → speech output

The research motivation is to explore whether multilingual speech
representations can carry useful information into downstream reasoning without
requiring a transcript to be the primary representation. A practical
conversational system also needs turn-taking, interruption handling,
backchannels, and prosodic signals.

These are **research goals**, not claims that a speech-to-LLM system is
complete. The current First Module supplies audio capture/demo code, TEN-VAD
events, SraVaani encoder windows, and a prosody worker. It does not contain a
connected LLM reasoning service or an evaluated speech-embedding-to-LLM
adapter. Backchannel code exposes a reasoning callback but does not implement
the reasoner.

## Architecture

### Current audio input path

The live/demo pipeline writes mono PCM16 audio at 16 kHz to one bounded
two-second ring buffer. TEN-VAD, the SraVaani encoder worker, and the prosody
worker each maintain their own cursor. The VAD worker uses 256-sample (16 ms)
hops, confirms onset after two speech hops, and confirms offset after twelve
silence hops. It signals gates to the other workers; they do not consume audio
from one another.

```mermaid
flowchart LR
    A[Microphone or WAV source] --> B[AudioRingBuffer<br/>16 kHz PCM16, 2 s]
    B -->|independent cursor| V[TEN-VAD<br/>16 ms hops]
    B -->|independent cursor + VAD gate| E[SraVaani encoder<br/>480 ms windows]
    B -->|independent cursor + VAD gate| P[Prosody worker<br/>whole utterance]
    V -->|speech start/end| C[Backchannel policy]
    E --> O[Embedding callback / turn snapshot]
    P --> O2[Prosody callback]
    C --> S[Existing TTS scheduler adapter]
```

The ring buffer has a monotonic absolute sample position and independent reader
cursors. When a reader falls behind its capacity, it advances to the oldest
available samples and reports the dropped count. It does **not** attach a
per-chunk sequence number or timestamp. The separate evaluation-side
`IndependentAudioBuffer` does: it fans out immutable chunks, each with a
sequence number and sample-time timestamps, to bounded consumer queues.
Consequently, do not conflate evaluation replay instrumentation with the
production ring buffer.

The slow encoder is allowed to lag or skip stale windows; it must not block
VAD. Prosody accumulates the utterance and runs on its completion path.
`VoiceInputPipeline` defaults to `MockSraVaaniEncoder` and
`MockProsodyDetector` when callers do not inject implementations. The
microphone demo explicitly constructs the real local SraVaani encoder; its
WAV fallback explicitly uses the mock encoder. The live pipeline currently
defaults to mock prosody because trained real-audio SVM artifacts are not
present in the prosody directory.

### Intended reasoning and response path

The following is a target, not a fully connected runtime:

```mermaid
flowchart LR
    A[Audio capture] --> B[Shared audio buffer]
    B --> V[TEN-VAD and turn events]
    B --> E[Temporal speech representations]
    B --> P[Prosodic features]
    E --> R[Conversational reasoner]
    P --> R
    V --> R
    R --> T[Response generation]
    T --> Y[TTS]
```

The evaluation buffer and replay utility are isolated under
[`embedding_evaluation/`](./embedding_evaluation/). They do not automatically
replace the live ring buffer or instantiate the live VAD, encoder, or prosody
workers.

## SraVaani encoder and embeddings

### Model and input contract

The local model wrapper and artifacts are in
[`models/SraVaani-1.0/`](./models/SraVaani-1.0/). The microphone encoder loads
this local package; it does not select NVIDIA's English Conformer.
SraVaani's configured sample rate is 16 kHz. First Module's working encoder
window is 480 ms, or 7,680 mono samples.

The native encoder returns temporal features in `[B, 1024, T]` layout. A
measured 480 ms input produced `[1, 1024, 7]`, with valid encoder length 6.
Those are not pooled embeddings: the time dimension retains a sequence of
representations. `embedding_evaluation.model.masked_mean_pool` averages only
the valid time frames and returns a `[B, 1024]` vector. The length mask is
essential because padded frames must not contribute.

The temporal sequence and the pooled vector serve different interfaces.
SraVaani's RNNT/TDT decoder consumes temporal encoder frames plus recurrent
decoder state; it cannot consume a pooled `[1, 1024]` utterance vector in place
of the sequence.

### Known legacy pooling issue

The production `SraVaani1Encoder.encode_window` in
[`encoder_worker.py`](./encoder_worker.py) calls `mean(dim=1)` on a
`[B, channels, time]` tensor. That averages channels rather than valid time
frames and can return a vector sized by the number of encoder frames, not the
configured 1,024 channels. The evaluation package implements correct
length-masked time pooling; the production wrapper was not changed during that
evaluation work. Treat vectors from the legacy pooling path as invalid for
1,024-dimensional embedding evaluation until the production behavior is
separately corrected and tested.

### Checkpoint identities

Both hashes were checked against the local TorchScript files and repository
metadata:

| Model | Local path | `model-asr.fp16.ts` SHA-256 |
|---|---|---|
| Immutable baseline | `data/model_backups/SraVaani-1.0-baseline-20261111/` | `789A21B6DF8B0BB2EA2CC1C120EDBFD4B898D3A26E6C6673CCA45D14B64A47F2` |
| Fine-tuned encoder + unchanged decoder | `data/first_module_embedding/runs/full-multipos-b32-20261111/model/` | `94BC218A251A6F568D0E8FE0212F247F8EE1EE3857ED00D488E8D9E63A7D8E96` |

The original model is also in `first_module/models/SraVaani-1.0/`. Training
used a separate baseline backup; neither checkpoint should be overwritten.
Weights and generated data under `data/` are local artifacts, not source files
to commit.

## Embedding fine-tuning

The implemented training workflow is documented in
[`embedding_training/README.md`](./embedding_training/README.md). It adapts the
SraVaani encoder using a frozen multilingual E5 text teacher and a
duplicate-aware symmetric audio/text InfoNCE objective. It adds no projection
head and preserves the 1,024-dimensional output. This is a paired audio/text
alignment experiment, not RNNT/CTC training, ASR training, or a WER objective.

The recorded full run in
`data/first_module_embedding/runs/full-multipos-b32-20261111/` used the
IndicVoices Kannada prepared split: 313,221 train and 4,126 validation
examples. Its run config records batch size 32, BF16, one epoch, learning rate
`1e-5`, and the duplicate-aware symmetric InfoNCE objective. The stored run
contains 9,789 optimizer steps and preserves the decoder, preprocessor,
processor, and tokenizer. The run output and checkpoint identities are
documented in the linked training README.

### Stored paired-retrieval results

The values below are read from the run's stored `benchmark.json`; they are
previously reported experiment results, not independently reproduced by this
README update:

| Direction, Recall@1 | Baseline | Fine-tuned |
|---|---:|---:|
| Audio → text | 0.073% | 78.60% |
| Text → audio | 0.024% | 76.66% |

The task notes also cite 78.48% and 76.76% as fine-tuned Recall@1 values.
Those do **not** match the stored benchmark and their source was not verified;
they are not reported here as confirmed results.

Interpretation is limited:

- The 218-speaker overlap and 205 validation transcripts also found in
  training mean this is not a speaker-disjoint generalization result.
- Retrieval against frozen text embeddings is not downstream LLM reasoning
  evaluation and does not prove that all conversational semantic distinctions
  survive the contrastive objective.
- No production readiness or real-world conversation quality follows from
  these retrieval scores.

## Embedding evaluation package

[`embedding_evaluation/`](./embedding_evaluation/) is an evaluation-only
package. It has strict local SraVaani loading, checkpoint and manifest
hashing, 16 kHz audio reading/resampling, masked time pooling, manifest
integrity/clearance checks, speaker/semantic-group split generation, embedding
integrity metrics, reviewed-pair similarity and audio/text retrieval metrics.
It writes a unique non-overwriting run directory with environment metadata,
per-utterance latencies, vectors, and JSON/Markdown reports. It does not train
or modify model weights.

The recorded 27-clip exploratory pilot comparison produced finite, non-zero
1,024-dimensional embeddings from both checkpoints. Its reported encoder
latencies were:

| Measurement | Baseline | Fine-tuned |
|---|---:|---:|
| Mean | 313.97 ms | 275.86 ms |
| P95 | 544.55 ms | 463.18 ms |

This run did not measure semantic similarity or audio/text retrieval. Its
small two-speaker pilot cannot establish semantic improvement or deployment
latency. The run report is under
`data/first_module_embedding_evaluation/runs/pilot-baseline-vs-finetuned-smoke/`.
The evaluation suite had 18 passing unit tests in the reported audit.

See the evaluation README for schemas, output files, and publication gates.
Human-reviewed semantic pairs and a rights-cleared, speaker-disjoint test set
are required before making semantic-quality claims.

## Audio buffers and real-time evidence

### Production buffer versus evaluation fan-out

The production [`AudioRingBuffer`](./ring_buffer.py) is a single-writer,
multiple-cursor circular PCM buffer. A slow reader can lose old samples;
the reader receives a drop count and the encoder worker separately tracks
proactive skips. The policy favors VAD responsiveness rather than blocking
audio capture on the encoder.

The evaluation-side `IndependentAudioBuffer` has separate bounded queues per
consumer; immutable copied arrays; sequence, sample-rate, and start/end-time
metadata; and queue depth, lag, coverage, and gap reporting. Its policies are
`drop_oldest` (default), `drop_newest`, and producer-visible `raise`.
`RecordedAudioReplay` replays WAV chunks through consumer callbacks and
reports publish/callback latency and alignment. This tests the fan-out
component, not the deployed live workers.

### Live measurements and limits

A prior live microphone run was reported with 704 VAD hops, maximum VAD hop
latency 0.671 ms, two speech starts/ends, four encoder windows, mean/median/
P95/max encoder latency of 308.0/29.7/984.7/1,153.2 ms, two proactive skips,
and 105,472 dropped samples (about 6.59 seconds at 16 kHz). The raw run log
and exact environment are not stored with the repository; these figures are
historical observations, not reproducible benchmark evidence.

The older checked-in [`PIPELINE_ANALYSIS.md`](./PIPELINE_ANALYSIS.md) describes
a different WAV/mock run (476 VAD hops and 15 mock encoder windows) and an
earlier CPU run. Do not combine those numbers with the 704-hop run. Taken
together, the live observations show that fast VAD does not guarantee timely
encoder coverage: backlog and dropped audio can be substantial. A successful
VAD health check is not evidence of semantic quality or real-time readiness.
Repeat measurements with a recorded run manifest, target hardware, real
encoder, and explicit drop/coverage accounting before making a latency claim.

## Native SraVaani decoder investigation

### Local assets and interface

The baseline and fine-tuned TorchScript files are combined graphs exposing
`encoder` and `decoder_joint`; the native custom wrapper implements greedy
RNNT/TDT decoding and SentencePiece decoding in
[`modeling_sravaani.py`](./models/SraVaani-1.0/modeling_sravaani.py) and
[`processing_sravaani.py`](./models/SraVaani-1.0/processing_sravaani.py).
The local config declares a shared 5,000-piece vocabulary and blank ID 5,000.
The shared tokenizer has 424 pieces containing Kannada-script characters.
The config contains no per-language decoder selector or language-ID field.
No separate Kannada-only decoder checkpoint was found in the inspected local
model and checkpoint directories.

The SraVaani README lists Kannada as a supported language. This means Kannada
is part of the advertised multilingual model support; it does not imply a
separately loadable Kannada decoder.

### Same-audio decoder experiment

The local `first_module/sample_audio/s0724-s0730.wav` (16 kHz mono, 7.631 s)
was passed through both encoders and the original local decoder. Both returned
`[1, 1024, 96]` temporal features and valid length 96. The decoder's
frame-level interface accepted `[1, 1024, 1]` encoder frames plus token ID and
recurrent state tensors.

| Combination | Native decode result | Conclusion |
|---|---|---|
| Baseline encoder + baseline decoder | `ꯃꯦꯔꯦꯠ ꯇ꯭ꯌꯨꯇ꯭ꯔ ꯌꯨꯝꯗꯤ ꯍꯣꯐꯋꯨ ꯁꯔꯁ꯭ꯌꯨꯝꯗꯤ ꯀꯤꯇꯤ ꯐꯥꯏꯌꯦ ꯍꯥꯡꯇ꯭ꯔꯤꯌꯥ ꯁꯨꯊꯥ ꯐꯨꯗ꯭ꯔꯅ ꯌꯥꯎꯋꯦ` | Decoded text, but not Kannada script for this fixture |
| Fine-tuned encoder + original decoder | `नमस्ते` | Interface compatible; output is not Kannada script for this fixture |

No human-verified reference transcript was found for this WAV. CER, WER, and
Kannada recognition accuracy therefore remain unmeasured. Successful tensor
execution or text decoding is not proof of correct Kannada transcription.
The embedding objective optimized audio/text alignment, not decoder-aware
recognition loss; native decoder output should be treated as experimental and
inconclusive.

The separate `data/combined_dataset/sravaani_finetuned.nemo` archive contains
an RNNT decoder/joint configuration and 1,024-token vocabulary, but its config
references an English tokenizer and the inspected vocabulary has no Kannada
script entries. Its runtime loadability was not tested. It is not evidence of
a Kannada decoder.

## Kannada ASR baseline candidate

The official
[ARTPARK-IISc/Vaani-FastConformer-Kannada model page](https://huggingface.co/ARTPARK-IISc/Vaani-FastConformer-Kannada)
identifies an ASR model with Kannada (`kn`) language metadata, NeMo library
metadata, and MIT license metadata; the model ID identifies it as a
FastConformer Kannada variant. Its model card's example loads the RNNT BPE
model with NeMo's `EncDecRNNTBPEModel.from_pretrained`. The official
[Project Vaani models catalogue](https://vaani.iisc.ac.in/models) is the
project catalogue.

This is a **complete Kannada ASR model**, not an isolated decoder. It is a
candidate independent transcription baseline or temporary text source for
manual experiments. It is not compatible with SraVaani's encoder based on any
evidence collected here; do not attach its decoder to SraVaani. The Hub API
marks the repository as automatically gated, so access conditions must be
accepted. The model was not downloaded, loaded, or run for this documentation
work. No Vaani transcription result is claimed.

Recommended sequence: obtain authorized access, then evaluate the model
independently on a consented, human-verified Kannada test set. Only consider
cross-model encoder/decoder experiments as a separate architecture study with
explicit interface and training evidence.

## Backchannel subsystem

[`backchannel/`](./backchannel/) contains a metadata-driven clip catalogue,
policy controller, contextual holding-response builder, playback adapters,
duplex audio runtime, configuration, and tests.

- The controller listens to confirmed VAD start/end events on its own policy
  thread. It limits acknowledgements by pause timing, cooldown, duration,
  per-turn count, and recent clip IDs.
- Concurrent acknowledgement clips are neutral-only unless trusted context
  supports a more specific category. Audio gains are configurable (defaults:
  acknowledgement 0.12, holding 0.28, final response 0.9).
- A short holding phrase is eligible after turn completion while reasoning is
  pending. The builder uses a trusted topic/entity cue supplied by an upstream
  caller, with a confidence threshold; absent/unsafe cues use a neutral
  Kannada phrase. It does not infer words from speech embeddings or prosody.
- New speech cancels assistant output through scheduler barge-in. The duplex
  runtime keeps microphone capture active and uses played-audio reference
  suppression; this is lightweight correlation suppression, not calibrated
  acoustic echo cancellation.

The asset audit found 30 metadata entries and 30 ID-matched files; 25 clips
decoded, while IDs 008, 014, 022, 023, and 029 were invalid. Twenty-nine CSV
paths did not resolve to their local clip. The loader reconciles by numeric ID
and does not rewrite the originals. The repository has no wired First Module
LLM/reasoning caller. Its callback is an integration point, not a completed
reasoning path. Physical microphone/speaker testing is still required.

The backchannel suite had 17 passing tests in the reported audit, including
policy timing, cancellation, synthetic playback-reference suppression, data
catalog validation, scheduler interaction, and a threaded lifecycle test.
This does not establish open-speaker acoustic echo performance.

## Prosody research

The prosody code extracts global pitch/F0, voiced ratio, RMS energy,
zero-crossing rate, spectral centroid/rolloff/bandwidth, MFCC statistics, and
duration. It defines separate SVM classifiers for emotion and dialect with
speaker-grouped `GroupKFold` evaluation. Prosody recognition (classifying
observed speech) is distinct from prosody generation (controlling TTS style);
neither is semantic understanding.

There are 165 files in `prosody/manual_dataset/`. This count is a directory
inventory, not an integrity, annotation, rights, or evaluation result. No
trained real-audio SVM artifacts or real-audio CV metrics are present. The live
pipeline defaults to a mock detector unless a detector is supplied. Synthetic
plumbing metrics are code-path checks, not real-speech accuracy.

Future comparisons may include the current global-feature SVM, a causal TCN
for streaming, and a BiLSTM for full-utterance analysis. These sequence models
are proposals, not implemented First Module results. Require speaker-
independent evaluation before comparing dialect or emotion generalization.
Keep the manually collected prosody recordings separate from TTS training
data unless their permissions and intended use are independently established.

## Datasets, ethics, and evaluation splits

### IndicVoices alignment data

The prepared IndicVoices Kannada data is locally recorded under
`data/indicvoices/kannada/` and `data/first_module_embedding/`. The verified
manifest counts are 313,221 training and 4,126 validation examples. The
prepared audio is mono, 16 kHz FLAC. The existing split shares 218 speakers;
205 validation transcripts also occur in training. Source-audio hashes were
unique within each split, but transcript and speaker overlap prevent treating
this split as speaker-independent generalization.

### Exploratory clip collections

The 30 candidate emotion clips under `first_module/attachments/` were audited
separately from the 165 prosody-manual files. The earlier decoder audit
accepted 27 and rejected three. Filename-derived speaker/dialect/emotion
labels are not independently verified. These clips have no verified
transcripts, semantic labels, recording-condition metadata, consent records,
or redistribution rights. They are exploratory local material, not a
publishable benchmark.

The backchannel clips are a separate conversational audio-asset collection;
their metadata and validity are described in the
[backchannel README](./backchannel/README.md). They are not labeled semantic
speech data.

### Research dataset target (not achieved)

A future research corpus proposal targets 10,000–15,000 utterances, 100+
speakers, 30–50 hours, 30–50 semantic categories, and multiple documented
Kannada dialect varieties. These are goals, not current dataset statistics.
Required annotations include verified transcripts, semantic descriptions,
intent/function, category, speaker/dialect, recording condition, duration,
sample rate, confidence, independent annotator agreement, and provenance.

Before release, establish consent, permitted uses, redistribution license,
retention, privacy, and withdrawal procedures. Create reproducible
speaker-disjoint and semantic-group-disjoint splits; check audio and transcript
duplicates across splits; preserve a protected test set. Unknown rights or
consent must block release. Do not infer identity or demographics from a
voice, and do not manufacture missing transcripts or labels.

## Developer setup and commands

Run commands from the repository root unless a command explicitly changes to
`first_module`. Dependencies are separated by purpose:

- [`requirements.txt`](./requirements.txt): live input pipeline.
- [`embedding_training/requirements.txt`](./embedding_training/requirements.txt):
  training and data preparation.
- [`embedding_evaluation/requirements.txt`](./embedding_evaluation/requirements.txt):
  evaluation.
- [`prosody/requirements.txt`](./prosody/requirements.txt): prosody utilities.

No dependencies or models were installed as part of this documentation task.
Model/data directories under `data/` are expected to be present for the
corresponding local workflow.

### Microphone/WAV demo

The script runs the real local SraVaani microphone path first. If setup,
checkpoint, or microphone initialization fails, it reports the error and uses
the WAV demo with a mock encoder. Run from `first_module` because the WAV path
is relative to that directory:

```powershell
cd first_module
python .\test_with_mic_or_demo.py
```

This is a diagnostic demo, not a production conversation entry point. The WAV
fallback does not produce real SraVaani embeddings.

### Evaluation-only pilot

From the repository root, create a local-only, explicitly unreviewed manifest
and run evaluation with both local checkpoints:

```powershell
python -m first_module.embedding_evaluation.dataset_builder `
  --audio-root first_module\attachments `
  --data-root . `
  --output data\first_module_embedding_evaluation\manual_pilot.jsonl

python -m first_module.embedding_evaluation.evaluate `
  --manifest data\first_module_embedding_evaluation\manual_pilot.jsonl `
  --data-root . `
  --baseline-dir data\model_backups\SraVaani-1.0-baseline-20261111 `
  --fine-tuned-dir data\first_module_embedding\runs\full-multipos-b32-20261111\model
```

Each evaluation run uses a unique output directory; do not reuse a run ID.
This pilot measures integrity/latency only, not semantic understanding.

### Tests

From the repository root:

```powershell
python -m unittest discover -s first_module\embedding_evaluation -p "test_*.py" -v
python -m unittest discover -s first_module\backchannel -p "test_*.py" -v
```

Training commands, the run configuration, checkpoint policy, and benchmark
command are maintained in
[`embedding_training/README.md`](./embedding_training/README.md). Use a new
run ID and preserve the baseline. Do not run full training just to reproduce
the stored results; first verify data, hardware, dependencies, and the
checkpoint hashes.

## Tests and reproducibility

### Recorded checks

- Embedding evaluation: **18 unit tests passed** in the reported audit,
  including pooling, manifests/splits, metrics, and buffer/replay behavior.
- Backchannels: **17 unit tests passed** in the reported audit, including a
  mocked threaded lifecycle and TTS-scheduler adapter interactions.
- TTS scheduler: a separate **six-test regression run** was reported earlier;
  it was not rerun for this README.
- Evaluation Python source compilation and whitespace checks passed in the
  reported evaluation work.

These are prior results, not a complete rerun of every First Module test
during this documentation update. The training package contains its own
tests; no pass result is claimed here for that suite. Physical device tests,
the complete microphone → reasoner → TTS lifecycle, calibrated echo
cancellation, and speaker-device latency benchmarking remain pending.

For reproducibility, preserve run IDs and record the Python/Torch/CUDA
environment, hardware, dataset revision and manifest hashes, checkpoint
hashes, exact command/configuration, and run directory. Keep generated
manifests, vectors, logs, checkpoints, and datasets under ignored `data/`
locations. A new measurement should not overwrite an existing run.

## Implementation status

| Component | Status | Evidence-based summary |
|---|---|---|
| Local SraVaani-1.0 loading | **Implemented** | `SraVaani1Encoder` loads the local model package; no alternate English Conformer is used on that path. |
| Temporal encoder extraction | **Implemented, output adapter defective** | Native temporal output is available; legacy `encode_window` pools the wrong axis. |
| Embedding fine-tuning | **Completed experiment** | One recorded contrastive encoder run; decoder/tokenizer/preprocessor unchanged. |
| Embedding evaluation | **Implemented and exercised** | Separate evaluation package; 27-clip integrity/latency comparison, not semantic evaluation. |
| Independent audio buffer | **Implemented for evaluation** | Queue-based fan-out and replay; not wired as the production ring buffer. |
| TEN-VAD | **Implemented in input pipeline** | Start/end events, independent reader, gating, and historical latency checks. |
| Prosody SVM | **Partially implemented** | Feature/training/inference code exists; no real-audio trained artifacts or verified CV result; mock is the pipeline default. |
| Backchannels | **Partially integrated** | Controller/catalog/playback hooks and tests exist; upstream reasoner is absent and physical duplex testing is pending. |
| Native SraVaani text decoder | **Investigated; inconclusive for Kannada** | Both encoders ran with the shared decoder, but fixture outputs were not Kannada script and no reference was available. |
| Kannada ASR baseline | **Candidate selected; pending access/evaluation** | Vaani Kannada model metadata is Kannada-specific; it was not downloaded or run. |
| Conversational reasoning | **Not implemented in First Module** | No LLM/reasoner caller or audio-to-LLM adapter is wired. |
| TTS | **Available elsewhere in repository; not end-to-end here** | Third Module has Svara TTS and a scheduler; First Module has adapter hooks, not a complete application flow. |
| Full live voice integration | **Pending** | Microphone diagnostics exist; full speech-to-reasoning-to-TTS behavior and physical echo performance are not established. |

## Research paper preparation

### Research questions

1. Can a multilingual speech encoder be adapted to align Kannada speech with
   text while preserving useful acoustic and semantic distinctions?
2. How do audio/text retrieval metrics change under speaker-disjoint and
   semantic-group-disjoint evaluation?
3. What is the effect of contrastive adaptation on downstream reasoning from
   speech representations, compared with transcription-based input?
4. Can independent audio consumers maintain VAD responsiveness when encoder
   inference falls behind?
5. Do prosodic and turn-taking signals improve conversational responsiveness
   without obscuring user speech?

### Experimental methodology

Use consented, human-verified Kannada recordings and reference transcripts.
Hold out speakers and semantic groups; measure leakage. Report bidirectional
Recall@K for retrieval, CER/WER for ASR with a declared normalization
protocol, embedding integrity, encoder latency distributions, real-time factor,
queue coverage, and dropped audio. Compare baseline and adapted checkpoints
with identical audio and hardware. Include ablations for pooling, loss,
speaker overlap, prosody, and turn-taking policy. Preserve immutable model
hashes, split manifests, commands, seeds, environment metadata, and logs.

### Established results, observations, and hypotheses

- **Established from local artifacts:** IndicVoices manifest counts and split
  overlaps; checkpoint hashes; stored retrieval metrics; the 27-clip pilot
  integrity/latency output; decoder interface probes.
- **Preliminary observations:** the contrastive run greatly improved paired
  retrieval on its supplied validation split; real-time encoder backlogs can
  coexist with healthy VAD timing; native decoder execution can emit text
  without producing a validated Kannada transcription.
- **Not established:** speaker-disjoint semantic generalization, Kannada
  decoder accuracy, downstream LLM benefit, production real-time readiness,
  or physical echo-cancellation quality.
- **Hypotheses / future work:** semantic retention under contrastive
  fine-tuning; gains from prosody-aware reasoning; robust low-latency
  backchannel timing.

### Limitations

Current limits include train/validation speaker overlap, repeated
transcripts, no human-reviewed semantic pair set, a 27-file pilot from only a
few filename-identified speakers, unverified pilot rights, encoder backlog and
drop risk, no downstream reasoning evaluation, no complete end-to-end
integration, and no validated Kannada transcription result from the local
SraVaani decoder experiment.

## Roadmap

1. Establish Vaani Kannada ASR as an **independent** baseline after access
   authorization; do not attach its decoder to SraVaani.
2. Evaluate Kannada transcription on a rights-cleared, human-verified test
   set; report CER/WER.
3. Build speaker- and semantic-group-disjoint embedding evaluation sets.
4. Investigate downstream reasoning from speech representations with a
   defined task and baseline.
5. Resolve live buffer coverage and encoder latency on target hardware.
6. Connect prosody and backchannel orchestration to an actual reasoner; test
   duplex playback with validated echo handling.
7. Collect and annotate an ethically sourced Kannada speech/semantic
   benchmark.
8. Run ablations, reproduce results, and prepare the research paper.

All roadmap items remain future work unless explicitly identified as
implemented above.

## References

- [SraVaani-1.0 model card and local inference example](./models/SraVaani-1.0/README.md) — advertised language coverage and native wrapper details.
- [SraVaani-1.0 paper](https://arxiv.org/abs/2608.08235), *SraVaani 1.0: Scaling Inclusive Speech Recognition for Indic Languages*, Sujith Pulikodan et al., 2026 (bibliographic metadata as listed in the local model card).
- [Project Vaani model catalogue](https://vaani.iisc.ac.in/models).
- [Vaani FastConformer Kannada on Hugging Face](https://huggingface.co/ARTPARK-IISc/Vaani-FastConformer-Kannada) — Hub metadata lists Kannada (`kn`), NeMo ASR, and MIT license; access is gated.
- [VAANI paper](https://arxiv.org/abs/2603.28714), *VAANI: Capturing the language landscape for an inclusive digital India*, Sujith Pulikodan et al., 2026 (metadata listed on the official model page).
- [IndicVoices dataset](https://huggingface.co/datasets/ai4bharat/IndicVoices).
- [`embedding_training/README.md`](./embedding_training/README.md), [`embedding_evaluation/README.md`](./embedding_evaluation/README.md), and [`backchannel/README.md`](./backchannel/README.md) for experiment-specific procedures and limitations.
