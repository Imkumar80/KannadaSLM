# Module 1 — Live Kannada Voice Input

**Status snapshot: 11 November 2026**
**Purpose:** Turn microphone audio into speech-activity events, SraVaani embeddings, and utterance-level prosody metadata. This is an input pipeline, not a trained Kannada speech-to-text system.

## What is built

- A shared, thread-safe, 2-second PCM ring buffer with independent readers.
- **Tier 0 — TEN-VAD:** 16 kHz audio, 256-sample / 16 ms hops; speech onset after 2 hops and end after 12 silent hops.
- **Tier 1 — SraVaani-1.0:** local pretrained encoder, gated by VAD; emits pooled embeddings, not transcripts.
- **Tier 2 — Prosody:** utterance accumulator and SVM inference path using pitch, energy, speaking-rate, spectral and MFCC features; no trained real-audio model artifacts are evidenced, and the live path defaults to `MockProsodyDetector`.
- Worker orchestration, mock components, WAV/demo input, and a microphone test entry point.

## Data and model work

- Prosody audio is organized under `../first_module/prosody/manual_dataset/` (165 files in the current folder snapshot); `../first_module/attachments/` contains 30 further audio files. A separate backchannel set has 30 audio clips under `../first_module/backchannel/backchannel_dataset/audio/` and a metadata CSV at `../first_module/backchannel/metadata_backchannel.csv`.
- The prosody loader expects speaker/dialect/sentence/emotion labels in filenames and groups evaluation by speaker. Dataset provenance, label balance, and metadata-to-file consistency still need a formal audit before treating these recordings as a benchmark.
- **No production prosody model training on real Kannada recordings is evidenced.** The documented 45-clip training/CV run used deliberately synthetic tones to test the pipeline only; its accuracy is not a real-world result. No trained `.joblib` models are present in the prosody folder snapshot, and the live pipeline defaults to `MockProsodyDetector`.
- The live worker remains a separate integration path. Its local pretrained SraVaani checkpoint was preserved; the embedding fine-tune below is not yet wired into microphone inference. Streaming downstream interpretation is not wired in.

## Completed embedding fine-tuning (offline)

- Prepared the complete IndicVoices Kannada split from 90 Parquet shards at Hub revision `c96f9088f138cf89d419da7e8e643e1f05c00a87`: 313,221 training and 4,126 validation examples. All audio decoded and was written as mono 16 kHz FLAC.
- Fine-tuned a separate SraVaani-1.0 encoder checkpoint for one epoch (9,789 steps, batch size 32) using duplicate-aware audio/text InfoNCE against a frozen multilingual E5 teacher. The output remains 1,024-dimensional; the original checkpoint and verified backup were not modified.
- On the validation retrieval benchmark, audio-to-text and text-to-audio Recall@1 were 78.60% and 76.66%, respectively. This is not WER or downstream LLM evaluation. The validation set shares 218 speakers with training and includes repeated transcripts.
- The fine-tuned checkpoint is `../data/first_module_embedding/runs/full-multipos-b32-20261111/model/model-asr.fp16.ts`; prepared manifests, statistics and results are under `../data/first_module_embedding/`. The preserved baseline backup is `../data/model_backups/SraVaani-1.0-baseline-20261111/model-asr.fp16.ts`. These generated artifacts are intentionally not committed.

## Experiments and measured results

The documented real-audio integration test streamed a 7.6-second WAV and observed two speech starts and ends. The local encoder produced embeddings; results below come from different test runs and should not be read as a single benchmark.

| Test path | Result | Interpretation |
|---|---:|---|
| Mock encoder + mock VAD | 15 windows; max VAD hop 1.56 ms | Plumbing and responsiveness pass; not model-quality evidence. |
| Local SraVaani encoder | 11 windows; 125.76 ms/window; 920 ms cold start | Model loads and emits embeddings; sustained live throughput / cursor drift remain concerns. |
| TEN-VAD, local-model integration | 15.8 ms max in one run; 18.96 ms max in another | Near or above the 16 ms hop budget; second run notes in-process overhead. |
| Synthetic prosody CV | 73% emotion accuracy; 93% dialect accuracy | Synthetic-only code-path check; do not use as expected real-audio accuracy. |

### Latency snapshot

Bars use a common **20-character scale for 0–130 ms**. VAD's 16 ms budget is a separate threshold; encoder time is per 480 ms audio window.

```text
Mock VAD max       1.56 ms | ▎
Real VAD max      18.96 ms | ███                 (16 ms budget)
SraVaani / window 125.76 ms| ███████████████████
```

## Optimization decisions

- Independent ring-buffer readers and VAD gating keep encoder/prosody work from blocking speech detection.
- The 480 ms encoder window is a working default, not a benchmark-selected optimum. Backlog handling skips stale audio rather than allowing unlimited lag.
- GPU inference, shorter lookahead, and a larger buffer were proposed, but their effects are not yet measured. Lower VAD hop size is likewise a tuning option, not a verified improvement.

## Still to do

1. Train and evaluate prosody models on consented, labeled real Kannada audio with speaker-disjoint splits; compare against the mock and publish confusion matrices.
2. Audit audio labels, speaker coverage, consent/provenance, and metadata paths; repair inconsistencies before using the set for training.
3. Measure sustained microphone performance on target hardware: VAD p50/p95/max, encoder lag/overflow, missed speech, and turn-end delay. Benchmark lookahead and GPU/CPU options.
4. Connect embeddings to a downstream ASR/SLM interface; verify embedding shape and end-to-end latency.
5. Test the actual microphone path and error recovery, then replace mock prosody in deployment. Keep model-access credentials out of plaintext files.

## Conclusion

The modular capture, VAD gating, local encoder loading, and embedding path are implemented and have passed file-based integration checks. **The main unresolved risks are real-time encoder throughput and the absence of validated real-audio prosody models.** Treat synthetic classifier scores and mock pipeline output strictly as plumbing evidence.

## Evidence

- [Pipeline analysis and recorded measurements](../first_module/PIPELINE_ANALYSIS.md)
- [Prosody data/training notes](../first_module/prosody/README.md)
- [Prosody trainer](../first_module/prosody/train.py)
- [Real-audio pipeline test](../first_module/prosody/test_pipeline.py)
- [Synthetic-only prosody test](../first_module/prosody/test_synthetic_plumbing.py)
- [Embedding fine-tuning workflow](../first_module/embedding_training/README.md)
