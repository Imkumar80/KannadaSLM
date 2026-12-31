# Kannada ASR forensic recovery report

Audit date: 2026-12-20 (Asia/Calcutta). All new inference was CPU-only. This report separates historical repository artifacts from the new recovery baseline. No existing checkpoint, source dataset, or original manifest was modified.

## 1. Historical experiment reconstruction

The committed training implementation initializes `nvidia/stt_en_conformer_transducer_large` (`nemo_train.py`, committed version lines 23-25). It is an English Conformer RNNT/BPE checkpoint, not SraVaani. The saved `data/combined_dataset/sravaani_finetuned.nemo` archive restores as `EncDecRNNTBPEModel`, contains a 1,024-piece English SentencePiece tokenizer, and has zero Kannada-script vocabulary pieces. The Kannada sentence `ಕನ್ನಡ ಭಾಷಣ ಗುರುತಿಸುವಿಕೆ ಪರೀಕ್ಷೆ` encodes with four unknown pieces. Changing the Python model class cannot add Kannada tokens or make the decoder emit Kannada.

The committed recipe specifies batch size 16, max audio duration 16.7 s, shuffle enabled, zero data-loader workers, learning rate `1e-4`, weight decay `0.001`, five epochs, one GPU, fp16, and gradient accumulation 4. It disables validation setup and sets `limit_val_batches=0.0`. The RNNT loss wrapper moves logits and labels to CPU for `torchaudio.functional.rnnt_loss`, then returns loss to the original device; it also replaces WER with dummy functions. The initialization exception handler only logs a warning and continues, after which `model` may be undefined. These are source-configured values, not independently verified run values.

The archived model is not byte-identical to the cached English checkpoint: 594/699 tensors differ (4,892,507 tensor elements), while the architecture and tokenizer hashes match. Its config points to the Kannada combined manifest for training but still points to LibriSpeech for validation and test. The `.nemo` archive has weights/config/tokenizer only; it contains no optimizer state, epoch, global step, or completion record. The committed training script saves only after `trainer.fit()`, so the changed weights and saved archive are evidence consistent with a training run reaching save, but the archive alone cannot prove the exact run, epoch count, or that the intended script produced it.

The strongest historical answer is therefore: **some weight modification almost certainly occurred, but successful Kannada ASR fine-tuning was not established.** The model remains English-tokenized and fails to transcribe Kannada meaningfully. No valid historical Kannada WER/CER can be recovered.

| Historical question | Finding | Evidence artifact | Confidence |
|---|---|---|---|
| Base model | `nvidia/stt_en_conformer_transducer_large`, cached revision `a40623d1796368b64a9433bce3bcd75fce379a7b` | `checkpoint_comparison.json`; committed `nemo_train.py:23-25` | High |
| Architecture | Conformer RNNT with BPE; archive target `EncDecRNNTBPEModel` | `archive_model_config.yaml`; `checkpoint_inspection.json` | High |
| Tokenizer | English SentencePiece BPE, vocabulary size 1,024 | `archive_model_config.yaml`; tokenizer in archive | High |
| Kannada vocabulary support | Zero Kannada-script pieces; four unknown pieces for probe sentence | `checkpoint_inspection.json` | High |
| Training completion | Archive weights differ materially from cached base; no run metadata or trace ties it to a completed intended run | `checkpoint_comparison.json`; archive has no optimizer/global step/epoch | Moderate that some weight change happened; low on exact run completion |
| Saved archive provenance | Config references Kannada combined train manifest, English LibriSpeech validation/test; archive file has no training state | `named_archive_config.yaml`, `checkpoint_inspection.json` | High |
| Valid historical evaluation | None. WER mocked to zero; validation disabled; attempted CER uses wrong class and has no preserved valid held-out output | committed `nemo_train.py:61-66,89,101-109`; `third_module/transcribe_nemo.py:13,21,32-47` | High |

The historical WER path is invalid by construction. `nemo_train.py` replaces `model.wer.update` with a no-op and `model.wer.compute` with a constant zero at committed lines 61-66. Validation setup is commented out at line 89, and the trainer sets `limit_val_batches=0.0` at line 109. Thus any zero WER from that metric is mocked, and no Kannada validation WER was measured. `third_module/transcribe_nemo.py` restores an RNNT archive as `EncDecCTCModel` (line 13), considers at most five metadata rows (line 21), and calculates CER per row without a held-out split; it then appends an unweighted mean to a report. That attempted CER is not a valid historical held-out result, and the wrong model class should fail to restore this RNNT archive. The report describes the attempt as a SraVaani CTC evaluation, but the training source loads the English RNNT checkpoint and the archive is RNNT.

## 2. Checkpoint inspection and corrected inference

The saved archive was inspected internally and restored using the correct NeMo class `EncDecRNNTBPEModel`. Both the saved archive and the cached original English checkpoint loaded and ran on the same 16 kHz mono Kannada WAV. Both produced Roman/English-looking gibberish rather than Kannada. The SraVaani model produced the exact reference on this one-clip smoke input. Full outputs and archive hashes are in `checkpoint_inspection.json`, `checkpoint_comparison.json`, and `smoke_inference_results.json`.

The original archive smoke test required a temporary extraction directory. After allowing that temporary extraction into the isolated recovery folder, model restoration succeeded. The earlier permission failure and Hypothesis serialization correction are execution history, not model failures.

### Post-hoc before/after diagnostic on the same 462 clips

At your request, I then evaluated the cached original English RNNT checkpoint (“before”) and the saved modified archive (“after”) across all 462 test utterances, using the same manifest, correct RNNT class, CPU decoding, normalization, and metric implementation. Both runs completed with zero inference failures. The outputs from **both checkpoints contained zero Kannada-script codepoints**. There were 12 empty predictions before and 9 after.

| Checkpoint | WER, NFC + whitespace | WER, punctuation removed | Codepoint CER, NFC + whitespace | Codepoint CER, punctuation removed |
|---|---:|---:|---:|---:|
| Original English base (“before”) | 116.11% | 117.29% | 91.85% | 91.77% |
| Saved archive (“after”) | 127.43% | 129.33% | 94.60% | 94.49% |

These values are **computed diagnostic metrics**, not valid Kannada-ASR scores. WER exceeds 100% because the hypotheses contain many insertions relative to the Kannada references. The tokenizer cannot output Kannada script, and all “after” utterances/speakers appear in the archive’s training manifest. The observed after-minus-before difference is +11.32 percentage points WER and +2.74 points codepoint CER; it does not establish that fine-tuning harmed Kannada ASR or even that the archive corresponds to the configured run. Full paired hypotheses and metrics are in `historical_before_after/`.

## 3. Dataset audit and split integrity

The corpus contains 3,105 clean IndicVoices utterances, 6.6045 hours, 120 speakers, 24 dialect labels, all mono 16 kHz FLAC/PCM16. There are no missing or unreadable files, empty transcripts, invalid UTF-8 round trips, replacement characters, suspected mojibake, or duplicate-audio groups. There are two duplicate transcript groups in the clean corpus. Text contains Kannada script and some Latin codepoints.

The available speaker-disjoint split is preserved under `asr_recovery/`: train 2,287 utterances / 4.8456 hours / 82 speakers; validation 356 / 0.7522 hours / 20 speakers; test 462 / 1.0067 hours / 18 speakers. No speakers or exact audio hashes cross these three splits. Audio and manifest data were read-only; split manifests are copied under the recovery directory with repository-relative paths.

There is a major historical leakage issue: the old `data/combined_dataset/train_manifest.jsonl` has 3,590 rows and contains **all 356 current validation utterances and all 462 current test utterances**, including every one of their speakers. The exact path and speaker intersections are recorded in `dataset_leakage.json`. Therefore the historical combined manifest cannot support held-out WER claims or be used for model selection. The fresh split is suitable for a new supervised experiment, subject to the external pretrained model's possible corpus overlap.

## 4. New SraVaani pretrained baseline

Because the English NeMo archive is unsuitable, the local Kannada-capable checkpoint `ARTPARK-IISc/SraVaani-1.0` was evaluated as a **new pretrained baseline**, not as a continuation of the historical experiment. Its model card describes a multilingual 430M FastConformer/TDT-CTC model, 16 kHz input, 5,000-piece tokenizer, Kannada support, MIT license, and Vaani/Vaani-transcription training sources. The tokenizer has 424 Kannada-script pieces and encodes the probe sentence with no unknown pieces. Local weights are an FP16 TorchScript inference export.

The full held-out test split ran on CPU in 163.7 seconds for 3,624.1 seconds of audio. All 462 predictions were produced; there were zero empty outputs and zero inference failures. Greedy decoding was run in evaluation mode. Normalization was Unicode NFC plus whitespace collapse. WER uses whitespace-separated words (the reference segmentation convention); no number conversion. Codepoint CER includes spaces; the separately reported grapheme CER uses Unicode `\X` clusters. Punctuation stripping and whitespace collapse produced the same WER/CER here as the raw NFC/whitespace form.

| Metric | Measured baseline |
|---|---:|
| Whitespace WER | 30.61% |
| Unicode codepoint CER (spaces included) | 8.29% |
| Grapheme CER | 11.20% |
| Utterances / speakers / duration | 462 / 18 / 60.40 min |
| Empty / failed outputs | 0 / 0 |

Speaker-cluster bootstrap 95% intervals (10,000 resamples, seed 20261220) are WER 23.31%-38.26% and codepoint CER 6.10%-10.80%. Error categories: 53 exact, 109 minor (WER <= 0.20), 225 moderate, 74 major (WER >= 0.50), and one output with no Kannada codepoints. These are descriptive categories, not human quality ratings. Per-speaker results, per-utterance transcripts, and common substitutions/deletions/insertions are in `error_analysis_summary.json` and `error_analysis.csv`.

The model card lists Vaani data sources, but the exact relationship between Vaani and this IndicVoices collection was not recoverable locally. Treat the result as a measured score on this speaker-held-out split with possible pretraining contamination, not as a guaranteed corpus-independent benchmark. This is not a fine-tuned result and must not be compared as if it were a trained checkpoint against the historical archive.

The entire baseline was run twice. The per-utterance CSVs are byte-identical (SHA256 `821b771c749fb65fd06d288b140dd6d52f540525853d6c143df54d4ace94781a`), as are the aggregate metric objects, model-weight hash, and manifest hash. The repeatability record is `repeatability/repeatability.json`.

## 5. Fine-tuning status and validation

No fine-tuning was run. The only local NeMo `.nemo` archive is English-tokenized and unsuitable for Kannada supervision. The SraVaani model is locally available as a TorchScript inference export; its loaded encoder and decoder/joint had 641 and 11 parameter tensors respectively, all with `requires_grad=false`. An in-memory backward probe failed because outputs had no gradient function. The wrapper also marks feature extraction, forward, generation, and transcription with `no_grad`. No checkpoint was written. The SraVaani model card points to a separate fine-tuning recipe/checkpoint access path, but that trainable NeMo artifact and recipe are not present in this repository.

Accordingly, Experiment B (optimizer/parameter-update smoke test) and Experiment C (full Kannada fine-tuning) were blocked after the inference smoke test and baseline. No validation checkpoint-selection metric, fine-tuned checkpoint, fine-tuned WER/CER, or improvement is reported. `training_config.yaml`, `training_log.json`, and `validation_metrics.json` explicitly record this stopped status.

## 6. Historical code and authorship evidence

| Component | Git evidence | Safe attribution | Confidence |
|---|---|---|---|
| `nemo_train.py` | Added in `a41c3544a792817ef37cf46d0e02a0499d18c0e0`, 2026-10-01, author field `Iamkumar80 <email redacted>` | Git records that account as commit author | High for commit metadata; not proof of line-by-line authorship |
| `third_module/transcribe_nemo.py` | Introduced in `dc3c78ff1a0ce1650d32c1a2d86713be5b22aeda`, 2026-10-12, same author field | Git records that account on a broad third-module feature commit | High for commit metadata; individual contribution split unknown |
| `third_module/comparison_report.md` and associated assets | Added in the same broad `dc3c78ff` commit | Commit-level attribution only; report and outputs may include collaborative or generated material | Low for individual authorship |
| `data/combined_dataset/sravaani_finetuned.nemo` | Local archive has no tracked Git history/provenance | Cannot identify who generated it or with which exact run | Unknown |
| `asr_recovery/` | Created in this recovery task | Generated by this audit session | High |

Git identity is evidence of the account recorded as author, not independent proof of who wrote each line. The `.nemo` archive is local/ignored and has no commit provenance. Do not infer personal authorship beyond the account-level evidence without contributor confirmation.

The working tree was already dirty before this recovery work. In particular, the current uncommitted `nemo_train.py` has an unrelated command string pasted before its imports and is not the committed historical version. This recovery work created files only under `asr_recovery/`; the original data, manifests, and checkpoints were not edited.

## 7. Main technical defects

1. English RNNT/BPE initialization was described as SraVaani/Kannada adaptation; the tokenizer has no Kannada pieces.
2. WER was monkey-patched to constant zero, and the validation loop was disabled.
3. Historical train manifest contains the entire nominal validation and test split.
4. Saved archive lacks training provenance metadata, optimizer state, step/epoch, and validation results.
5. Inference restored RNNT weights with a CTC class, then attempted only a tiny, mismatched CER path.
6. The reported/attempted CER is not reproducible from committed outputs; no valid historical baseline/fine-tuned comparison exists.
7. Current local training wrapper is additionally dirty at line 1; use the committed revision for historical reading, not the modified worktree script.
8. The manifest audit validates transcript encoding and file integrity, but cannot automatically establish that every transcript semantically matches its audio; the supplied test-set numbers are metric reproducible, not a human-verified transcription audit.

## 8. Reproduction

See `environment.txt` and `commands.log` for package versions and commands. The new baseline can be reproduced, subject to identical local model files, by running:

```powershell
$env:CUDA_VISIBLE_DEVICES=''
$env:PYTHONUTF8='1'
python asr_recovery/audit_dataset.py
python asr_recovery/audit_leakage.py
python asr_recovery/inspect_checkpoint.py
python asr_recovery/compare_nemo_checkpoints.py
python asr_recovery/smoke_inference.py
python asr_recovery/evaluate_sravaani_baseline.py
python asr_recovery/analyze_baseline.py
```

The test manifest SHA256 is recorded in `baseline_results.json`; model weight, tokenizer, wrapper, archive, and source checkpoint hashes are recorded in the checkpoint and baseline JSON files. The exact training checkpoint is unavailable, so no historical training run is exactly reproducible.

## 9. Direct answers

1. **Did original Kannada NeMo fine-tuning complete?** There is evidence weights changed and the `.nemo` archive was saved. This is consistent with training reaching the save line, but completion of the intended run/epochs cannot be independently verified. It did not establish a valid Kannada model or evaluation.
2. **Is `sravaani_finetuned.nemo` genuinely Kannada-fine-tuned?** No valid Kannada capability is demonstrated. It uses an English tokenizer with zero Kannada pieces and produces English-like gibberish on Kannada. Some tensors differ from the English base, but that only proves weights changed.
3. **What was the original pretrained model?** `nvidia/stt_en_conformer_transducer_large`, cached revision `a40623d1796368b64a9433bce3bcd75fce379a7b`, an English Conformer RNNT/BPE model.
4. **Why was original WER invalid?** It was replaced with a constant-zero mock; validation was disabled. The later inference script also used the wrong CTC restore class for RNNT weights.
5. **Can original baseline WER be recovered?** No meaningful Kannada WER can be recovered from the English tokenizer/model; there are no original valid held-out predictions.
6. **Can original fine-tuned WER be recovered?** The original run’s valid held-out WER cannot be recovered. I did calculate a fresh post-hoc diagnostic on the saved archive: 127.43% WER and 94.60% codepoint CER, compared with 116.11% and 91.85% for the original English base. These are invalid as Kannada-ASR scores because the tokenizer cannot emit Kannada and the archive’s training manifest includes these test clips.
7. **What new experiment was run?** Correct-class RNNT restore/inference tests, a paired 462-utterance CPU “before/after” diagnostic for the English base and saved archive, and a full SraVaani 1.0 pretrained baseline on the speaker-held-out split.
8. **Genuine baseline/fine-tuned values?** No valid original Kannada baseline or fine-tuned score exists. The new SraVaani pretrained baseline measured WER 30.61%, codepoint CER 8.29%, grapheme CER 11.20%. Fine-tuning was not run. The paired historical-checkpoint numbers are diagnostic only.
9. **What was fixed?** The archive was inspected/restored using its real RNNT/BPE class; the Kannada-capable SraVaani inference path was smoke-tested; split leakage was detected and isolated manifests were created; evaluation now preserves failed/empty hypotheses, documents normalization, records per-utterance outputs, and computes real WER/CER.
10. **What can be claimed in an interview?** The repository contains an attempted NeMo ASR adaptation based on an English checkpoint, but its zero WER was mocked and the saved archive is not a validated Kannada ASR model. The defensible new work is the forensic diagnosis plus a measured SraVaani multilingual baseline on 462 speaker-held-out utterances. Do not claim a completed Kannada NeMo fine-tune or an improvement until a Kannada-compatible trainable checkpoint is obtained and a leakage-safe training/evaluation run is completed.
