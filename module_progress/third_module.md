# Module 3 — Kannada Text-to-Speech

**Status snapshot: 2 November 2026**  
**Purpose:** Generate Kannada speech and manage streaming, turn-taking, and interruption independently of the still-future Module 2 interface.

## What is built

- Svara-TTS v1 + SNAC LoRA training, evaluation, and inference pipelines.
- A frozen Model A adapter, `svara_kannada_lora/adapter_model.safetensors` (SHA-256 recorded in the source dossier).
- Standalone TTS abstractions: `TTSBackend`, mock and Svara backends, cancellation, Kannada punctuation chunking, pause insertion, and a recorded-asset registry.
- A thread-safe scheduler with **REFLEX > BRIDGE > MAIN** priority, FIFO within priority, bridge discard, and barge-in cancellation.
- A CLI and 29 documented tests; the dossier records all 29 passing, including a real Model A synthesis smoke test.

## Data and model experiments

| Experiment | Data and training | Result and decision |
|---|---|---|
| Baseline characterization | 100 Svara-TTS baseline samples; 10 matched bookish/colloquial sentences × 5 prompt tags × 2 voices | Pronunciation 4.81/5 and naturalness 4.61/5 in reported human scores. Emotion-tag pitch variation under 3.5%; the base model does not reliably follow emotion tags. Colloquial text showed more pitch dynamism. |
| IndicVoices-R curation | 3,105 valid utterances / 6.60 h / 120 speakers; speaker-disjoint train 2,287, validation 356, test 462. Separate prosody recordings excluded. | Clean partitions documented; zero speaker overlap reported. |
| Model A (retained) | 300 train / 50 validation samples; LoRA r=32, alpha=64; 4 epochs / 152 steps; initial 768-token context. | Best validation loss 4.5294. Audit found 42.3% utterance truncation. Preferred by the researcher for naturalness, but weak EOS on long colloquial output. **Frozen as the current production adapter.** |
| Model B (rejected) | Full 2,287-sample IndicVoices-R training; 1,536-token context; 3 epochs / 858 steps. | Validation loss 4.0710 and 0% training truncation; listening found unnatural inter-word gaps. Adapter was decommissioned/deleted. |
| Model C (rejected) | 270 Zenodo emotion samples for training, 60 validation, 138 held-out; fine-tuned on Model B. | Validation loss 4.7209; larger pitch/energy variation but listening found pauses rather than convincing emotion. Adapter was decommissioned/deleted. |
| Generation search | 12 settings / 48 samples, then three seeds for finalists | C04 (T=0.7, top-p=0.90, repetition penalty=1.1) reached 6/6 natural EOS across seeds. C01 (top-p=0.80) was used for the separate 72-sample model comparison. |

### Controlled comparison snapshot

The 72-sample comparison used two sentences × six tags × two voices × three models, fixed seed 42. Objective metrics and one researcher’s blinded listening do not give the same ranking.

| Measure | Model A — retained | Model B — rejected | Model C — rejected |
|---|---:|---:|---:|
| Natural EOS, overall | 70.8% | 87.5% | 91.7% |
| Natural EOS, colloquial sentence | 41.7% | 75.0% | 83.3% |
| Mean generation latency | 26.94 s | 17.94 s | 24.48 s |
| Mean pitch standard deviation | 17.6 Hz | 22.5 Hz | 30.4 Hz |
| RMS standard deviation | 0.0229 | 0.0307 | 0.0727 |
| Listening decision | Preferred for naturalness | Rejected: gaps | Rejected: pause-heavy, not genuinely expressive |

### Graph: validation loss and EOS

Lower loss is better; higher EOS is better. Bar scales are 20 characters for 0–5 loss and 0–100% EOS, respectively.

```text
Validation loss (lower is better)
Model A 4.5294 | ██████████████████
Model B 4.0710 | ████████████████
Model C 4.7209 | ███████████████████

Natural EOS (higher is better)
Model A 70.8%  | ██████████████
Model B 87.5%  | ██████████████████
Model C 91.7%  | ██████████████████
```

## Optimization and interpretation

- Corrected the training objective to causal loss over SNAC audio tokens, aligned the seven-codebook token offsets, and masked prompt tokens from the loss.
- Expanded later training context from 768 to 1,536 tokens, eliminating truncation in Models B/C; lower validation loss did **not** make them sound more natural.
- A generation audit found repetition penalty 1.0 could cause looping / near-silent collapse. C04 was the only finalist with 100% EOS in the three-seed check.
- Deployment safeguards include chunking (up to 120 characters), bounded token generation, cancellation, and punctuation-aware pauses. Model A does not provide reliable emotion, dialect, intensity, or generative pace control; the style interface reports these limits.
- Retaining Model A is a perceptual choice, not a claim that it wins on EOS, speed, or validation loss. Long conversational inputs require special care.

## Still to do

1. Integrate with Module 2 when its API is available; verify live chunk delivery, reflex preemption, bridge cancellation, and audio output end to end.
2. Run a broader native-listener study (multiple raters, MOS / intelligibility / preference with uncertainty) and Kannada ASR-based CER/WER. Current listening conclusions are single-rater.
3. Evaluate Model A on diverse, unseen text, speakers, and longer utterances using the production chunking and best multi-seed generation settings; report EOS, naturalness, latency, and failure cases together.
4. If emotion control remains a goal, improve emotion data diversity and conditioning rather than interpreting acoustic variance as success; the current six-script corpus is narrow and has documented audio/orthography defects.
5. Validate streaming latency and barge-in on target hardware; settle reproducible inference settings and model-loading behavior.
6. Complete dataset/checkpoint rights review before any public release; the dossier explicitly holds publication pending written clearance.

## Conclusion

The standalone TTS and scheduling subsystem is implemented and tested. The best-supported practical asset is **Model A**, chosen for perceived naturalness despite a notable EOS weakness on colloquial phrases. Models B/C improved selected objective metrics but were rejected after listening. **Module 3 is ready for integration work, not yet validated as a complete conversational product or through multi-rater evaluation.**

## Evidence

- [Module 3 README](../third_module/README.md)
- [Research and technical dossier](../third_module/MODULE_3_TECHNICAL_AND_RESEARCH_DOSSIER.md)
- [Phase 1 baseline report](../third_module/phase1_report.md)
- [Stage 3 controlled comparison](../third_module/stage3_report.md)
- [Generation-parameter search](../third_module/parameter_search/final_report.md)
- [Module 3 task tracker](../third_module/TODO.md)
