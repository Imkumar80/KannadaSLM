# Dhvani: a Kannada voice-to-voice small language model

Dhvani is a research project to build a spoken Kannada assistant from three parts: a speech front end, a Kannada small language model (SLM), and a Kannada text-to-speech (TTS) system. This repository holds the code, configs, evaluation results and reports for all three.

The main thread is **Module 2, the language model**: choosing a tokenizer and base model, continued pretraining (CPT) on Kannada, evaluating what CPT changed, and supervised fine-tuning (SFT) on distilled Kannada instructions.

```mermaid
flowchart LR
    mic([Microphone]) --> M1
    subgraph M1["Module 1: speech input"]
        vad[TEN-VAD<br/>speech activity] --> enc[SraVaani-1.0<br/>encoder / ASR]
        vad --> pros[Prosody features]
    end
    M1 -- "text / embeddings" --> M2
    subgraph M2["Module 2: Kannada SLM"]
        tok[Lumma tokenizer] --> cpt[Lumma-0.6B<br/>+ Kannada CPT] --> sft[SFT on distilled<br/>Kannada instructions]
    end
    M2 -- "reply text" --> M3
    subgraph M3["Module 3: Kannada TTS"]
        sched[Scheduler<br/>reflex > bridge > main] --> tts[Svara-TTS + LoRA<br/>SNAC audio tokens]
    end
    M3 --> spk([Speaker])
```

## Status at a glance

| Module | What works | What is still open |
|---|---|---|
| 1. Speech input | Live VAD, a ring buffer and SraVaani encoder in a streaming pipeline. Kannada ASR baseline measured (WER 30.6%). Speech-text embedding fine-tune (Recall@1 78.6%). | No Kannada ASR fine-tune yet. Prosody model trained only on synthetic data. Live encoder throughput. |
| 2. Language model | Tokenizer study, three rounds of CPT, a full evaluation suite, SFT distillation pipeline and recovery pilot. | CPT still hurts open-ended generation (empty answers, repetition). Scaling SFT data to 10K–30K. Human review of Kannada quality. |
| 3. TTS | Svara-TTS LoRA adapter (Model A) in production, streaming scheduler with barge-in, 29 tests passing. | Weak stopping on long colloquial text. Single-rater listening tests. Integration with Module 2. |

## Repository map

```
.
├── Kannada_SLM/            Module 2: tokenizer, CPT, SFT, evaluation
│   ├── configs/            YAML training configs
│   ├── scripts/cpt/        CPT trainer, corpus builders, data audits
│   ├── scripts/sft/        Distillation generator, data contract, collator, SFT trainer
│   ├── scripts/evaluation/ Loss, generation and tokenizer evaluators
│   └── evaluations/        Saved results and reports (JSON + Markdown)
├── first_module/           Module 1: VAD, SraVaani encoder, prosody, embedding fine-tuning
├── asr_recovery/           Kannada ASR audit and SraVaani baseline evaluation
├── third_module/           Module 3: Svara-TTS LoRA training, inference, scheduler
├── module_progress/        One-page status reports for modules 1 and 3
└── assets/readme/          Figures in this README and the script that draws them
```

Model weights, datasets and checkpoints are not committed. The configs and manifests record exact model revisions and file hashes.

---

## Module 2: the Kannada language model

### 1. Tokenizer study

> 📝 **Blog post:** [The tokenizer tax on Indic languages: what I learned while building a Kannada SLM](https://medium.com/@kumarrshet701/the-tokenizer-tax-on-indic-languages-what-i-learned-while-building-kannada-slm-2c054fbd1759)

Kannada is expensive for general-purpose tokenizers: most of them split one Kannada word into many byte-level pieces. That makes training slower, uses up the context window and makes generation harder. Before choosing a base model, we measured how many tokens each tokenizer needs for the same Kannada text.

![Tokens per Kannada word](assets/readme/tokenizer_fertility.png)

| Tokenizer | Vocabulary | Kannada pieces in vocab | Tokens per word | Characters per token |
|---|---:|---:|---:|---:|
| Lumma-0.6B | 131,062 | 774 | 2.14 | 3.82 |
| Qwen2.5-1.5B | 151,643 | 14 | 11.08 | 0.73 |

- Left chart: three tokenizers on the same 870,171-character Sangraha sample. Source: `Kannada_SLM/results/real_corpus_tokenizer_summary.csv`, script `Kannada_SLM/scripts/multi_tokenizer_comparison.py`.
- Right chart and table: Lumma and Qwen on the CPT validation set. Source: `Kannada_SLM/evaluations/tokenizer_deep_dive_results.json`. The full write-up is `tokenizer_deep_dive_report.md`.
- Lumma needs about **5× fewer tokens** than Qwen for the same text. This is a cost measure, not a quality measure.
- Perplexities from different tokenizers can't be compared directly. Lumma predicts roughly a word per token, while Qwen predicts roughly a byte per token.

**More tokenizer charts** (Lumma vs Qwen on the CPT validation set; full write-up in [`tokenizer_deep_dive_report.md`](tokenizer_deep_dive_report.md)):

| Tokens per word, by example word | Tokens per sentence |
|---|---|
| ![Word fertility](Kannada_SLM/evaluations/visualization/tokenizer_word_fertility.png) | ![Sentence fertility](Kannada_SLM/evaluations/visualization/tokenizer_sentence_fertility.png) |
| **Distribution over the validation set** | **Kannada pieces in each vocabulary** |
| ![Fertility distribution](Kannada_SLM/evaluations/visualization/tokenizer_fertility_distribution.png) | ![Vocabulary coverage](Kannada_SLM/evaluations/visualization/tokenizer_vocab_coverage.png) |

![Tokenizer summary dashboard](Kannada_SLM/evaluations/visualization/tokenizer_summary_dashboard.png)

**Reports and code:**
- Full benchmark report on 467 real Kannada documents: word fragmentation, document density, register-level analysis, cost implications. [PDF](Kannada_SLM/visualization/kannada_tokenizer_comprehensive_report.pdf) · [HTML](Kannada_SLM/visualization/kannada_tokenizer_comprehensive_report.html) · [earlier study PDF](Kannada_SLM/visualization/kannada_tokenizer_study.pdf)
- Three-tokenizer comparison: `Kannada_SLM/scripts/multi_tokenizer_comparison.py`. Lumma vs Qwen deep dive: `Kannada_SLM/scripts/evaluation/tokenizer_deep_dive.py`. Charts: `Kannada_SLM/visualization/plot_benchmark.py`.
- Reproducible benchmark, `Kannada_SLM/scripts/evaluation/benchmark_tokenizers.py`. It feeds the same NFC-normalised, hashed text to each tokenizer with special tokens off, and records:
  - tokens per document, per word and per character;
  - how often documents exceed the length limit;
  - totals by source and by length bucket;
  - the input hash and tokenizer revisions.

```bash
cd Kannada_SLM
python -m scripts.evaluation.benchmark_tokenizers --data <kannada.jsonl> \
  --lumma-tokenizer FrontiersMind/Lumma-0.6B-Base --lumma-revision b7c0fcf5997614e74d629c5f4991d02b518e7959 \
  --qwen-tokenizer Qwen/Qwen2.5-1.5B \
  --output-json evaluations/tokenizer_benchmark/lumma_qwen_kn.json \
  --output-markdown evaluations/tokenizer_benchmark/lumma_qwen_kn.md
```

Add `--limit-documents 100` for a quick check; the report then marks itself as a partial sample.

**Decision:** Lumma-0.6B-Base (`FrontiersMind/Lumma-0.6B-Base`, revision `b7c0fcf5`) became the main base model, with Qwen2.5-1.5B kept as a comparison.

> **A tokenizer detail that matters everywhere:** Lumma's tokenizer adds `<|im_start|>` (ID 1) at the front even with `add_special_tokens=False`. So CPT training saw `[BOS, content…, EOS]`. Every evaluator and the SFT collator have to respect this. See `Kannada_SLM/scripts/cpt/tokenization_contract.py`.

### 2. Continued pretraining (CPT)

CPT means taking a pretrained model and training it further on raw Kannada text with the ordinary next-token objective, so that it absorbs more of the language.

| Run | Base model | Kannada data | Result |
|---|---|---|---|
| M1-Qwen-10M / 100M | Qwen2.5-1.5B | 10M and 100M characters | Held-out loss 1.29 → 0.86 (100M run, `evaluations/m1_100m_comprehensive.json`) |
| M1-Lumma-100M | Lumma-0.6B | 100M characters | Perplexity 39.8 → 25.3, but repeated bigrams rose 0.49 → 0.65 and unique-word ratio fell 0.42 → 0.26 |
| **Lumma CPT-200M v2** | Lumma-0.6B | 200M content tokens, audited and frozen | Loss 3.087 → 2.761, but empty answers rose 5 → 12 of 18 |

**The CPT-200M v2 corpus.** It has 967,548 training documents and 1,824 validation documents from two sources: IndicCorpV2 (672,975 records) and Sangraha verified/kan (294,573 records). The build is versioned and hashed, and it has to pass a strict audit gate (source, deduplication, held-out overlap, token count) before training starts.

**The surprising result:** CPT made the model better at predicting Kannada text and worse at answering. The held-out loss improved, but the model started stopping straight away (immediate EOS) or looping.

![CPT loss vs generation](assets/readme/cpt_loss_vs_generation.png)

Source: `Kannada_SLM/evaluations/lumma_cpt_200m_v2/README.md`. Greedy decoding, 64 new tokens, fixed 18-prompt Kannada battery.

### 3. Evaluation suite

| What it measures | Script | Notes |
|---|---|---|
| Held-out loss and perplexity | `scripts/evaluation/evaluate_cpt.py` | Each document scored once, EOS included; only compared within one tokenizer |
| Fixed generation battery | `scripts/evaluation/evaluate_baseline.py`, `test_battery.py` | Greedy, 18 Kannada prompts: empty answers, Kannada-script ratio, repeated bigrams/trigrams, unique-word ratio |
| Token-level generation diagnostics | `scripts/evaluation/diagnose_lumma_generation.py` | Input and output IDs, first token, EOS position, stop reason |
| Tokenizer cost | `scripts/evaluation/benchmark_tokenizers.py` | Same hashed text for every tokenizer |
| Multi-model comparison | `scripts/evaluation/evaluate_checkpoint_suite.py` | Same data, prompts and decoding across checkpoints |

Some of the scripts in this table (the generation diagnostics and the multi-model comparison) are still being cleaned up and will be added to the repository later.

Lower loss and better generation are different things here. Every comparison reports both, and none of the automatic metrics replace review by a fluent Kannada speaker.

### 4. Supervised fine-tuning (SFT) and distillation

No large Kannada instruction dataset was available, so we built one by **distillation**: a larger teacher model (Gemma 3 27B, run locally through Ollama) writes Kannada conversations, automatic checks throw out the bad ones, and the student (Lumma) is fine-tuned on what survives.

**Released dataset:** [`kumar2235/kannada-sft-instruction-pool`](https://huggingface.co/datasets/kumar2235/kannada-sft-instruction-pool), 32,888 conversations (31,831 train, 1,057 validation), CC BY-SA 4.0.

```mermaid
flowchart LR
    seeds[Topic seeds +<br/>12,000 Kannada<br/>Wikipedia passages] --> bank[Prompt bank<br/>expanded by the teacher,<br/>filtered for language,<br/>length, duplicates]
    bank --> gen[Gemma 3 27B<br/>writes the answers<br/>5 pools, 15% oversampled]
    gen --> val{Automatic<br/>checks}
    val -- "10,656 rejected" --> drop([dropped])
    val -- "33,753 accepted" --> dedup[Dedup + leak check<br/>near-duplicate prompts/answers,<br/>65 held-out eval prompts]
    dedup --> split[Split by topic group<br/>no train/val overlap]
    split --> out[(32,888 conversations)]
```

**How the data was curated** (code: `scripts/sft/distill_pools.py`; plan: `Kannada_SLM/docs/SFT_DISTILLATION_ROLLOUT.md`):

1. **Passages and topics.** 12,000 passages were taken from Kannada Wikipedia (`wikimedia/wikipedia:20231101.kn`) for grounded tasks, keeping each passage's ID, URL and CC BY-SA attribution. Topic seeds cover everyday tasks.
2. **Prompt bank.** The teacher expanded the seeds into user prompts, 24 per topic per round. Prompts were rejected if they had the wrong length or language, Latin text, a dangling reference to text that isn't in the prompt, or were duplicates. Multi-turn follow-ups were rejected if they were unrelated to the first turn or malformed.
3. **Generation in five pools,** with quotas per pool and 15% oversampling so that filtering still leaves enough:
   - **Behaviour:** small talk, advice, rewriting, letters, explanations, translation.
   - **Grounded:** QA and summaries over a supplied passage.
   - **Multi-turn:** follow-ups, corrections, preferences, shortening (2–4 user turns).
   - **Code-mixed:** Kannada with English technical terms, and simple programming tasks.
   - **Facts:** short answers constrained to a source passage.
4. **Automatic answer checks.** Each answer is checked for:
   - script: enough Kannada, no foreign script, Latin only where the task allows it;
   - length and truncation;
   - final punctuation;
   - repetition;
   - for grounded tasks, that the answer and every number in it appear in the passage.

   24% of generated answers were rejected (10,656 of 44,409).
5. **Deduplication and leak check.** 887 near-duplicate prompts, 397 duplicate answers and 57 near-duplicate answers were dropped. So were 37 rows that matched the 65 prompts reserved for evaluation.
6. **Split by topic group** (`meta.base_id`), so that variants of one topic never land in both train and validation. Train/validation overlap is zero, and each split's hash is recorded.

![SFT data curation](assets/readme/sft_data_curation.png)

**What the final data looks like:**
- 45,320 assistant turns, with a median of 26 words per answer.
- Kannada letters make up a median 100% of each answer.
- 9,247 rows carry source and licence metadata from Wikipedia.

Every row keeps its pool, task kind, topic group and teacher in `meta`. Source: the dataset's `dataset_report.json`, `generation_report.json` and `release_audit.json`.

**Limits:**
- The checks test script, length and grounding, not whether the Kannada sounds natural or is correct.
- A fluent-speaker review of 100 sampled rows is set up (`review_samples.jsonl`, `human_review_template.csv`) and still needs to be done.
- The validation split comes from the same pipeline, so it isn't an independent benchmark.

**Training.** `scripts/sft/train_sft.py` uses ChatML turns, and the loss covers only the assistant's reply (`scripts/sft/collator.py`). A data contract checks schema, duplicates, overlap and hashes before training.

**Recovery pilot** (3,000 training rows sampled from the pool, the same rows for every branch):

| Model | Empty answers (of 18) | Repeated bigrams* |
|---|---:|---:|
| Base | 5 | 0.487 |
| 200M CPT | 12 | 0.686 |
| Base + SFT | 1 | 0.510 |
| CPT + SFT | 9 | 0.278 |

\*Computed on non-empty answers only, so read it together with the empty count.

SFT on the base model nearly removes empty answers. SFT on the CPT checkpoint only partly recovers it.

---

## Module 1: speech input and ASR

- **Streaming pipeline.** A 2-second ring buffer feeds three tiers:
  - TEN-VAD for speech activity (16 kHz, 16 ms hops);
  - the SraVaani-1.0 encoder, run only during speech;
  - utterance-level prosody features.

  Details and latency measurements: `first_module/README.md`, `first_module/PIPELINE_ANALYSIS.md`.
- **Kannada ASR baseline.** The pretrained SraVaani-1.0 model (430M parameters, FastConformer) was scored on a test split with no speakers shared with training (462 utterances, 18 speakers, 1 hour). Source: `asr_recovery/experiment_report.md`.

  | Metric | Result | 95% interval (speaker bootstrap) |
  |---|---:|---|
  | Word error rate | 30.61% | 23.31%–38.26% |
  | Character error rate | 8.29% | 6.10%–10.80% |

  This is a pretrained baseline, not a fine-tuned result. SraVaani's own training data may overlap with this test set.
- **An earlier ASR attempt was not valid, and we say so.** It fine-tuned an English NeMo Conformer whose tokenizer has no Kannada characters, its WER was mocked to zero, and its training data contained the test speakers. The audit in `asr_recovery/` documents this, and no number from that run is used.
- **Speech-text embedding fine-tune.**
  - Data: 313,221 IndicVoices Kannada clips.
  - Method: SraVaani's encoder was trained to match a frozen multilingual E5 text teacher (InfoNCE, a contrastive loss).
  - Result: audio→text Recall@1 rose from 0.07% to **78.60%**, and text→audio reached 76.66% (`first_module/embedding_training/README.md`).
  - Caveat: the validation set shares speakers with training.

## Module 3: Kannada text-to-speech

The TTS system is Svara-TTS with LoRA adapters that predict SNAC audio tokens. Three adapters were trained (`module_progress/third_module.md`, `third_module/README.md`):

| Adapter | Training data | Validation loss | Natural stopping | Decision |
|---|---|---:|---:|---|
| Model A | 300 clips, 768-token context | 4.53 | 70.8% | **Kept:** most natural to listen to |
| Model B | 2,287 IndicVoices-R clips, 1,536-token context | 4.07 | 87.5% | Rejected: unnatural gaps between words |
| Model C | Model B + 270 emotion clips | 4.72 | 91.7% | Rejected: pauses instead of emotion |

- Lower loss did not mean more natural speech, which is the same lesson as CPT in Module 2.
- The production settings (temperature 0.7, top-p 0.90, repetition penalty 1.1) gave natural stopping in 6/6 cases across three seeds.
- A thread-safe scheduler handles reflex, bridge and main utterances, and supports barge-in cancellation.

---

## Training recipes

| Stage | Model | Data | Key settings |
|---|---|---|---|
| CPT (Qwen) | Qwen2.5-1.5B | 10M / 100M-char Kannada | 1 epoch, LR 2e-5 cosine, warmup 60, batch 1 × 8 accumulation, length 1,024, bf16 (`configs/qwen_cpt.yaml`) |
| CPT-200M v2 | Lumma-0.6B-Base @ `b7c0fcf5` | 967,548 docs, 200M content tokens | 1 epoch = 24,533 steps, LR 2e-5 cosine, warmup 200, 8 rows × 1,024 tokens per step, AdamW (fused), weight decay 0.01, grad clip 1.0, bf16, seed 42 (`configs/lumma_cpt_200m_v2.yaml`) |
| SFT | Lumma base or CPT checkpoint | 3,000-row pilot / 31,831-row pool | 1 epoch, LR 2.5e-5, length 512, batch 4 × 4 accumulation, loss on the assistant's reply only |
| Embedding fine-tune | SraVaani-1.0 encoder | 313,221 IndicVoices clips | 1 epoch (9,789 steps), batch 32, AdamW LR 1e-5, weight decay 0.01, bf16, InfoNCE vs frozen E5 teacher |
| TTS LoRA (Model A) | Svara-TTS v1 | 300 clips | LoRA r = 32, α = 64, 4 epochs / 152 steps, 768-token context, loss on audio tokens only |

### Quick start (Module 2)

```bash
cd Kannada_SLM
pip install -r requirements.txt

# Held-out loss and the fixed generation battery
python scripts/evaluation/evaluate_cpt.py --model FrontiersMind/Lumma-0.6B-Base \
  --label lumma-base --output evaluations/lumma/baseline_base_loss.json --trust-remote-code
python scripts/evaluation/evaluate_baseline.py --model FrontiersMind/Lumma-0.6B-Base \
  --label lumma-base --output evaluations/lumma/baseline_base_eval.json --trust-remote-code
```

## Limitations

- Most Module 2 results come from one base model (Lumma-0.6B) and one language.
- Kannada fluency and correctness have not yet been judged by people. The automatic metrics are diagnostics.
- The SFT data is teacher-generated and needs review by a fluent speaker before wider use. Wikipedia passages carry CC BY-SA attribution.
- The ASR and TTS listening results are single-rater, or baselines with possible training-data overlap, as noted above.

## Hardware

One NVIDIA RTX 6000 Ada (48 GB), PyTorch 2.14 + CUDA 13.2, Transformers 5.17.

## License

Research code. Models and datasets are used under their own licenses (Lumma and Qwen: Apache 2.0; SraVaani: MIT; IndicCorpV2, Sangraha and Kannada Wikipedia: see their cards). Check these before redistributing any weights or data.
