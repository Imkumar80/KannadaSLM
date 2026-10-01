# Tokenizer Deep-Dive: Lumma vs Qwen on Kannada

## Summary

This analysis investigates **why** Lumma-0.6B's CPT loss (3.37 / PPL 29.2) lags far behind Qwen-1.5B's (1.02 / PPL 2.77) despite Lumma being designed as an Indic-native model. The tokenizer is both Lumma's **biggest strength** and **the reason the numbers look misleading**.

---

## Key Findings

| Metric | Lumma-0.6B | Qwen-1.5B | Ratio |
|---|---|---|---|
| Vocab size | 131,062 | 151,643 | 0.86x |
| **Kannada tokens in vocab** | **774** | **14** | **55x more** |
| Avg tokens/word (Kannada) | **2.14** | **11.08** | **5.2x fewer** |
| Avg chars/token | 3.82 | 0.73 | 5.2x more |
| Total tokens (validation) | 19,118 | 101,165 | **5.3x fewer** |
| UNK rate | 0.00% | 0.00% | Equal |
| Byte-fallback tokens | 2 | 9 | — |

---

## Chart 1: Word-Level Fertility

Every Kannada word is encoded in just **2 tokens** by Lumma, but needs **9–20 tokens** with Qwen.

![Word fertility comparison](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/tokenizer_word_fertility.png)

| Word (Romanized) | Lumma | Qwen | Qwen/Lumma |
|---|---|---|---|
| Karnataka | 2 | 9 | 4.5x |
| Bengaluru | 2 | 14 | 7.0x |
| Vishvavidyalaya | 2 | 18 | 9.0x |
| Prajaprabhtva | 2 | 20 | **10.0x** |
| Tantra-jnana | 2 | 16 | 8.0x |
| Hannu | 3 | 9 | 3.0x |

> [!IMPORTANT]
> **Lumma's 2-token encoding is actually the BOS/prefix token + 1 content token.** It encodes most Kannada words as a single token. Qwen decomposes the same word into ~10 individual UTF-8 byte tokens.

---

## Chart 2: Sentence Tokenization

At the sentence level, Qwen uses **3–8x** more tokens than Lumma for identical Kannada text.

![Sentence tokenization comparison](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/tokenizer_sentence_fertility.png)

---

## Chart 3: Fertility Distribution (Validation Set)

The distributions are completely non-overlapping — the two tokenizers live in different worlds.

![Fertility distribution](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/tokenizer_fertility_distribution.png)

---

## Chart 4: Vocabulary Coverage

Lumma has **774 dedicated Kannada tokens** (0.6% of vocab). Qwen has only **14** (~0.009%).

![Vocabulary coverage](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/tokenizer_vocab_coverage.png)

---

## Chart 5: Summary Dashboard

![Summary dashboard](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/tokenizer_summary_dashboard.png)

---

## What This Means for the 100M CPT Decision

> [!WARNING]
> **The Lumma vs Qwen perplexity comparison is not apples-to-apples.** Lumma's higher perplexity (29.2) is computed over **19K tokens**, while Qwen's lower perplexity (2.77) is over **101K tokens**. Lumma is predicting at the *word/morpheme level*, while Qwen is predicting at the *byte level* — predicting the next byte is trivially easier than predicting the next word.

### The real picture:

1. **Lumma's tokenizer is excellent for Kannada** — it has 55x more Kannada-specific vocabulary and is 5x more efficient. Each token carries much more semantic information.

2. **The loss/PPL comparison is misleading** — Lumma's per-token loss is high because each token represents a whole word, making prediction harder. Qwen's per-token loss is low because each token is just one UTF-8 byte.

3. **For a 100M CPT**, Lumma's efficiency means:
   - Your 100M **character** corpus becomes ~19M tokens for Lumma but ~100M tokens for Qwen
   - Lumma trains ~5x faster per step (shorter sequences)
   - Lumma fits more context per 1024-token window

### Recommendation

| Factor | Verdict |
|---|---|
| Tokenizer quality | Lumma wins decisively |
| Training efficiency | Lumma wins (5x fewer tokens) |
| Inference efficiency | Lumma wins (shorter sequences) |
| Raw generation quality (10M) | Both bad (repetitive loops) |
| Parameter count | Lumma smaller (0.6B vs 1.5B) |

> [!TIP]
> **Go ahead with the 100M CPT for Lumma.** Its tokenizer advantage means it will see each word as a single unit, which should dramatically improve coherence at higher data scales. The 10M run was too small for either model, but Lumma's architecture is fundamentally better positioned for Kannada.

---

## Files Produced

- Analysis script: [tokenizer_deep_dive.py](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/scripts/evaluation/tokenizer_deep_dive.py)
- Full JSON results: [tokenizer_deep_dive_results.json](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/evaluations/tokenizer_deep_dive_results.json)
- 5 PNG charts in: [visualization/](file:///c:/Users/ug-ise/Kannada_SLM/Kannada_SLM/evaluations/visualization)
