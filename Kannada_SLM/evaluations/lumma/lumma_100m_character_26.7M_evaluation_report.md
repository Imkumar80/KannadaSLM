# M1-Lumma-100M Evaluation Report

## Executive Summary

The **M1-Lumma-100M** experiment represents the second phase of Kannada Continual Pre-Training (CPT) on the `FrontiersMind/Lumma-0.6B-Base` foundation model. This run used a fresh, non-overlapping corpus of **100 million characters** (~50,194 documents) to definitively measure scaling improvements from the initial 10M character run, free from data memorization artifacts.

**Key Findings:**
1. **Perplexity Improved:** Validation perplexity improved from **29.23** (10M run) to **25.95** (100M run), an **11.23% relative improvement**.
2. **Degeneration Persists:** Despite the 10x scale increase, severe text degeneration (looping phrases) remains a critical issue, affecting 10 out of 10 generation prompts.
3. **Throughput:** The model packed tokens efficiently (96.4% packing efficiency into 1024-token contexts) and completed the 1-epoch training in roughly 1 hour (3,724 seconds).

---

## 1. Loss & Perplexity Scaling

The model continued to learn Kannada at 100M characters, demonstrating that the initial 10M gains were not just memorization.

* **Baseline (0M):** Loss = 4.322 | PPL = 75.35
* **M1-Lumma-10M:** Loss = 3.375 | PPL = 29.23
* **M1-Lumma-100M:** Loss = 3.256 | PPL = 25.95

> **Insight:** Scaling data by 10x yielded a steady, logarithmic drop in loss. The validation cross-entropy per raw Kannada character is now **0.839**, confirming the model is becoming significantly more capable of predicting Kannada text sequences.

![Loss Progression](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/lumma_scaling_loss.png)

---

## 2. Text Generation & Repetition Rate

While statistical loss improved, the actual generation quality remains catastrophically broken. The model enters aggressive repetition loops almost immediately after the prompt.

### Repetition Metrics (100M run)
* **Mean Bigram Repetition Rate:** **0.888** (Terrible; near 1.0 means almost every bigram is repeated).
* **Mean Trigram Repetition Rate:** **0.885**
* **Unique Word Ratio:** **0.091** (Extremely low vocabulary diversity during generation).
* **Degenerate Outputs:** 10 / 10 prompts resulted in looping text.

### Example Generation (Grammar Correction Prompt)
**Prompt:** `ಈ ವಾಕ್ಯವನ್ನು ಸರಿಪಡಿಸಿ: ನಾನು ನಿನ್ನೆ ಶಾಲೆಗೆ ಹೋಗುತ್ತಾನೆ.`
**Output:**
> "ನಾನು ನನ್ನ ಸ್ನೇಹಿತರನ್ನು ಭೇಟಿಯಾಗಲು ಹೋಗುತ್ತೇನೆ. ನಾನು ನನ್ನ ಸ್ನೇಹಿತರನ್ನು ಭೇಟಿಯಾಗಲು ಹೋಗುತ್ತೇನೆ. ನಾನು ನನ್ನ ಸ್ನೇಹಿತರನ್ನು ಭೇಟಿಯಾಗಲು ಹೋಗುತ್ತೇನೆ. ನಾನು ನನ್ನ ಸ್ನೇಹಿತರನ್ನು ಭೇಟಿಯಾಗಲು ಹೋಗುತ್ತೇನೆ. ನಾನು ನನ್ನ ಸ್ನೇಹಿತರನ್ನು ಭೇಟಿಯಾಗಲು ಹೋಗುತ್ತೇನೆ..."

![Repetition Comparison](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/lumma_scaling_repetition.png)

> **Insight:** The 100M training did **not** fix the repetition issue seen in the 10M run. In fact, the bigram repetition rate worsened slightly from 0.713 (10M) to 0.888 (100M). This suggests the degeneration is structural to this specific CPT setup (e.g., hyperparameter tuning, lack of repetition penalty, or inherent issues with adapting this specific base model), rather than a lack of training data volume.

---

## 3. Training & Corpus Efficiency

The corpus preparation and training pipeline performed flawlessly:
* **Corpus Size:** 100,001,244 characters (hit target exactly).
* **Overlap:** 0 documents overlapped with the 10M run (verified).
* **Training Time:** ~62 minutes (3,724 seconds).
* **Context Packing:** 96.4% efficiency. Lumma's high-fertility tokenizer packs ~3.88 raw characters per token, allowing dense information packing into the 1024 context window.

![Summary Dashboard](C:/Users/ug-ise/.gemini/antigravity-ide/brain/5f497796-d98e-451a-a11e-e08e1ee224d0/lumma_100m_summary_dashboard.png)

---

## Conclusion & Next Steps

Scaling to 100M characters proved that the Lumma model can successfully minimize loss on Kannada text, validating our data pipeline and the model's fundamental capacity to learn the language. However, the persistent generation degeneration (looping) renders the model practically unusable for text generation tasks in its current state.

**Recommendations for Next Experiments:**
1. **Hyperparameter Tuning:** Investigate `repetition_penalty`, `temperature`, and `top_p` sampling during generation. The model might just be stuck in a greedy decoding trap.
2. **Learning Rate Adjustment:** The CPT learning rate might be too high or low, pushing the model into a degenerate local minimum for generation while still improving overall loss.
3. **Qwen Comparison:** Before investing in a 1B token run on Lumma, we should run the exact same 10M/100M experiments on `Qwen2.5-1.5B` to see if the degeneration is unique to Lumma's architecture/tokenizer or a flaw in our CPT methodology.
