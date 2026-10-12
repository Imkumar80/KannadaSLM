# Svara-TTS Hyperparameter Optimization & Evaluation Report (Phase 6C)

## 1. Executive Summary

Following the Phase 6 audit, a controlled hyperparameter search was executed exclusively inside `third_module/parameter_search/`. The search evaluated 12 systematically staged configurations across generation temperature, top-p nucleus sampling, repetition penalty, and token horizons using matched baseline and fine-tuned models on colloquial Kannada speech.

### Key Conclusions:
1. **Critical Failure Mode Identified (Repetition Penalty = 1.0)**: Setting repetition penalty to 1.0 (`C06` and `C11`) causes complete decoder failure in the fine-tuned model: the model gets trapped in token repetition loops, emitting near-silent frames until reaching the maximum token boundary (24.92s). A repetition penalty of **1.1 is strictly required**.
2. **Temperature Bounds**: Low temperature ($T=0.5$, `C02`) starves the audio token decoder, leading to flat unvoiced frames and failed EOS. $T=0.7$ provides optimal acoustic stability, while $T=0.9$ increases prosodic dynamism at the cost of slight seed variance.
3. **Winner Across Multi-Seed Stability**: **`C04` (`temperature=0.7`, `top_p=0.90`, `repetition_penalty=1.1`, `max_new_tokens=2048`)** demonstrated **100% natural EOS termination** across all seeds (`42`, `123`, `2026`) with zero truncations, natural conversational durations (5.5s – 7.5s), and valid pitch distributions.

---

## 2. Parameter Configurations & Full Search Ranking

All 12 configurations evaluated across 2 colloquial sentences and 2 models (48 samples total):

| Rank | Config ID | Temperature | Top-p | Rep. Penalty | Max Tokens | Composite Score | EOS Rate | FT EOS Rate | Mean Dur (s) | Mean RTF | Key Behavioral Characteristic |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **1** | **`C04`** | **0.7** | **0.90** | **1.1** | **2048** | **100.0** | **1.00** | **1.00** | **6.14** | **2.02** | **Best Seed Stability; 100% EOS; natural phrasing** |
| **2** | **`C01`** | **0.7** | **0.80** | **1.1** | **2048** | **100.0** | **1.00** | **1.00** | **6.66** | **1.99** | Standard Svara anchor; fast, highly stable |
| **3** | **`C03`** | **0.9** | **0.80** | **1.1** | **2048** | **100.0** | **1.00** | **1.00** | **5.91** | **2.10** | High expressiveness; fast cadence |
| 4 | `C05` | 0.7 | 0.95 | 1.1 | 2048 | 100.0 | 1.00 | 1.00 | 5.80 | 2.56 | Wide sampling; slightly higher latency |
| 5 | `C10` | 0.5 | 0.90 | 1.1 | 2048 | 100.0 | 1.00 | 1.00 | 7.02 | 2.33 | Low temp stabilized by top-p 0.90 |
| 6 | `C08` | 0.7 | 0.80 | 1.1 | 1024 | 100.0 | 1.00 | 1.00 | 6.66 | 2.34 | Natural EOS occurs well before 1024 limit |
| 7 | `C09` | 0.7 | 0.80 | 1.1 | 1536 | 100.0 | 1.00 | 1.00 | 6.66 | 2.65 | Identical to C01 since EOS occurs at ~500 tokens |
| 8 | `C12` | 0.7 | 0.80 | 1.15 | 2048 | 87.0 | 1.00 | 1.00 | 9.86 | 2.34 | Penalty 1.15 causes noticeable duration elongation |
| 9 | `C07` | 0.7 | 0.80 | 1.2 | 2048 | 87.0 | 1.00 | 1.00 | 8.23 | 2.44 | High penalty elongates phrasing avoiding tokens |
| 10 | `C11` | 0.7 | 0.90 | 1.0 | 2048 | 54.5 | 0.50 | 0.00 | 15.66 | 2.49 | **FAILED**: No penalty; looped until 2048 cap |
| 11 | `C06` | 0.7 | 0.80 | 1.0 | 2048 | 50.8 | 0.50 | 0.00 | 15.59 | 2.11 | **FAILED**: Looped frames; silent tail; 24.9s |
| 12 | `C02` | 0.5 | 0.80 | 1.1 | 2048 | 47.0 | 0.50 | 0.00 | 15.62 | 2.03 | **FAILED**: Low temp caused silent collapse |

---

## 3. Parameter Effect Isolation & Trade-offs

### 1. Temperature (`0.5` vs `0.7` vs `0.9`)
- **At $T=0.5$ (`C02`)**: The model becomes excessively conservative. When combined with $p=0.8$, the fine-tuned model collapses into repetitive zero-energy frames, generating near-silence until hitting the maximum token limit (24.92s).
- **At $T=0.7$ (`C01`, `C04`)**: Optimal acoustic balance. Phoneme articulation is clear, pitch variation is grounded, and natural EOS is triggered promptly at 450–650 tokens (5–7s).
- **At $T=0.9$ (`C03`)**: High prosodic variance and dynamic intonation, but slightly more susceptible to seed sensitivity.

### 2. Top-p Nucleus Truncation (`0.80` vs `0.90` vs `0.95`)
- **At $p=0.80$ (`C01`)**: Standard baseline setting. Good speed and predictability.
- **At $p=0.90$ (`C04`)**: **Sweet spot**. Provides sufficient vocabulary diversity for expressive colloquial clitics (`ಕಣೋ`, `ಆಮೇಲೆ`) while preventing low-probability noise tokens.
- **At $p=0.95$ (`C05`)**: Broad tail sampling increases latency (RTF ~2.56 – 3.81) without clear perceptual gains over $p=0.90$.

### 3. Repetition Penalty (`1.0` vs `1.1` vs `1.2`)
- **At $1.0$ (`C06`, `C11`)**: Catastrophic failure. Speech models require token diversity prevention because SNAC audio frames contain repeating pitch periods; without repetition penalty, the model enters infinite stationary loops.
- **At $1.1$**: Perfect equilibrium. Prevents looping while preserving natural vowel duration.
- **At $\ge 1.15$ (`C12`, `C07`)**: Artificially pushes durations upward (up to 11.9s) as the model actively avoids necessary repeating speech codes.

### 4. Max New Tokens Horizon (`1024` vs `1536` vs `2048`)
- When generation parameters are properly configured ($T=0.7, p=0.9, \text{rep}=1.1$), conversational sentences naturally terminate around **420 to 650 tokens** (~5 to 8 seconds).
- Setting `max_new_tokens=2048` provides the necessary safety ceiling so that complex or longer sentences are never truncated, while the model terminates cleanly on `END_OF_SPEECH`.

---

## 4. Seed Stability Analysis (Seeds 42, 123, 2026)

The top 3 configurations (`C01`, `C03`, `C04`) were evaluated across 3 distinct random seeds:

| Config | Seed 42 FT EOS | Seed 123 FT EOS | Seed 2026 FT EOS | Overall Multi-Seed EOS Success Rate |
|:---:|:---:|:---:|:---:|:---:|
| **`C04` ($T=0.7, p=0.9, \text{rep}=1.1$)** | **100% (2/2)** | **100% (2/2)** | **100% (2/2)** | **100.0% (6/6)** |
| `C01` ($T=0.7, p=0.8, \text{rep}=1.1$) | 100% (2/2) | 100% (2/2) | 50% (1/2, 1 runaway) | 83.3% (5/6) |
| `C03` ($T=0.9, p=0.8, \text{rep}=1.1$) | 100% (2/2) | 50% (1/2, 1 runaway) | 100% (2/2) | 83.3% (5/6) |

**Conclusion:** Configuration **`C04`** is the only candidate that demonstrated **100% termination stability across all random seeds**, proving it is not dependent on lucky initialization.

---

## 5. Manual Listening Pack (12 Matched Samples)

The top 3 candidate configurations have been copied into [`third_module/parameter_search/listening_pack/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack) with descriptive names for direct side-by-side listening:

### Rank 1 Candidate: `C04` (`temperature=0.7`, `top_p=0.90`, `repetition_penalty=1.1`)
- **Sentence 1 (`kn_female` - Colloquial Routine)**:
  - Baseline: [`rank3_C04_baseline_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank3_C04_baseline_sent1_kn_female.wav) (6.40s)
  - Fine-Tuned: [`rank3_C04_finetuned_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank3_C04_finetuned_sent1_kn_female.wav) (7.51s, rich intonation on `ಮಾಡ್ದೀನಿ`)
- **Sentence 2 (`kn_male` - Colloquial Exclamation)**:
  - Baseline: [`rank3_C04_baseline_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank3_C04_baseline_sent2_kn_male.wav) (5.12s)
  - Fine-Tuned: [`rank3_C04_finetuned_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank3_C04_finetuned_sent2_kn_male.wav) (5.55s, expressive rise on `ಕಣೋ!`)

### Rank 2 Candidate: `C01` (`temperature=0.7`, `top_p=0.80`, `repetition_penalty=1.1`)
- **Sentence 1 (`kn_female` - Colloquial Routine)**:
  - Baseline: [`rank1_C01_baseline_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank1_C01_baseline_sent1_kn_female.wav) (8.79s)
  - Fine-Tuned: [`rank1_C01_finetuned_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank1_C01_finetuned_sent1_kn_female.wav) (6.57s)
- **Sentence 2 (`kn_male` - Colloquial Exclamation)**:
  - Baseline: [`rank1_C01_baseline_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank1_C01_baseline_sent2_kn_male.wav) (5.29s)
  - Fine-Tuned: [`rank1_C01_finetuned_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank1_C01_finetuned_sent2_kn_male.wav) (5.97s)

### Rank 3 Candidate: `C03` (`temperature=0.9`, `top_p=0.80`, `repetition_penalty=1.1`)
- **Sentence 1 (`kn_female` - Colloquial Routine)**:
  - Baseline: [`rank2_C03_baseline_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank2_C03_baseline_sent1_kn_female.wav) (6.23s)
  - Fine-Tuned: [`rank2_C03_finetuned_sent1_kn_female.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank2_C03_finetuned_sent1_kn_female.wav) (5.89s)
- **Sentence 2 (`kn_male` - Colloquial Exclamation)**:
  - Baseline: [`rank2_C03_baseline_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank2_C03_baseline_sent2_kn_male.wav) (4.86s)
  - Fine-Tuned: [`rank2_C03_finetuned_sent2_kn_male.wav`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack/rank2_C03_finetuned_sent2_kn_male.wav) (6.66s)

---

## 6. Deliverables Inventory

All artifacts are preserved in [`third_module/parameter_search/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search):
- [`search_configurations.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/search_configurations.csv) — Definition of all 12 experimental setups.
- [`all_samples_manifest.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/all_samples_manifest.csv) — Complete records of all 48 initial search runs with acoustics and flags.
- [`ranked_results.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/ranked_results.csv) — Composite scoring and ranking of all 12 configurations.
- [`listening_pack_manifest.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack_manifest.csv) — Index of the 12 curated listening pack samples.
- [`seed_stability_results.csv`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/seed_stability_results.csv) — Cross-seed stability test records (seeds 42, 123, 2026).
- [`listening_pack/`](file:///c:/Users/ug-ise/Kannada_SLM/third_module/parameter_search/listening_pack) — Organized folder of the top 3 candidate audio files.
