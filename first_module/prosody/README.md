# Prosody Module — Accent (Dialect) + Emotion Detection

## What this is

Two independent classical ML classifiers (SVM on hand-engineered
prosodic features), not a deep model — deliberate, given ~45-100
total files spread across 5-6 dialects x 5 emotions. That's roughly
15-20 samples per class, nowhere near enough to train a neural
network without severe overfitting, but workable for a
feature-engineered classifier, which is also what the closest
published precedent (Telugu/Tamil emotional speech, global/local
prosodic features) used at a similar data scale.

## Files

| File | Role |
|---|---|
| `features.py` | Extracts pitch, energy, speaking-rate, spectral shape, and MFCC statistics from a whole utterance. |
| `dataset.py` | Loads your recordings, parsing the exact filename convention you're already using: `speaker_dialect_sentencecode_emotion.mp3`. Skips corrupted files (like the 3 you hit earlier) without killing the whole load. |
| `train.py` | Trains the emotion and dialect classifiers **separately** (not jointly — see below), using **GroupKFold cross-validation grouped by speaker**. |
| `infer.py` | `ProsodyDetector` — loads the trained models for use in the live pipeline. Also has `MockProsodyDetector` for testing the pipeline before real models exist. |
| `test_synthetic_plumbing.py` | Proves the whole chain runs correctly using synthetic data — **not** an accuracy test, a code-correctness test. |
| `../prosody_worker.py` | The live pipeline component — accumulates a full utterance (speech-start to speech-end) and classifies it once, rather than per small window like SraVaani. |

## Two important design decisions, and why

**Why two separate classifiers instead of one joint model.** A joint
label space (say 6 dialects x 5 emotions = 30 classes) would leave
only ~3 samples per class at 100 files — unworkable. Two independent
problems, roughly 5-6 classes each, are still small but far more
tractable.

**Why GroupKFold grouped by speaker, not plain k-fold.** Several of
your recordings share the same speaker. Without grouping, a
classifier could quietly learn to recognize *whose voice it already
heard* rather than genuine dialect or emotion characteristics, and
report artificially high accuracy that means nothing on a new
speaker. `train.py` will refuse to report a real CV score at all if
there are fewer than 2 speakers total, since grouped CV is
meaningless below that.

## Running it once you have more data

```bash
cd prosody
pip install librosa scikit-learn soundfile joblib
python3 train.py /path/to/your/recordings/folder
```

This prints a classification report and confusion matrix for each
task, then saves `emotion_model.joblib`, `dialect_model.joblib`, their
label encoders, and `feature_names.json`.

## What's proven here vs. what still needs your real data

- **Proven, right now:** every piece of code runs correctly — filename
  parsing, feature extraction, grouped cross-validation, model
  save/load, and live-pipeline integration. Validated end-to-end with
  synthetic audio in `test_synthetic_plumbing.py`.
- **Not proven, and can't be from this environment:** real accuracy on
  actual Kannada dialects and emotions. The synthetic test's ~70-90%
  numbers are meaningless for real speech, they only show the code
  path works. The moment you run `train.py` on your real 45 (soon
  ~100) files, that's your first honest accuracy read.

## Two things worth planning for as your dataset grows

1. **Re-run `train.py` after every meaningful batch of new
   recordings.** With this little data, adding even 5-10 files per
   class can shift the numbers a lot — treat early accuracy reports as
   noisy, not final.
2. **Once you're past ~300-500 files, revisit the "global statistics"
   choice** in `features.py` — a sequence model over per-frame
   features (the "local prosodic features" approach from the
   literature) tends to outperform global summaries once there's
   enough data to support it, but isn't worth the complexity yet.