"""
This is a CODE-CORRECTNESS test, not an accuracy demonstration.

It generates synthetic .mp3-named-convention audio with systematically
varied acoustic parameters (different pitch ranges per "emotion",
different spectral tilt per "dialect") so dataset.py, features.py,
train.py, and infer.py can all be exercised end-to-end without needing
Kowshik's real recordings, which don't exist in this sandbox.

Any accuracy number this prints is meaningless for real speech — it
only proves the plumbing (filename parsing, feature extraction shapes,
GroupKFold training, model saving/loading, inference) works, not that
the approach will work on real Kannada dialect/emotion recordings.
"""

import os
import shutil
import numpy as np
import soundfile as sf

from dataset import load_dataset
from train import train_one_task
import joblib
import json
from infer import ProsodyDetector

SR = 16000
TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_synthetic_test_data")

EMOTIONS = ["normal", "happy", "sad", "angry", "fear"]
DIALECTS = ["gulbarga", "chitradurga", "bijapur"]
SPEAKERS_PER_DIALECT = 3  # gives GroupKFold something real to split on

# Deliberately different synthetic acoustic signatures per class so the
# classifiers have *something* separable to find — not meant to resemble
# real speech acoustics, purely to prove the code path works.
EMOTION_PITCH_HZ = {"normal": 150, "happy": 220, "sad": 110, "angry": 260, "fear": 200}
DIALECT_FORMANT_SHIFT = {"gulbarga": 1.0, "chitradurga": 1.15, "bijapur": 0.88}


def synth_clip(emotion: str, dialect: str, speaker_seed: int, duration_s=1.5) -> np.ndarray:
    rng = np.random.default_rng(speaker_seed)
    t = np.arange(int(SR * duration_s)) / SR
    base_f0 = EMOTION_PITCH_HZ[emotion] * (1 + rng.normal(0, 0.05))
    shift = DIALECT_FORMANT_SHIFT[dialect]
    sig = (
        np.sin(2 * np.pi * base_f0 * t)
        + 0.5 * np.sin(2 * np.pi * base_f0 * 2 * shift * t)
        + 0.25 * np.sin(2 * np.pi * base_f0 * 3.3 * shift * t)
    )
    sig += rng.normal(0, 0.05, sig.shape)  # a little noise so features aren't degenerate
    sig = sig / np.max(np.abs(sig)) * 0.8
    return sig.astype(np.float32)


def build_synthetic_dataset():
    if os.path.exists(TMP_DIR):
        shutil.rmtree(TMP_DIR)
    os.makedirs(TMP_DIR)

    n_files = 0
    for dialect in DIALECTS:
        for spk_i in range(SPEAKERS_PER_DIALECT):
            speaker = f"spk{dialect[:3]}{spk_i}"
            for emotion in EMOTIONS:
                audio = synth_clip(emotion, dialect, speaker_seed=hash((dialect, spk_i, emotion)) % (2**31))
                fname = f"{speaker}_{dialect}_01_{emotion}.wav"
                sf.write(os.path.join(TMP_DIR, fname), audio, SR)
                n_files += 1
    return n_files


def run():
    n = build_synthetic_dataset()
    print(f"Generated {n} synthetic labeled clips across {len(DIALECTS)} dialects "
          f"x {len(EMOTIONS)} emotions x {SPEAKERS_PER_DIALECT} speakers/dialect.\n")

    X, y_emotion, y_dialect, groups, feature_names, skipped = load_dataset(TMP_DIR)
    print(f"dataset.py loaded {X.shape[0]} files, {X.shape[1]} features each.")
    assert X.shape[0] == n, "dataset loader dropped files it shouldn't have"
    assert len(skipped) == 0, f"unexpected skips: {skipped}"
    print("Filename parsing + feature extraction: OK\n")

    emotion_model, emotion_le, emo_pred = train_one_task(X, y_emotion, groups, "emotion", n_splits=3)
    dialect_model, dialect_le, dia_pred = train_one_task(X, y_dialect, groups, "dialect", n_splits=3)
    print("\nGroupKFold training pipeline: OK (ran without error, produced predictions)")

    # Save + reload through the same files infer.py expects, to prove the
    # save/load path (not just the in-memory objects) actually works.
    joblib.dump(emotion_model, os.path.join(TMP_DIR, "emotion_model.joblib"))
    joblib.dump(dialect_model, os.path.join(TMP_DIR, "dialect_model.joblib"))
    joblib.dump(emotion_le, os.path.join(TMP_DIR, "emotion_label_encoder.joblib"))
    joblib.dump(dialect_le, os.path.join(TMP_DIR, "dialect_label_encoder.joblib"))
    with open(os.path.join(TMP_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f)

    detector = ProsodyDetector(model_dir=TMP_DIR)
    detector.load()
    test_audio = synth_clip("angry", "bijapur", speaker_seed=999)
    result = detector.predict(test_audio, sr=SR)
    print(f"\ninfer.py ProsodyDetector.predict() on a fresh synthetic 'angry/bijapur' "
          f"clip returned: {result}")
    assert set(result.keys()) == {"emotion", "emotion_confidence", "dialect", "dialect_confidence"}
    print("\nAll plumbing checks passed: dataset loading, filename parsing, feature "
          "extraction, GroupKFold training, model save/load, and inference all work "
          "end-to-end. This says nothing about real-world accuracy — that can only be "
          "measured once real recordings replace this synthetic stand-in data.")

    shutil.rmtree(TMP_DIR)


if __name__ == "__main__":
    run()
