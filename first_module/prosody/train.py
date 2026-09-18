"""
Trains two independent classifiers — emotion and dialect — on the
prosodic features extracted in features.py.

Two independent classifiers rather than one joint (dialect x emotion)
classifier on purpose: with ~100 files total, a joint label space
(e.g. 6 dialects x 5 emotions = 30 classes) would leave only ~3
samples per class, which is unworkable. Two independent 5-class and
5/6-class problems are still small, but far more tractable.

GroupKFold, grouped by speaker, is used instead of plain k-fold so the
reported accuracy reflects generalization to a NEW speaker's voice,
not the model learning to recognize which of the ~5-10 speakers it
already heard. This is the single most important methodological
safeguard at this dataset size — skipping it would produce numbers
that look good and mean very little.

Usage:
    python3 train.py /path/to/your/recordings/folder
"""

import sys
import json
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix

from dataset import load_dataset


def train_one_task(X, y_raw, groups, task_name: str, n_splits: int):
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True)),
    ])

    n_groups = len(set(groups))
    splits = min(n_splits, n_groups)
    if splits < 2:
        print(f"[{task_name}] Only {n_groups} unique speaker(s) in the data — "
              f"can't do grouped cross-validation yet (need at least 2 speakers "
              f"per class ideally). Training on all data with no held-out "
              f"evaluation for now; add more speakers before trusting any accuracy number.")
        pipeline.fit(X, y)
        return pipeline, le, None

    gkf = GroupKFold(n_splits=splits)
    y_pred = cross_val_predict(pipeline, X, y, groups=groups, cv=gkf)

    print(f"\n=== {task_name.upper()} — {splits}-fold grouped-by-speaker CV ===")
    print(classification_report(y, y_pred, target_names=le.classes_, zero_division=0))
    print("Confusion matrix (rows=true, cols=predicted):")
    print("classes:", list(le.classes_))
    print(confusion_matrix(y, y_pred))

    # Final model fit on ALL data, for actual deployment — the CV above is
    # purely to report honest accuracy, this refit uses every sample.
    pipeline.fit(X, y)
    return pipeline, le, y_pred


def main(data_folder: str):
    X, y_emotion, y_dialect, groups, feature_names, skipped = load_dataset(data_folder)

    print(f"Loaded {len(y_emotion)} usable files from '{data_folder}'.")
    print(f"Dialects present: {sorted(set(y_dialect))}")
    print(f"Emotions present: {sorted(set(y_emotion))}")
    print(f"Unique speakers:  {sorted(set(groups))}")
    if skipped:
        print(f"\nSkipped {len(skipped)} file(s):")
        for fname, reason in skipped:
            print(f"  - {fname}: {reason}")

    if len(y_emotion) < 4:
        print("\nNot enough usable files to train anything meaningful yet. Stopping.")
        return

    emotion_model, emotion_le, _ = train_one_task(X, y_emotion, groups, "emotion", n_splits=5)
    dialect_model, dialect_le, _ = train_one_task(X, y_dialect, groups, "dialect", n_splits=5)

    joblib.dump(emotion_model, "emotion_model.joblib")
    joblib.dump(dialect_model, "dialect_model.joblib")
    joblib.dump(emotion_le, "emotion_label_encoder.joblib")
    joblib.dump(dialect_le, "dialect_label_encoder.joblib")
    with open("feature_names.json", "w") as f:
        json.dump(feature_names, f)

    print("\nSaved: emotion_model.joblib, dialect_model.joblib, "
          "emotion_label_encoder.joblib, dialect_label_encoder.joblib, feature_names.json")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 train.py /path/to/recordings/folder")
        sys.exit(1)
    main(sys.argv[1])
