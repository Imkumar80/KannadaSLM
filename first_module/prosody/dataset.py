"""
Loads the dialect/emotion recordings using the exact filename
convention already in use for data collection:

    {speaker}_{dialect}_{sentence_code}_{emotion}.{mp3|wav}

e.g. rahul_gulbarga_020304_fear.mp3, siddu_gulbarga_01_normal.mp3

`speaker` is tracked and returned as a group label so training can use
GroupKFold (see train.py) — this matters because several recordings
share the same speaker/dialect pairing, and without grouping, a model
could "cheat" by learning to recognize individual voices rather than
genuine dialect or emotion characteristics, and look falsely accurate.
"""

import os
import re
import logging
import numpy as np
import librosa

from features import extract_features, SR

logger = logging.getLogger("prosody.dataset")

FILENAME_RE = re.compile(
    r"^(?P<speaker>[^_]+)_(?P<dialect>[^_]+)_(?P<sentence_code>[^_]+)_(?P<emotion>[A-Za-z]+)\.(mp3|wav|m4a)$",
    re.IGNORECASE,
)


def parse_filename(filename: str) -> dict:
    m = FILENAME_RE.match(os.path.basename(filename))
    if not m:
        return None
    d = m.groupdict()
    d["dialect"] = d["dialect"].lower()
    d["emotion"] = d["emotion"].lower()
    return d


def load_dataset(folder: str):
    """
    Returns (X, y_emotion, y_dialect, groups, feature_names, skipped)
      X            : (n_samples, n_features) float array
      y_emotion    : (n_samples,) string labels
      y_dialect    : (n_samples,) string labels
      groups       : (n_samples,) speaker id, for GroupKFold
      feature_names: ordered list matching X's columns
      skipped      : list of (filename, reason) for files that couldn't be used
    """
    names = None
    rows, y_emotion, y_dialect, groups, skipped = [], [], [], [], []

    files = sorted(
        f for f in os.listdir(folder) if f.lower().endswith((".mp3", ".wav", ".m4a"))
    )
    for fname in files:
        meta = parse_filename(fname)
        if meta is None:
            skipped.append((fname, "filename did not match expected pattern"))
            continue

        path = os.path.join(folder, fname)
        try:
            audio, sr = librosa.load(path, sr=SR, mono=True)
        except Exception as e:  # noqa: BLE001 — matches the corrupted-header
            # failures already seen in real data collection; skip and keep going
            # rather than letting one bad file kill the whole load.
            skipped.append((fname, f"failed to decode: {e}"))
            logger.warning("Skipping %s — failed to decode (%s)", fname, e)
            continue

        if audio.size < SR * 0.2:
            skipped.append((fname, "clip shorter than 0.2s after decoding"))
            continue

        feats = extract_features(audio, SR)
        if names is None:
            names = sorted(feats.keys())
        rows.append([feats[n] for n in names])
        y_emotion.append(meta["emotion"])
        y_dialect.append(meta["dialect"])
        groups.append(meta["speaker"])

    X = np.array(rows, dtype=np.float32) if rows else np.empty((0, 0))
    return X, np.array(y_emotion), np.array(y_dialect), np.array(groups), names, skipped
