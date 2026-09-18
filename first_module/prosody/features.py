"""
Prosodic feature extraction for the accent (dialect) and emotion
classifiers.

Feature choice is deliberately classical, not deep-learning-based:
with ~100 files split across 5-6 dialects x 5 emotions, that's roughly
15-20 samples per class. That is nowhere near enough to train a neural
network from scratch without severe overfitting, but it is a
reasonable amount for a feature-engineered classical classifier
(SVM / Random Forest), which is exactly the approach the closest
published precedent (global/local prosodic features on Telugu and
Tamil emotional speech) also used successfully at a similar data scale.

Global (whole-utterance) statistics are used here rather than raw
per-frame sequences, since a sequence model would need far more data
than currently exists to learn anything useful from. Local/framewise
modeling is a reasonable upgrade path once the dataset is
substantially larger — noted, not built now.
"""

import numpy as np
import librosa

SR = 16_000
N_MFCC = 13


def _safe_stats(x: np.ndarray) -> dict:
    """mean/std/min/max/range — robust to empty or all-NaN arrays (pyin can
    return NaN for unvoiced frames)."""
    x = x[~np.isnan(x)] if x.size else x
    if x.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "range": 0.0}
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "range": float(np.max(x) - np.min(x)),
    }


def extract_features(audio: np.ndarray, sr: int = SR) -> dict:
    """
    audio: mono float32 or int16 waveform.
    Returns a flat dict of named scalar features — kept as a dict
    (not a raw vector) so feature names survive into the trained
    model for later inspection/debugging.
    """
    if audio.dtype != np.float32 and audio.dtype != np.float64:
        audio = audio.astype(np.float32) / 32768.0

    feats = {}

    # --- Pitch (F0) — captures intonation pattern, a core cue for both
    # emotion (e.g. anger/fear raise pitch and its variability) and
    # dialect (regional intonation contours differ).
    f0, voiced_flag, _ = librosa.pyin(
        audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"), sr=sr
    )
    f0 = f0 if f0 is not None else np.array([])
    for k, v in _safe_stats(f0).items():
        feats[f"f0_{k}"] = v
    feats["voiced_ratio"] = float(np.mean(voiced_flag)) if voiced_flag is not None and voiced_flag.size else 0.0

    # --- Energy / loudness — a primary emotion-intensity cue.
    rms = librosa.feature.rms(y=audio)[0]
    for k, v in _safe_stats(rms).items():
        feats[f"rms_{k}"] = v

    # --- Speaking-rate proxy — zero-crossing rate correlates with
    # articulation rate and voice quality, both emotion- and dialect-relevant.
    zcr = librosa.feature.zero_crossing_rate(audio)[0]
    for k, v in _safe_stats(zcr).items():
        feats[f"zcr_{k}"] = v

    # --- Spectral shape — timbre cues relevant to both accent
    # (formant/resonance differences) and emotion (voice quality changes).
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
    for name, arr in [("centroid", centroid), ("rolloff", rolloff), ("bandwidth", bandwidth)]:
        for k, v in _safe_stats(arr).items():
            feats[f"spec_{name}_{k}"] = v

    # --- MFCCs — the standard timbral fingerprint, mean+std per
    # coefficient (global summary, per the note above).
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    for i in range(N_MFCC):
        feats[f"mfcc{i}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc{i}_std"] = float(np.std(mfcc[i]))

    feats["duration_s"] = float(len(audio) / sr)
    return feats


def feature_names() -> list:
    """Run once on a tiny dummy signal to get a stable, ordered feature list."""
    dummy = (np.random.default_rng(0).normal(0, 0.05, SR)).astype(np.float32)
    return sorted(extract_features(dummy, SR).keys())
