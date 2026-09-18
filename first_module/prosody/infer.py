"""
Loads the trained emotion + dialect models and exposes one call:
predict(audio) -> {"emotion": ..., "emotion_confidence": ...,
                    "dialect": ..., "dialect_confidence": ...}

This is the class prosody_worker.py calls — kept separate from
training so the live pipeline only ever needs joblib + sklearn +
librosa at inference time, not the training/CV machinery.
"""

import os
import joblib
import numpy as np

from features import extract_features, SR

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))


class MockProsodyDetector:
    """
    Stand-in for ProsodyDetector, used purely to test the surrounding
    pipeline (accumulation, gating, timing) before real trained models
    exist. Returns a fixed-but-plausible-shaped result rather than
    actually analyzing the audio.
    """

    def __init__(self):
        self._loaded = False

    def load(self):
        self._loaded = True

    def predict(self, audio: np.ndarray, sr: int = SR) -> dict:
        if not self._loaded:
            raise RuntimeError("Call load() before predict().")
        energy = float(np.mean(np.abs(audio.astype(np.float32))))
        # deterministic-but-fake pick, just so repeated runs are reproducible
        emotions = ["normal", "happy", "sad", "angry", "fear"]
        dialects = ["gulbarga", "chitradurga", "bijapur"]
        idx = int(energy) % len(emotions)
        return {
            "emotion": emotions[idx],
            "emotion_confidence": 0.0,  # 0.0 flags "not a real prediction" on purpose
            "dialect": dialects[idx % len(dialects)],
            "dialect_confidence": 0.0,
        }


class ProsodyDetector:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir = model_dir
        self._loaded = False

    def load(self):
        self.emotion_model = joblib.load(os.path.join(self.model_dir, "emotion_model.joblib"))
        self.dialect_model = joblib.load(os.path.join(self.model_dir, "dialect_model.joblib"))
        self.emotion_le = joblib.load(os.path.join(self.model_dir, "emotion_label_encoder.joblib"))
        self.dialect_le = joblib.load(os.path.join(self.model_dir, "dialect_label_encoder.joblib"))
        import json
        with open(os.path.join(self.model_dir, "feature_names.json")) as f:
            self.feature_names = json.load(f)
        self._loaded = True

    def predict(self, audio: np.ndarray, sr: int = SR) -> dict:
        if not self._loaded:
            raise RuntimeError("Call load() before predict().")
        feats = extract_features(audio, sr)
        x = np.array([[feats[n] for n in self.feature_names]], dtype=np.float32)

        emo_probs = self.emotion_model.predict_proba(x)[0]
        dia_probs = self.dialect_model.predict_proba(x)[0]
        emo_idx = int(np.argmax(emo_probs))
        dia_idx = int(np.argmax(dia_probs))

        return {
            "emotion": self.emotion_le.inverse_transform([emo_idx])[0],
            "emotion_confidence": float(emo_probs[emo_idx]),
            "dialect": self.dialect_le.inverse_transform([dia_idx])[0],
            "dialect_confidence": float(dia_probs[dia_idx]),
        }
