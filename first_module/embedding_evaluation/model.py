"""Strict inference-only SraVaani embedding extraction for evaluation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from first_module.embedding_training.modeling import load_trainable_sravaani

EXPECTED_DIMENSION = 1024
TARGET_SAMPLE_RATE = 16_000


def masked_mean_pool(
    encoded: torch.Tensor,
    encoded_lengths: torch.Tensor,
    embedding_dimension: int = EXPECTED_DIMENSION,
) -> torch.Tensor:
    if encoded.ndim != 3:
        raise ValueError(f"Expected rank-3 encoder output, got {tuple(encoded.shape)}.")
    if encoded.shape[1] == embedding_dimension:
        sequence = encoded.transpose(1, 2).float()
    elif encoded.shape[2] == embedding_dimension:
        sequence = encoded.float()
    else:
        raise ValueError(
            "Encoder output has no expected feature axis: "
            f"shape={tuple(encoded.shape)}, dimension={embedding_dimension}."
        )
    lengths = encoded_lengths.to(sequence.device, dtype=torch.long)
    if (
        lengths.ndim != 1
        or len(lengths) != sequence.shape[0]
        or torch.any(lengths <= 0)
        or torch.any(lengths > sequence.shape[1])
    ):
        raise ValueError(f"Invalid encoder sequence lengths: {lengths.tolist()}.")
    steps = torch.arange(sequence.shape[1], device=sequence.device).unsqueeze(0)
    mask = steps < lengths.unsqueeze(1)
    pooled = (sequence * mask.unsqueeze(-1)).sum(dim=1)
    return pooled / lengths.unsqueeze(1).to(pooled.dtype)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(model_dir: Path) -> dict[str, Any]:
    model_dir = model_dir.resolve()
    required = ("model-asr.fp16.ts", "preproc.pt", "config.json", "model_meta.json")
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete SraVaani checkpoint {model_dir}: {missing}")
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "sravaani_tdt":
        raise RuntimeError(f"Not a SraVaani TDT checkpoint: {model_dir}")
    dimension = int(config.get("enc_d_model", 0))
    if dimension != EXPECTED_DIMENSION:
        raise RuntimeError(
            f"Checkpoint encoder dimension is {dimension}; expected {EXPECTED_DIMENSION}."
        )
    return {
        "model_dir": str(model_dir),
        "architecture": config.get("architectures", ["unknown"])[0],
        "model_type": config["model_type"],
        "sample_rate": int(config.get("sample_rate", 0)),
        "embedding_dimension": dimension,
        "model_sha256": sha256_file(model_dir / "model-asr.fp16.ts"),
        "preprocessor_sha256": sha256_file(model_dir / "preproc.pt"),
        "config_sha256": sha256_file(model_dir / "config.json"),
    }


def read_audio(path: Path, target_sample_rate: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation audio not found: {path}")
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Evaluation audio is empty or non-finite: {path}")
    mono = audio.mean(axis=1)
    if sample_rate <= 0:
        raise ValueError(f"Invalid source sample rate {sample_rate}: {path}")
    if sample_rate != target_sample_rate:
        divisor = int(np.gcd(sample_rate, target_sample_rate))
        mono = resample_poly(
            mono,
            target_sample_rate // divisor,
            sample_rate // divisor,
        ).astype(np.float32)
    return np.asarray(mono, dtype=np.float32)


class SraVaaniEmbeddingEncoder:
    """Loads only the named local SraVaani checkpoint; no mock fallback exists."""

    def __init__(
        self,
        model_dir: Path,
        device: str | torch.device | None = None,
    ):
        self.model_dir = model_dir.resolve()
        self.identity = checkpoint_identity(self.model_dir)
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.model = load_trainable_sravaani(self.model_dir, self.device)
        if self.model.embedding_dim != EXPECTED_DIMENSION:
            raise RuntimeError(
                f"Loaded encoder dimension is {self.model.embedding_dim}; "
                f"expected {EXPECTED_DIMENSION}."
            )
        self.model.wrapper.eval()
        self.model.encoder.eval()

    @torch.inference_mode()
    def encode_batch(self, waveforms: list[np.ndarray]) -> tuple[np.ndarray, float]:
        if not waveforms:
            raise ValueError("Cannot encode an empty batch.")
        lengths_list = [int(waveform.size) for waveform in waveforms]
        if any(length <= 0 for length in lengths_list):
            raise ValueError("Every waveform must contain at least one sample.")
        padded = torch.zeros(
            (len(waveforms), max(lengths_list)),
            dtype=torch.float32,
            device=self.device,
        )
        for index, waveform in enumerate(waveforms):
            if (
                waveform.ndim != 1
                or not waveform.size
                or not np.isfinite(waveform).all()
                or np.max(np.abs(waveform)) > 1.0
            ):
                raise ValueError("Waveforms must be finite mono arrays.")
            padded[index, : waveform.size] = torch.from_numpy(
                np.asarray(waveform, dtype=np.float32)
            ).to(self.device)
        lengths = torch.tensor(lengths_list, dtype=torch.long, device=self.device)
        features, feature_lengths = self.model.wrapper.extract_features(padded, lengths)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        encoded, encoded_lengths = self.model.encoder(features, feature_lengths)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started) * 1000.0
        pooled = masked_mean_pool(encoded, encoded_lengths, self.model.embedding_dim)
        vectors = pooled.cpu().numpy().astype(np.float32)
        if vectors.shape != (len(waveforms), self.model.embedding_dim):
            raise RuntimeError(f"Invalid pooled embedding shape: {vectors.shape}")
        return vectors, latency_ms
