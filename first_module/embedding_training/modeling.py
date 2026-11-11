"""Trainable wrapper around the verified SraVaani-1.0 TorchScript artifacts."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
from torch import Tensor


def _load_local_package(model_dir: Path) -> ModuleType:
    package_name = "sravaani_embedding_training"
    if package_name not in sys.modules:
        package = type(sys)(package_name)
        package.__path__ = [str(model_dir)]
        sys.modules[package_name] = package
    for module_name in (
        "configuration_sravaani",
        "modeling_sravaani",
        "processing_sravaani",
    ):
        full_name = f"{package_name}.{module_name}"
        if full_name not in sys.modules:
            path = model_dir / f"{module_name}.py"
            spec = importlib.util.spec_from_file_location(full_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load SraVaani module: {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full_name] = module
            spec.loader.exec_module(module)
    return sys.modules[f"{package_name}.modeling_sravaani"]


@dataclass
class TrainableSraVaani:
    model_dir: Path
    device: torch.device
    combined_script: torch.jit.ScriptModule
    wrapper: torch.nn.Module
    encoder: torch.jit.ScriptModule
    decoder_joint: torch.jit.ScriptModule

    @property
    def embedding_dim(self) -> int:
        return int(self.wrapper.config.enc_d_model)

    @property
    def trainable_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.encoder.parameters() if p.requires_grad]


def load_trainable_sravaani(
    model_dir: Path, device: torch.device
) -> TrainableSraVaani:
    """Load exact SraVaani weights and expose direct autograd-enabled encoder calls."""
    model_dir = model_dir.resolve()
    required = (
        "config.json",
        "configuration_sravaani.py",
        "modeling_sravaani.py",
        "model-asr.fp16.ts",
        "preproc.pt",
        "tokenizer.model",
    )
    missing = [name for name in required if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete SraVaani checkpoint {model_dir}: {missing}")

    modeling = _load_local_package(model_dir)
    config_class = sys.modules[
        "sravaani_embedding_training.configuration_sravaani"
    ].SraVaaniTDTConfig
    config = config_class.from_pretrained(str(model_dir))
    wrapper = modeling.SraVaaniTDTModel(config).to(device)
    wrapper._artifacts_dir = str(model_dir)
    combined = torch.jit.load(
        str(model_dir / "model-asr.fp16.ts"), map_location=device
    )
    first_parameter = next(combined.parameters(), None)
    if first_parameter is None:
        raise RuntimeError("The SraVaani TorchScript model has no parameters.")
    if first_parameter.dtype != torch.float32:
        combined.float()
    combined.eval()
    wrapper.encoder = combined.encoder
    wrapper.decoder_joint = combined.decoder_joint
    wrapper._io_dtype = next(combined.parameters()).dtype

    preprocessing = torch.load(
        model_dir / "preproc.pt", map_location="cpu", weights_only=True
    )
    wrapper._p = preprocessing["params"]
    wrapper.register_buffer(
        "_window", preprocessing["window"].to(device), persistent=False
    )
    wrapper.register_buffer("_fb", preprocessing["fb"].to(device), persistent=False)
    wrapper._loaded = True

    encoder_parameters = list(wrapper.encoder.parameters())
    if not encoder_parameters:
        raise RuntimeError("The SraVaani TorchScript encoder exposes no parameters.")
    for parameter in encoder_parameters:
        parameter.requires_grad_(True)
    wrapper.encoder.eval()

    if int(config.enc_d_model) != 1024:
        raise RuntimeError(
            f"Unexpected SraVaani embedding dimension {config.enc_d_model}; expected 1024."
        )
    return TrainableSraVaani(
        model_dir=model_dir,
        device=device,
        combined_script=combined,
        wrapper=wrapper,
        encoder=wrapper.encoder,
        decoder_joint=wrapper.decoder_joint,
    )


def masked_mean_pool(
    encoder_output: Tensor, encoder_lengths: Tensor, embedding_dim: int
) -> Tensor:
    """Pool [batch, channels=1024, time] to the established 1024-d vector."""
    if encoder_output.ndim != 3:
        raise ValueError(f"Expected a rank-3 encoder output, got {encoder_output.shape}")
    if encoder_output.shape[1] != embedding_dim:
        raise ValueError(
            "SraVaani encoder channels do not match the baseline dimension: "
            f"shape={tuple(encoder_output.shape)}, expected={embedding_dim}"
        )
    steps = torch.arange(encoder_output.shape[2], device=encoder_output.device)
    mask = steps.unsqueeze(0) < encoder_lengths.to(encoder_output.device).unsqueeze(1)
    sequence = encoder_output.transpose(1, 2).float()
    pooled = (sequence * mask.unsqueeze(-1)).sum(dim=1)
    pooled = pooled / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return torch.nn.functional.normalize(pooled, p=2, dim=-1)


@torch.no_grad()
def encode_batch(
    model: TrainableSraVaani, waveforms: Tensor, waveform_lengths: Tensor
) -> Tensor:
    """Inference-only baseline/fine-tuned embedding using correct time pooling."""
    features, feature_lengths = model.wrapper.extract_features(
        waveforms, waveform_lengths
    )
    encoded, encoded_lengths = model.encoder(features, feature_lengths)
    return masked_mean_pool(encoded, encoded_lengths, model.embedding_dim)


def differentiable_encode_batch(
    model: TrainableSraVaani, waveforms: Tensor, waveform_lengths: Tensor
) -> Tensor:
    """Gradient-enabled counterpart; only the fixed acoustic frontend is no-grad."""
    features, feature_lengths = model.wrapper.extract_features(
        waveforms, waveform_lengths
    )
    encoded, encoded_lengths = model.encoder(features, feature_lengths)
    return masked_mean_pool(encoded, encoded_lengths, model.embedding_dim)
