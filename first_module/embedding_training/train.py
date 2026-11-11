"""Fine-tune SraVaani embeddings against frozen multilingual text embeddings."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import random
import shutil
import stat
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

from .modeling import (
    TrainableSraVaani,
    differentiable_encode_batch,
    encode_batch,
    load_trainable_sravaani,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = Path(__file__).with_name("config.json")
logger = logging.getLogger("sravaani.embedding.train")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    for key in ("baseline_dir", "prepared_root"):
        config[key] = str((REPO_ROOT / config[key]).resolve())
    return config


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_manifest(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Prepared manifest not found: {path}")
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row.get("audio_filepath"), str) or not row.get("text"):
                raise ValueError(f"{path}:{line_number}: missing audio path or text")
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _audio_batch(
    examples: list[dict[str, Any]], data_root: Path, device: torch.device
) -> tuple[Tensor, Tensor]:
    waveforms: list[np.ndarray] = []
    for row in examples:
        path = data_root / row["audio_filepath"]
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        if sample_rate != 16_000 or audio.shape[1] != 1 or not np.isfinite(audio).all():
            raise ValueError(f"Prepared audio failed runtime validation: {path}")
        waveforms.append(audio[:, 0])
    lengths = torch.tensor([len(wave) for wave in waveforms], dtype=torch.long)
    padded = torch.zeros((len(waveforms), int(lengths.max())), dtype=torch.float32)
    for index, wave in enumerate(waveforms):
        padded[index, : len(wave)] = torch.from_numpy(wave)
    return padded.to(device), lengths.to(device)


def _resolve_run_directory(
    data_root: Path,
    run_id: str | None,
    resume_checkpoint: Path | None,
) -> tuple[str, Path, bool]:
    if resume_checkpoint is None:
        resolved_run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
        return resolved_run_id, data_root / "runs" / resolved_run_id, False

    checkpoint_path = resume_checkpoint.resolve()
    run_dir = checkpoint_path.parent.parent
    expected_runs_dir = (data_root / "runs").resolve()
    if (
        checkpoint_path.parent.name != "checkpoints"
        or run_dir.parent != expected_runs_dir
        or not checkpoint_path.is_file()
    ):
        raise ValueError(
            "Resume checkpoint must be an existing file in "
            f"{expected_runs_dir}\\<run-id>\\checkpoints."
        )
    if run_id is not None and run_id != run_dir.name:
        raise ValueError(
            f"Resume checkpoint belongs to run {run_dir.name!r}, not {run_id!r}."
        )
    if not (run_dir / "config.json").is_file():
        raise FileNotFoundError(f"Run configuration not found: {run_dir / 'config.json'}")
    return run_dir.name, run_dir, True


def _check_dataset_revision(configured_revision: str, observed_revision: str) -> None:
    if observed_revision == "local-unverified":
        return
    if configured_revision != observed_revision:
        raise RuntimeError(
            "Prepared dataset revision differs from the pinned configuration: "
            f"configured={configured_revision}, observed={observed_revision}"
        )


def _batches(
    rows: list[dict[str, Any]], batch_size: int, seed: int | None
) -> list[list[dict[str, Any]]]:
    if batch_size < 2:
        raise ValueError("Contrastive batches require a batch size of at least two.")
    ordered = sorted(rows, key=lambda row: float(row["duration"]))
    batches = [
        ordered[start : start + batch_size]
        for start in range(0, len(ordered), batch_size)
    ]
    if len(batches) > 1 and len(batches[-1]) == 1:
        combined = batches[-2] + batches[-1]
        if len(combined) < 4:
            batches[-2:] = [combined]
        else:
            midpoint = len(combined) // 2
            batches[-2:] = [combined[:midpoint], combined[midpoint:]]
    if seed is not None:
        random.Random(seed).shuffle(batches)
    return batches


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


class FrozenTextTeacher:
    def __init__(
        self,
        model_name: str,
        device: torch.device,
        max_length: int,
        precision: str,
        revision: str | None = None,
        text_prefix: str = "query: ",
    ) -> None:
        self.device = device
        self.max_length = max_length
        self.precision = precision
        self.text_prefix = text_prefix
        cache_dir = str(REPO_ROOT / ".hf_cache")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, revision=revision
        )
        self.model = AutoModel.from_pretrained(
            model_name, cache_dir=cache_dir, revision=revision
        ).to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.revision = getattr(self.model.config, "_commit_hash", None)
        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size != 1024:
            raise RuntimeError(
                f"Text teacher dimension is {hidden_size}, expected 1024 to match SraVaani."
            )

    @torch.no_grad()
    def encode(self, texts: list[str]) -> Tensor:
        inputs = self.tokenizer(
            [self.text_prefix + text for text in texts],
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with _autocast(self.device, self.precision):
            output = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(output.dtype)
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled.float(), p=2, dim=-1)


def _positive_pair_mask(
    rows: list[dict[str, Any]], device: torch.device
) -> Tensor:
    positives = torch.eye(len(rows), dtype=torch.bool, device=device)
    groups: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(("text", row["text"]), []).append(index)
        audio_hash = row.get("source_audio_sha256")
        if audio_hash:
            groups.setdefault(("audio", audio_hash), []).append(index)
    for indices in groups.values():
        if len(indices) > 1:
            index_tensor = torch.tensor(indices, dtype=torch.long, device=device)
            positives[index_tensor[:, None], index_tensor[None, :]] = True
    return positives


def _multi_positive_nll(logits: Tensor, positives: Tensor) -> Tensor:
    log_probabilities = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive_log_probabilities = torch.logsumexp(
        log_probabilities.masked_fill(~positives, -torch.inf), dim=1
    )
    return -positive_log_probabilities.mean()


def symmetric_info_nce(
    audio: Tensor,
    text: Tensor,
    temperature: float,
    positive_mask: Tensor | None = None,
) -> Tensor:
    if audio.shape != text.shape or audio.ndim != 2:
        raise ValueError(
            f"Audio/text embeddings must have identical rank-2 shapes: "
            f"{audio.shape} vs {text.shape}"
        )
    if audio.shape[0] < 2:
        raise ValueError("InfoNCE requires at least two paired examples per batch.")
    if positive_mask is None:
        positive_mask = torch.eye(
            audio.shape[0], dtype=torch.bool, device=audio.device
        )
    else:
        if positive_mask.shape != (audio.shape[0], audio.shape[0]):
            raise ValueError(
                f"Positive mask shape {positive_mask.shape} does not match batch size "
                f"{audio.shape[0]}."
            )
        positive_mask = positive_mask.to(device=audio.device, dtype=torch.bool)
    if not torch.equal(positive_mask, positive_mask.T):
        raise ValueError("The positive-pair mask must be symmetric.")
    if not bool(torch.diagonal(positive_mask).all().item()):
        raise ValueError("Every paired example must be positive with itself.")
    logits = audio.float() @ text.float().T / temperature
    return (
        _multi_positive_nll(logits, positive_mask)
        + _multi_positive_nll(logits.T, positive_mask.T)
    ) / 2


def validate(
    model: TrainableSraVaani,
    teacher: FrozenTextTeacher,
    rows: list[dict[str, Any]],
    data_root: Path,
    batch_size: int,
    precision: str,
    temperature: float,
) -> dict[str, float]:
    model.encoder.eval()
    audio_embeddings: list[Tensor] = []
    text_embeddings: list[Tensor] = []
    total_loss = 0.0
    examples = 0
    latency_values: list[float] = []
    for batch in _batches(rows, batch_size, seed=None):
        waveforms, waveform_lengths = _audio_batch(batch, data_root, model.device)
        texts = [row["text"] for row in batch]
        start = time.perf_counter()
        with _autocast(model.device, precision):
            audio_vectors = encode_batch(model, waveforms, waveform_lengths)
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)
        elapsed = (time.perf_counter() - start) * 1000.0 / len(batch)
        latency_values.extend([elapsed] * len(batch))
        text_vectors = teacher.encode(texts)
        if len(batch) > 1:
            total_loss += float(
                symmetric_info_nce(
                    audio_vectors,
                    text_vectors,
                    temperature,
                    _positive_pair_mask(batch, audio_vectors.device),
                ).item()
            ) * len(batch)
        examples += len(batch)
        audio_embeddings.append(audio_vectors.cpu())
        text_embeddings.append(text_vectors.cpu())

    audio = torch.cat(audio_embeddings, dim=0)
    text = torch.cat(text_embeddings, dim=0)
    similarities = audio @ text.T
    positives = _positive_pair_mask(rows, torch.device("cpu"))
    ranks_audio = similarities.argsort(dim=1, descending=True)
    ranks_text = similarities.T.argsort(dim=1, descending=True)
    result = {
        "examples": float(examples),
        "symmetric_info_nce": total_loss / max(examples, 1),
        "paired_cosine_mean": float((audio * text).sum(dim=1).mean()),
        "audio_to_text_recall_at_1": float(
            positives.gather(1, ranks_audio[:, :1]).any(dim=1).float().mean()
        ),
        "text_to_audio_recall_at_1": float(
            positives.T.gather(1, ranks_text[:, :1]).any(dim=1).float().mean()
        ),
        "audio_to_text_recall_at_5": float(
            positives.gather(1, ranks_audio[:, :5]).any(dim=1).float().mean()
        ),
        "text_to_audio_recall_at_5": float(
            positives.T.gather(1, ranks_text[:, :5]).any(dim=1).float().mean()
        ),
        "audio_latency_ms_per_sample_mean": float(np.mean(latency_values)),
        "audio_latency_ms_per_sample_p95": float(np.percentile(latency_values, 95)),
    }
    if model.device.type == "cuda":
        result["peak_cuda_memory_gb"] = (
            torch.cuda.max_memory_allocated(model.device) / 1024**3
        )
    return result


def _save_checkpoint(
    path: Path,
    model: TrainableSraVaani,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    next_batch_index: int,
    global_step: int,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "encoder_state": {
                name: value.detach().cpu()
                for name, value in model.encoder.state_dict().items()
            },
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "global_step": global_step,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "config": config,
        },
        temp_path,
    )
    os.replace(temp_path, path)


def _save_inference_model(
    model: TrainableSraVaani, run_dir: Path, baseline_dir: Path
) -> Path:
    destination = run_dir / "model"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite an existing model: {destination}")
    shutil.copytree(baseline_dir, destination)
    for path in destination.rglob("*"):
        if path.is_file():
            path.chmod(path.stat().st_mode | stat.S_IWRITE)
    target = destination / "model-asr.fp16.ts"
    temp = destination / "model-asr.fp16.ts.tmp"
    exported = model.combined_script.eval().half()
    torch.jit.save(exported, str(temp))
    os.replace(temp, target)
    reloaded = torch.jit.load(str(target), map_location=model.device).eval()
    if not hasattr(reloaded, "encoder") or not hasattr(reloaded, "decoder_joint"):
        raise RuntimeError("Exported TorchScript model lost the expected SraVaani submodules.")
    metadata = {
        "architecture": "SraVaaniTDTModel",
        "model_type": "sravaani_tdt",
        "embedding_dim": model.embedding_dim,
        "trainable_component": "SraVaani TorchScript encoder",
        "unchanged_components": ["decoder_joint", "processor", "preprocessor", "tokenizer"],
        "baseline_dir": str(baseline_dir),
        "objective": "duplicate_aware_symmetric_audio_text_info_nce",
        "model_sha256": _sha256_file(target),
    }
    (destination / "fine_tuning_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return destination


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(args: argparse.Namespace) -> Path:
    config = load_config()
    baseline_checkpoint = Path(config["baseline_dir"]) / "model-asr.fp16.ts"
    baseline_hash = _sha256_file(baseline_checkpoint)
    if baseline_hash.upper() != config["baseline_checkpoint_sha256"].upper():
        raise RuntimeError(
            "The immutable SraVaani baseline checkpoint hash differs from the "
            f"verified backup: {baseline_checkpoint}"
        )
    config["seed"] = args.seed if args.seed is not None else config["seed"]
    set_seeds(config["seed"])
    data_root = Path(config["prepared_root"])
    train_rows = _read_manifest(
        data_root / "train.jsonl", args.max_train_samples
    )
    validation_rows = _read_manifest(
        data_root / "validation.jsonl", args.max_validation_samples
    )
    if len(train_rows) < 2 or len(validation_rows) < 2:
        raise ValueError("Training and validation each require at least two rows.")
    stats_path = data_root / "dataset_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"Prepared dataset statistics not found: {stats_path}")
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    dataset_revision = stats.get("dataset", {}).get("revision", "local-unverified")
    _check_dataset_revision(config["dataset_revision"], dataset_revision)
    if args.max_train_samples is None and (
        stats["splits"]["train"]["audio_decoded"] != 313_221
        or stats["splits"]["valid"]["audio_decoded"] != 4_126
    ):
        raise RuntimeError("Refusing full training: prepared train/validation counts are incomplete.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Full SraVaani fine-tuning requires a CUDA GPU.")
    if config["mixed_precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured BF16 training is unsupported by this GPU.")
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if args.learning_rate is not None:
        config["learning_rate"] = args.learning_rate
    config["baseline_dir"] = str(Path(config["baseline_dir"]))
    config["baseline_checkpoint_sha256"] = baseline_hash
    config["prepared_root"] = str(data_root)
    config["max_train_samples"] = args.max_train_samples
    config["max_validation_samples"] = args.max_validation_samples

    run_id, run_dir, is_resuming = _resolve_run_directory(
        data_root, args.run_id, args.resume_checkpoint
    )
    if is_resuming:
        previous_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        resume_fields = (
            "seed",
            "batch_size",
            "epochs",
            "learning_rate",
            "prepared_root",
            "max_train_samples",
            "max_validation_samples",
            "baseline_checkpoint_sha256",
            "text_teacher",
            "text_teacher_revision",
        )
        changed = [
            field
            for field in resume_fields
            if previous_config.get(field) != config.get(field)
        ]
        previous_revision = (
            previous_config.get("dataset_revision") or dataset_revision
        )
        if previous_revision not in (None, "local-unverified", config["dataset_revision"]):
            changed.append("dataset_revision")
        if changed:
            raise ValueError(
                "Resume configuration differs from the original run for: "
                + ", ".join(changed)
            )
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    log_path = run_dir / "training.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
        force=True,
    )
    logger.info(
        "Starting %s: %d train / %d validation rows, GPU=%s, VRAM=%.1f GiB",
        run_id,
        len(train_rows),
        len(validation_rows),
        torch.cuda.get_device_name(device),
        torch.cuda.get_device_properties(device).total_memory / 1024**3,
    )
    teacher = FrozenTextTeacher(
        config["text_teacher"],
        device,
        config["text_max_length"],
        config["mixed_precision"],
        config.get("text_teacher_revision"),
        config.get("text_prefix", "query: "),
    )
    config["text_teacher_revision"] = teacher.revision
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    model = load_trainable_sravaani(Path(config["baseline_dir"]), device)
    if model.embedding_dim != config["embedding_dim"]:
        raise RuntimeError("Loaded SraVaani dimension differs from training configuration.")
    trainable = model.trainable_parameters
    logger.info(
        "Loaded %s with %d trainable tensors / %.2fM parameters; teacher=%s revision=%s",
        model.__class__.__name__,
        len(trainable),
        sum(p.numel() for p in trainable) / 1e6,
        config["text_teacher"],
        teacher.revision,
    )

    batch_size = int(config["batch_size"])
    batches_per_epoch = math.ceil(len(train_rows) / batch_size)
    total_steps = batches_per_epoch * int(config["epochs"])
    warmup_steps = max(1, int(total_steps * config["warmup_fraction"]))
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        foreach=False,
    )

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    start_epoch = 0
    start_batch = 0
    global_step = 0
    if args.resume_checkpoint:
        checkpoint = torch.load(
            args.resume_checkpoint, map_location="cpu", weights_only=False
        )
        model.encoder.load_state_dict(checkpoint["encoder_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["next_batch_index"])
        global_step = int(checkpoint["global_step"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        if checkpoint["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        random.setstate(checkpoint["python_rng_state"])
        logger.info(
            "Resuming from step %d, epoch %d batch %d",
            global_step,
            start_epoch,
            start_batch,
        )

    metrics_path = run_dir / "metrics.jsonl"
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats(device)
    start_time = time.perf_counter()
    for epoch in range(start_epoch, int(config["epochs"])):
        model.encoder.train()
        batches = _batches(
            train_rows,
            batch_size,
            seed=int(config["seed"]) + epoch,
        )
        first_batch = start_batch if epoch == start_epoch else 0
        for batch_index in range(first_batch, len(batches)):
            batch = batches[batch_index]
            if len(batch) < 2:
                raise RuntimeError(
                    "Training batch has fewer than two pairs; refusing an invalid contrastive update."
                )
            waveforms, waveform_lengths = _audio_batch(batch, data_root, device)
            text_vectors = teacher.encode([row["text"] for row in batch])
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config["mixed_precision"]):
                audio_vectors = differentiable_encode_batch(
                    model, waveforms, waveform_lengths
                )
                loss = symmetric_info_nce(
                    audio_vectors,
                    text_vectors,
                    float(config["temperature"]),
                    _positive_pair_mask(batch, audio_vectors.device),
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {global_step + 1}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, float(config["max_gradient_norm"])
            )
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step % 25 == 0 or global_step == 1:
                metric = {
                    "event": "train_step",
                    "epoch": epoch,
                    "batch_index": batch_index,
                    "global_step": global_step,
                    "batch_examples": len(batch),
                    "loss": float(loss.detach().item()),
                    "gradient_norm": float(grad_norm.detach().item()),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "elapsed_seconds": time.perf_counter() - start_time,
                    "cuda_peak_memory_gb": torch.cuda.max_memory_allocated(device)
                    / 1024**3,
                }
                with metrics_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(metric) + "\n")
                logger.info(
                    "epoch=%d step=%d/%d loss=%.5f grad=%.4f lr=%.3g gpu_peak=%.2fGiB",
                    epoch + 1,
                    global_step,
                    total_steps,
                    metric["loss"],
                    metric["gradient_norm"],
                    metric["learning_rate"],
                    metric["cuda_peak_memory_gb"],
                )
            if (
                config["checkpoint_interval_steps"] > 0
                and global_step % config["checkpoint_interval_steps"] == 0
            ):
                _save_checkpoint(
                    checkpoint_dir / f"step-{global_step:08d}.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    batch_index + 1,
                    global_step,
                    config,
                )
        start_batch = 0
        model.encoder.eval()
        validation_metrics = validate(
            model,
            teacher,
            validation_rows,
            data_root,
            int(config["validation_batch_size"]),
            config["mixed_precision"],
            float(config["temperature"]),
        )
        validation_event = {
            "event": "validation",
            "epoch": epoch + 1,
            "global_step": global_step,
            **validation_metrics,
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(validation_event) + "\n")
        logger.info("Validation: %s", json.dumps(validation_metrics))

    _save_checkpoint(
        checkpoint_dir / f"final-step-{global_step:08d}.pt",
        model,
        optimizer,
        scheduler,
        int(config["epochs"]),
        0,
        global_step,
        config,
    )
    model_path = _save_inference_model(
        model, run_dir, Path(config["baseline_dir"])
    )
    logger.info("Training completed: steps=%d model=%s", global_step, model_path)
    return model_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Unique run name; existing runs are never overwritten.")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-validation-samples", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume-checkpoint", type=Path)
    args = parser.parse_args()
    model_path = train(args)
    print(model_path)


if __name__ == "__main__":
    main()
