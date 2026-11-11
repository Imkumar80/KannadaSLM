"""Compare baseline and fine-tuned audio/text embedding retrieval and latency."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .modeling import encode_batch, load_trainable_sravaani
from .train import (
    FrozenTextTeacher,
    _audio_batch,
    _batches,
    _positive_pair_mask,
    _sha256_file,
    load_config,
)

logger = logging.getLogger("sravaani.embedding.benchmark")


def _text_embeddings(
    rows: list[dict[str, Any]], teacher: FrozenTextTeacher, batch_size: int
) -> torch.Tensor:
    vectors = []
    for batch in _batches(rows, batch_size, seed=None):
        vectors.append(teacher.encode([row["text"] for row in batch]).cpu())
    return torch.cat(vectors, dim=0)


def _rank_metrics(
    audio: torch.Tensor, text: torch.Tensor, rows: list[dict[str, Any]]
) -> dict[str, float]:
    scores = audio @ text.T
    positives = _positive_pair_mask(rows, torch.device("cpu"))
    audio_ranks = scores.argsort(dim=1, descending=True)
    text_ranks = scores.T.argsort(dim=1, descending=True)
    metrics: dict[str, float] = {
        "paired_cosine_mean": float((audio * text).sum(dim=1).mean()),
        "paired_cosine_median": float((audio * text).sum(dim=1).median()),
    }
    for k in (1, 5, 10):
        metrics[f"audio_to_text_recall_at_{k}"] = float(
            positives.gather(1, audio_ranks[:, :k]).any(dim=1).float().mean()
        )
        metrics[f"text_to_audio_recall_at_{k}"] = float(
            positives.T.gather(1, text_ranks[:, :k]).any(dim=1).float().mean()
        )
    return metrics


def _benchmark_model(
    model_dir: Path,
    rows: list[dict[str, Any]],
    text_vectors: torch.Tensor,
    data_root: Path,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    model = load_trainable_sravaani(model_dir, device)
    model.encoder.eval()
    vectors: list[torch.Tensor] = []
    latencies_ms: list[float] = []
    warmup_done = False
    for batch in _batches(rows, batch_size, seed=None):
        waveforms, lengths = _audio_batch(batch, data_root, device)
        if not warmup_done:
            for _ in range(2):
                encode_batch(model, waveforms[:1], lengths[:1])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            warmup_done = True
        start = time.perf_counter()
        embedded = encode_batch(model, waveforms, lengths)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.extend([elapsed_ms / len(batch)] * len(batch))
        vectors.append(embedded.cpu())
    audio_vectors = torch.cat(vectors)
    return {
        "model_dir": str(model_dir),
        "examples": len(rows),
        "embedding_dimension": int(audio_vectors.shape[1]),
        "retrieval": _rank_metrics(audio_vectors, text_vectors, rows),
        "encoder_latency_ms_per_sample": {
            "mean": float(np.mean(latencies_ms)),
            "median": float(np.median(latencies_ms)),
            "p95": float(np.percentile(latencies_ms, 95)),
            "max": float(np.max(latencies_ms)),
        },
        "audio_embeddings": audio_vectors,
    }


def run_benchmark(
    baseline_dir: Path,
    fine_tuned_dir: Path,
    output_path: Path,
    batch_size: int,
) -> dict[str, Any]:
    config = load_config()
    baseline_checkpoint = baseline_dir / "model-asr.fp16.ts"
    baseline_hash = _sha256_file(baseline_checkpoint)
    if baseline_hash.upper() != config["baseline_checkpoint_sha256"].upper():
        raise RuntimeError(
            "The benchmark baseline differs from the verified SraVaani backup: "
            f"{baseline_checkpoint}"
        )
    root = Path(config["prepared_root"])
    rows = []
    with (root / "validation.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 4_126:
        raise RuntimeError(f"Expected 4,126 validation rows, found {len(rows)}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Benchmark requires a CUDA GPU for comparable inference latency.")
    teacher = FrozenTextTeacher(
        config["text_teacher"],
        device,
        config["text_max_length"],
        config["mixed_precision"],
        config.get("text_teacher_revision"),
        config.get("text_prefix", "query: "),
    )
    text_vectors = _text_embeddings(
        rows, teacher, int(config["validation_batch_size"])
    )
    baseline = _benchmark_model(
        baseline_dir, rows, text_vectors, root, device, batch_size
    )
    tuned = _benchmark_model(
        fine_tuned_dir, rows, text_vectors, root, device, batch_size
    )
    baseline_audio = baseline.pop("audio_embeddings")
    tuned_audio = tuned.pop("audio_embeddings")
    result = {
        "dataset": str(root / "validation.jsonl"),
        "validation_samples": len(rows),
        "speaker_overlap_count": json.loads(
            (root / "dataset_stats.json").read_text(encoding="utf-8")
        )["train_validation_separation"]["speaker_overlap_count"],
        "text_teacher": config["text_teacher"],
        "text_teacher_revision": teacher.revision,
        "text_prefix": config["text_prefix"],
        "baseline_checkpoint_sha256": baseline_hash,
        "objective_metric": (
            "duplicate-aware paired audio/transcript retrieval in frozen E5 space"
        ),
        "downstream_llm_performance": {
            "status": "not_measured",
            "reason": (
                "No audio-embedding-to-LLM adapter or task-labeled downstream "
                "evaluation set is currently defined in first_module."
            ),
        },
        "baseline": baseline,
        "fine_tuned": tuned,
        "embedding_drift": {
            "mean_cosine_to_baseline": float(
                (baseline_audio * tuned_audio).sum(dim=1).mean()
            ),
            "p05_cosine_to_baseline": float(
                torch.quantile((baseline_audio * tuned_audio).sum(dim=1), 0.05)
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--fine-tuned-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    config = load_config()
    baseline_dir = args.baseline_dir or Path(config["baseline_dir"])
    result = run_benchmark(
        baseline_dir, args.fine_tuned_dir, args.output, args.batch_size
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
