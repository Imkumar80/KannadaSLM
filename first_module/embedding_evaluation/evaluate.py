"""Run non-overwriting SraVaani embedding evaluation experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .manifest import audit_manifest, read_jsonl
from .metrics import (
    embedding_integrity,
    grouped_integrity,
    retrieval_metrics,
    semantic_pair_metrics,
)
from .model import SraVaaniEmbeddingEncoder, read_audio

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASELINE = REPO_ROOT / "data" / "model_backups" / "SraVaani-1.0-baseline-20261111"
DEFAULT_FINETUNED = (
    REPO_ROOT
    / "data"
    / "first_module_embedding"
    / "runs"
    / "full-multipos-b32-20261111"
    / "model"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _new_run_dir(root: Path, run_id: str | None) -> Path:
    identifier = run_id or time.strftime("%Y%m%d-%H%M%S")
    if not identifier or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in identifier):
        raise ValueError("run_id may contain only letters, digits, hyphens, and underscores.")
    run_dir = root / identifier
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _encode_model(
    model_dir: Path,
    rows: list[dict[str, Any]],
    data_root: Path,
    batch_size: int,
    warmup: bool = True,
) -> tuple[np.ndarray, dict[str, Any], list[dict[str, Any]]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    encoder = SraVaaniEmbeddingEncoder(model_dir)
    latencies = []
    vectors = []
    sample_latencies = [0.0] * len(rows)
    if warmup:
        encoder.encode_batch(
            [read_audio((data_root / rows[0]["audio_filepath"]).resolve())]
        )
    for start in range(0, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        waveforms = [
            read_audio((data_root / row["audio_filepath"]).resolve())
            for row in rows[start:stop]
        ]
        batch, elapsed = encoder.encode_batch(waveforms)
        vectors.append(batch)
        per_sample = elapsed / (stop - start)
        sample_latencies[start:stop] = [per_sample] * (stop - start)
        latencies.append(elapsed)
    matrix = np.concatenate(vectors, axis=0)
    if matrix.shape != (len(rows), 1024):
        raise RuntimeError(f"Expected (N, 1024) embeddings, got {matrix.shape}.")
    details = [
        {
            "utterance_id": row["utterance_id"],
            "embedding_norm": float(np.linalg.norm(vector)),
            "finite": bool(np.isfinite(vector).all()),
            "encoder_latency_ms_per_sample": sample_latencies[index],
        }
        for index, (row, vector) in enumerate(zip(rows, matrix))
    ]
    latency_report = {
        "batch_count": len(latencies),
        "examples": len(rows),
        "batch_latency_ms": {
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "max": float(np.max(latencies)),
        },
        "per_sample_latency_ms": {
            "mean": float(np.mean(sample_latencies)),
            "median": float(np.median(sample_latencies)),
            "p95": float(np.percentile(sample_latencies, 95)),
            "max": float(np.max(sample_latencies)),
        },
        "device": str(encoder.device),
        "checkpoint": encoder.identity,
        "pooling": "masked mean over valid encoder time frames; no projection head",
    }
    return matrix, latency_report, details


def _load_text_vectors(
    rows: list[dict[str, Any]],
    model_dir: Path,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    from transformers import AutoModel, AutoTokenizer

    if not model_dir.is_dir():
        raise FileNotFoundError(f"Text model must be a local directory: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir), local_files_only=True
    )
    model = AutoModel.from_pretrained(
        str(model_dir), local_files_only=True
    ).to(device).eval()
    dimension = int(getattr(model.config, "hidden_size", 0))
    if dimension != 1024:
        raise RuntimeError(
            f"Text encoder dimension {dimension} cannot be compared to 1024-d audio."
        )
    vectors = []
    for start in range(0, len(rows), batch_size):
        texts = [f"query: {row['transcript']}" for row in rows[start : start + batch_size]]
        if any(not text.strip() or text == "query: " for text in texts):
            raise ValueError("Text retrieval requires a transcript for every utterance.")
        tokens = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with torch.inference_mode():
            hidden = model(**tokens).last_hidden_state.float()
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            vectors.append(torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().numpy())
    return np.concatenate(vectors, axis=0), {
        "model_dir": str(model_dir.resolve()),
        "hidden_size": dimension,
        "pooling": "attention-mask mean, L2 normalized",
        "text_prefix": "query: ",
    }


def _positive_keys(rows: list[dict[str, Any]]) -> list[set[str]]:
    keys = []
    for row in rows:
        text = row.get("normalized_transcript") or row.get("transcript")
        audio_hash = row.get("audio_sha256")
        row_keys = set()
        if text:
            row_keys.add(f"transcript:{text}")
        if audio_hash:
            row_keys.add(f"audio_sha256:{audio_hash}")
        keys.append(row_keys)
    return keys


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_evaluation(
    manifest_path: Path,
    data_root: Path,
    output_root: Path,
    baseline_dir: Path,
    fine_tuned_dir: Path | None = None,
    semantic_pairs_path: Path | None = None,
    text_model_dir: Path | None = None,
    run_id: str | None = None,
    batch_size: int = 1,
) -> Path:
    rows = read_jsonl(manifest_path)
    if not rows:
        raise ValueError("Evaluation manifest is empty.")
    if text_model_dir is not None and any(
        not isinstance(row.get("transcript"), str) or not row["transcript"].strip()
        for row in rows
    ):
        raise ValueError("Text retrieval requires a transcript for every utterance.")
    manifest_report = audit_manifest(
        manifest_path, data_root, require_publication_clearance=False
    )
    run_dir = _new_run_dir(output_root, run_id)
    config = {
        "run_id": run_dir.name,
        "created_unix": time.time(),
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": _sha256_file(manifest_path),
        "dataset_audit": manifest_report,
        "seed": 20261112,
        "batch_size": batch_size,
        "git_revision": _git_revision(),
        "software": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            ),
        },
    }
    _write_json(run_dir / "config.json", config)

    models = {"baseline": baseline_dir}
    if fine_tuned_dir is not None:
        models["fine_tuned"] = fine_tuned_dir
    text_vectors = None
    text_info = None
    if text_model_dir is not None:
        text_vectors, text_info = _load_text_vectors(
            rows, text_model_dir, torch.device("cuda" if torch.cuda.is_available() else "cpu"), batch_size
        )

    results: dict[str, Any] = {
        "manifest": manifest_report,
        "experiments": {
            "semantic_similarity": {
                "status": "not_run",
                "reason": "Human-reviewed semantic-pair annotations were not supplied.",
            },
            "audio_text_retrieval": {
                "status": "not_run",
                "reason": "A local text-model directory was not supplied.",
            },
        },
        "models": {},
        "publication_readiness": {"status": "not_ready", "reasons": []},
    }
    if manifest_report["unresolved_rights_or_consent"]:
        results["publication_readiness"]["reasons"].append(
            "Publication requires verified licenses, redistribution permission, and documented consent."
        )
    if manifest_report["unresolved_annotations"]:
        results["publication_readiness"]["reasons"].append(
            "Publication requires human-reviewed transcripts and semantic annotations with independent reviewers."
        )
    if manifest_report["unique_speakers"] < 100:
        results["publication_readiness"]["reasons"].append(
            "The speaker count is below the version-one target of 100."
        )
    if semantic_pairs_path is None:
        results["publication_readiness"]["reasons"].append(
            "No human-reviewed semantic pair set was supplied."
        )
    ids = [row["utterance_id"] for row in rows]
    vectors_by_model = {}
    details_by_model = {}
    for name, model_dir in models.items():
        vectors, latency, details = _encode_model(
            model_dir, rows, data_root, batch_size
        )
        vectors_by_model[name] = vectors
        details_by_model[name] = details
        metrics = {
            "embedding_integrity": embedding_integrity(vectors, ids),
            "encoder_performance": latency,
        }
        for attribute in ("dialect", "emotion", "recording_condition"):
            labels = [str(row.get(attribute, "unknown")) for row in rows]
            if len(set(labels)) > 1:
                metrics[f"robustness_by_{attribute}"] = grouped_integrity(
                    vectors, ids, labels
                )
        results["models"][name] = metrics
        np.savez_compressed(run_dir / f"{name}_embeddings.npz", ids=np.asarray(ids), vectors=vectors)
        with (run_dir / f"{name}_per_utterance.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=details[0].keys())
            writer.writeheader()
            writer.writerows(details)

    if "fine_tuned" in vectors_by_model:
        baseline = vectors_by_model["baseline"]
        tuned = vectors_by_model["fine_tuned"]
        baseline_norm = baseline / np.maximum(np.linalg.norm(baseline, axis=1, keepdims=True), 1e-12)
        tuned_norm = tuned / np.maximum(np.linalg.norm(tuned, axis=1, keepdims=True), 1e-12)
        drift = np.sum(baseline_norm * tuned_norm, axis=1)
        results["baseline_vs_fine_tuned"] = {
            "mean_cosine": float(drift.mean()),
            "median_cosine": float(np.median(drift)),
            "p05_cosine": float(np.percentile(drift, 5)),
            "claim_limit": "Vector drift does not establish semantic quality or downstream utility.",
        }
    if semantic_pairs_path is not None:
        pairs = read_jsonl(semantic_pairs_path)
        results["experiments"]["semantic_similarity"] = {
            "status": "measured",
            "pairs": len(pairs),
            "annotation_requirement": (
                "Each pair must be human-reviewed by >=2 annotators at confidence >=0.8."
            ),
            "by_model": {
                name: semantic_pair_metrics(vectors, ids, pairs)
                for name, vectors in vectors_by_model.items()
            },
        }
    if text_vectors is not None:
        results["text_model"] = text_info
        positive_keys = _positive_keys(rows)
        results["experiments"]["audio_text_retrieval"] = {
            "status": "measured",
            "by_model": {
                name: {
                    "metrics": retrieval_metrics(
                    vectors, text_vectors, positive_keys=positive_keys
                    ),
                    "candidate_construction": (
                        "All rows in this manifest; exact normalized transcript/audio-hash "
                        "matches are treated as multiple positives."
                    ),
                }
                for name, vectors in vectors_by_model.items()
            },
            "claim_limit": (
                "Retrieval against transcripts is a paired-text proxy, not a "
                "human-reviewed semantic understanding result."
            ),
        }
    _write_json(run_dir / "report.json", results)
    (run_dir / "report.md").write_text(_markdown_report(results), encoding="utf-8")
    return run_dir


def _markdown_report(results: dict[str, Any]) -> str:
    lines = [
        "# SraVaani embedding evaluation",
        "",
        f"- Utterances: {results['manifest']['utterances']}",
        f"- Speakers: {results['manifest']['unique_speakers']}",
        f"- Audio hours: {results['manifest']['audio_hours']:.3f}",
        f"- Publication readiness: **{results['publication_readiness']['status']}**",
        "",
        "## Model integrity and performance",
    ]
    for name, model in results["models"].items():
        integrity = model["embedding_integrity"]
        latency = model["encoder_performance"]["per_sample_latency_ms"]
        lines.extend(
            [
                f"### {name}",
                f"- Dimension: {integrity['dimension']}",
                f"- Non-finite values: {integrity['nonfinite_values']}",
                f"- Zero vectors: {integrity['zero_vectors']}",
                f"- Norm mean: {integrity['norm']['mean']}",
                f"- Per-sample encoder latency mean/p95: "
                f"{latency['mean']:.2f} / {latency['p95']:.2f} ms",
            ]
        )
    lines.extend(["", "## Publication blockers"])
    lines.extend(
        f"- {reason}" for reason in results["publication_readiness"]["reasons"]
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "data" / "first_module_embedding_evaluation" / "runs",
    )
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--fine-tuned-dir", type=Path)
    parser.add_argument("--semantic-pairs", type=Path)
    parser.add_argument("--text-model-dir", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    run_dir = run_evaluation(
        manifest_path=args.manifest,
        data_root=args.data_root,
        output_root=args.output_root,
        baseline_dir=args.baseline_dir,
        fine_tuned_dir=args.fine_tuned_dir,
        semantic_pairs_path=args.semantic_pairs,
        text_model_dir=args.text_model_dir,
        run_id=args.run_id,
        batch_size=args.batch_size,
    )
    print(f"Evaluation complete: {run_dir}")


if __name__ == "__main__":
    main()
