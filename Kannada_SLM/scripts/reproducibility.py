"""Shared run-manifest helpers for reproducible KannadaSLM experiments."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON beside the target and atomically replace the target."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, target)
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink()


def git_revision(repo_root: str | Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def git_worktree_state(repo_root: str | Path) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return {"dirty": bool(result.stdout.strip()), "porcelain_sha256": hashlib.sha256(result.stdout.encode("utf-8")).hexdigest()}
    except (OSError, subprocess.SubprocessError):
        return {"dirty": None, "porcelain_sha256": None}


def environment_snapshot() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
    }
    try:
        import torch

        result["torch"] = torch.__version__
        result["cuda_version"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
            result["gpu_count"] = torch.cuda.device_count()
            result["gpu_total_memory_bytes"] = torch.cuda.get_device_properties(0).total_memory
    except Exception as exc:  # pragma: no cover - installation-specific
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import transformers

        result["transformers"] = transformers.__version__
    except Exception as exc:  # pragma: no cover - installation-specific
        result["transformers_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import datasets

        result["datasets"] = datasets.__version__
    except Exception as exc:  # pragma: no cover - installation-specific
        result["datasets_error"] = f"{type(exc).__name__}: {exc}"
    return result


def new_run_manifest(
    *,
    kind: str,
    repo_root: str | Path,
    model: dict[str, Any],
    tokenizer: dict[str, Any],
    datasets: dict[str, Any],
    config: dict[str, Any],
    config_path: str | Path,
    output_dir: str | Path,
    logging_dir: str | Path | None,
    seed: int | None,
    source_files: list[str | Path] | None = None,
) -> dict[str, Any]:
    """Build a pre-optimizer-step snapshot of experiment identity and inputs."""
    cfg_path = Path(config_path)
    return {
        "schema_version": 1,
        "run_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared",
        "kind": kind,
        "model": model,
        "tokenizer": tokenizer,
        "datasets": datasets,
        "training": {
            "config": config,
            "config_file": str(cfg_path.resolve()),
            "config_sha256": sha256_file(cfg_path) if cfg_path.is_file() else None,
            "seed": seed,
            "output_dir": str(Path(output_dir).resolve()),
            "logging_dir": str(Path(logging_dir).resolve()) if logging_dir else None,
            "source_files": {
                str(Path(source).resolve()): sha256_file(source)
                for source in (source_files or []) if Path(source).is_file()
            },
        },
        "environment": environment_snapshot(),
        "git_revision": git_revision(repo_root),
        "git_worktree": git_worktree_state(repo_root),
    }


def immutable_identity(manifest: dict[str, Any]) -> dict[str, Any]:
    """Fields that must match when resuming a run; lifecycle fields are omitted."""
    return {
        key: manifest.get(key)
        for key in ("kind", "model", "tokenizer", "datasets", "training", "git_revision", "git_worktree")
    }


def validate_resume_manifest(existing: dict[str, Any], current: dict[str, Any]) -> None:
    if immutable_identity(existing) != immutable_identity(current):
        raise ValueError(
            "Resume refused: current model, tokenizer, data hashes, config, or source "
            "revision do not match the original run_manifest.json."
        )
