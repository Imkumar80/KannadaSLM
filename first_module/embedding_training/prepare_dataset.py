"""Download/verify IndicVoices Kannada and prepare deterministic 16 kHz audio."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import platform
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, hf_hub_download
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ID = "ai4bharat/IndicVoices"
EXPECTED_ROWS = {"train": 313_221, "valid": 4_126}
SAMPLE_RATE = 16_000
logger = logging.getLogger("sravaani.embedding.prepare")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".part", dir=destination.parent
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        shutil.copyfile(source, temp)
        with temp.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def ensure_source_shards(dataset_root: Path, revision: str) -> dict[str, Any]:
    """Verify local shards against the pinned Hub revision; fetch only mismatches."""
    api = HfApi()
    info = api.dataset_info(REPO_ID, revision=revision, files_metadata=True)
    if info.sha != revision:
        raise RuntimeError(
            f"Hub resolved requested revision {revision} to unexpected commit {info.sha}"
        )
    shards = {
        item.rfilename: item
        for item in info.siblings
        if item.rfilename.startswith("kannada/")
        and item.rfilename.endswith(".parquet")
    }
    expected_names = {
        *(f"kannada/train-{i:05d}-of-00088.parquet" for i in range(88)),
        *(f"kannada/valid-{i:05d}-of-00002.parquet" for i in range(2)),
    }
    if set(shards) != expected_names:
        missing = sorted(expected_names - set(shards))
        unexpected = sorted(set(shards) - expected_names)
        raise RuntimeError(
            f"Hub shard inventory differs from expected Kannada split: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}"
        )

    cache_dir = dataset_root.parent / ".hf_download_cache"
    fetched: list[str] = []
    reused: list[str] = []
    for relative_name, sibling in sorted(shards.items()):
        destination = dataset_root / Path(relative_name)
        expected_hash = getattr(getattr(sibling, "lfs", None), "sha256", None)
        if not expected_hash or sibling.size is None:
            raise RuntimeError(f"Hub did not provide a size and SHA-256 for {relative_name}")
        if (
            destination.is_file()
            and destination.stat().st_size == sibling.size
            and sha256_file(destination) == expected_hash
        ):
            reused.append(relative_name)
            continue

        # hf_hub_download maintains resumable partials in its cache. A verified
        # local file is never downloaded again.
        cached = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=relative_name,
                repo_type="dataset",
                revision=revision,
                cache_dir=cache_dir,
            )
        )
        if cached.stat().st_size != sibling.size or sha256_file(cached) != expected_hash:
            raise RuntimeError(f"Downloaded shard failed Hub checksum verification: {relative_name}")
        atomic_copy(cached, destination)
        if destination.stat().st_size != sibling.size or sha256_file(destination) != expected_hash:
            raise RuntimeError(f"Installed shard failed checksum verification: {relative_name}")
        fetched.append(relative_name)

    return {
        "repo_id": REPO_ID,
        "revision": revision,
        "verified_shards_reused": len(reused),
        "downloaded_shards": fetched,
        "train_shards": sum(name.startswith("kannada/train-") for name in shards),
        "validation_shards": sum(name.startswith("kannada/valid-") for name in shards),
    }


def _read_audio(payload: bytes) -> tuple[np.ndarray, int, str, str]:
    audio, sample_rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
    if audio.shape[0] == 0:
        raise ValueError("audio has no frames")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinite samples")
    info = sf.info(io.BytesIO(payload))
    source_format = info.format
    source_subtype = info.subtype
    mono = audio.mean(axis=1, dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        from math import gcd

        divisor = gcd(sample_rate, SAMPLE_RATE)
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32, copy=False)
    mono = np.clip(mono, -1.0, 1.0)
    pcm16 = np.rint(mono * 32767.0).astype(np.int16)
    if pcm16.size == 0:
        raise ValueError("audio is empty after resampling")
    return pcm16, int(sample_rate), source_format, source_subtype


def _write_flac(pcm16: np.ndarray, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=destination.stem + ".", suffix=".flac.part", dir=destination.parent
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        sf.write(temp, pcm16, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
        # Validate the completed audio before making it visible to training.
        check, sample_rate = sf.read(temp, dtype="int16", always_2d=True)
        if sample_rate != SAMPLE_RATE or check.shape[1] != 1:
            raise RuntimeError(f"Prepared audio has invalid format: {temp}")
        if not np.array_equal(check[:, 0], pcm16):
            raise RuntimeError(f"Prepared audio did not round-trip losslessly: {temp}")
        os.replace(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare_dataset(
    dataset_root: Path,
    output_root: Path,
    dataset_info: dict[str, Any],
) -> dict[str, Any]:
    audio_root = output_root / "audio"
    manifest_paths = {
        split: output_root / f"{'validation' if split == 'valid' else 'train'}.jsonl"
        for split in ("train", "valid")
    }
    temp_manifests: dict[str, Path] = {}
    manifest_streams: dict[str, Any] = {}
    for split, destination in manifest_paths.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix(destination.suffix + ".tmp")
        temp_manifests[split] = temp
        manifest_streams[split] = temp.open("w", encoding="utf-8", newline="\n")

    stats: dict[str, Any] = {
        "dataset": dataset_info,
        "expected_rows": EXPECTED_ROWS,
        "splits": {},
        "preprocessing": {
            "target_sample_rate": SAMPLE_RATE,
            "channels": 1,
            "encoding": "FLAC PCM_16",
            "soundfile_version": sf.__version__,
            "numpy_version": np.__version__,
            "pyarrow_version": pa.__version__,
            "python_version": platform.python_version(),
            "git_revision": _git_revision(),
        },
        "created_unix": time.time(),
    }
    seen_audio: dict[str, str] = {}
    seen_text: dict[str, str] = {}
    speakers: dict[str, set[str]] = {"train": set(), "valid": set()}
    errors_path = output_root / "rejected_rows.jsonl"
    errors_stream = errors_path.open("w", encoding="utf-8", newline="\n")
    global_index = {"train": 0, "valid": 0}
    try:
        for split in ("train", "valid"):
            files = sorted((dataset_root / "kannada").glob(f"{split}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"No {split} shards under {dataset_root / 'kannada'}")
            counters: Counter[str] = Counter()
            source_audio_hashes: set[str] = set()
            split_text_hashes: set[str] = set()
            duration_total = 0.0
            min_duration = float("inf")
            max_duration = 0.0
            for shard in files:
                parquet = pq.ParquetFile(shard)
                shard_index = 0
                for batch in parquet.iter_batches(
                    columns=[
                        "audio_filepath.bytes",
                        "audio_filepath.path",
                        "normalized",
                        "duration",
                        "speaker_id",
                    ],
                    batch_size=64,
                ):
                    columns = batch.to_pydict()
                    for row_index, payload_info in enumerate(columns["audio_filepath"]):
                        global_index[split] += 1
                        counters["rows_seen"] += 1
                        source_row = shard_index + row_index
                        try:
                            payload = payload_info.get("bytes") if payload_info else None
                            text = columns["normalized"][row_index]
                            duration = columns["duration"][row_index]
                            speaker = columns["speaker_id"][row_index]
                            source_audio_path = (
                                payload_info.get("path") if payload_info else None
                            )
                            if not isinstance(payload, (bytes, bytearray)) or not payload:
                                raise ValueError("missing/empty embedded audio bytes")
                            if not isinstance(text, str) or not text.strip():
                                raise ValueError("missing/empty normalized transcript")
                            if not isinstance(speaker, str) or not speaker.strip():
                                raise ValueError("missing speaker_id")
                            if not isinstance(duration, (int, float)) or duration <= 0:
                                raise ValueError("invalid source duration")

                            source_hash = hashlib.sha256(payload).hexdigest()
                            pcm16, source_rate, source_format, source_subtype = _read_audio(
                                bytes(payload)
                            )
                            actual_duration = len(pcm16) / SAMPLE_RATE
                            if abs(actual_duration - float(duration)) > max(
                                0.05, 2.0 / SAMPLE_RATE
                            ):
                                counters["duration_mismatch_over_50ms"] += 1
                            digest = hashlib.sha256(pcm16.tobytes()).hexdigest()
                            if digest in seen_audio:
                                counters["duplicate_audio"] += 1
                                if seen_audio[digest] != split:
                                    counters["cross_split_duplicate_audio"] += 1
                            else:
                                seen_audio[digest] = split
                            if source_hash in source_audio_hashes:
                                counters["duplicate_source_payload"] += 1
                            source_audio_hashes.add(source_hash)
                            text_hash = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
                            if text_hash in seen_text and seen_text[text_hash] != split:
                                counters["cross_split_duplicate_transcript"] += 1
                            seen_text[text_hash] = split
                            if text_hash in split_text_hashes:
                                counters["duplicate_transcript_within_split"] += 1
                            split_text_hashes.add(text_hash)
                            speakers[split].add(speaker)

                            sample_id = hashlib.sha256(
                                f"{split}\0{source_hash}".encode("utf-8")
                            ).hexdigest()
                            relative_audio = Path("audio") / split / f"{sample_id}.flac"
                            output_audio = output_root / relative_audio
                            if output_audio.is_file():
                                check, check_rate = sf.read(
                                    output_audio, dtype="int16", always_2d=True
                                )
                                if (
                                    check_rate != SAMPLE_RATE
                                    or check.shape[1] != 1
                                    or not np.array_equal(check[:, 0], pcm16)
                                ):
                                    _write_flac(pcm16, output_audio)
                                else:
                                    counters["prepared_audio_reused"] += 1
                            else:
                                _write_flac(pcm16, output_audio)
                                counters["prepared_audio_written"] += 1

                            record = {
                                "audio_filepath": relative_audio.as_posix(),
                                "duration": round(actual_duration, 6),
                                "text": text.strip(),
                                "speaker_id": speaker,
                                "split": split,
                                "sample_id": sample_id,
                                "source_audio_sha256": source_hash,
                                "source_audio_path": source_audio_path,
                                "source_shard": shard.name,
                                "source_row": source_row,
                                "source_sample_rate": source_rate,
                                "source_format": source_format,
                                "source_subtype": source_subtype,
                            }
                            manifest_streams[split].write(
                                json.dumps(record, ensure_ascii=False) + "\n"
                            )
                            duration_total += actual_duration
                            min_duration = min(min_duration, actual_duration)
                            max_duration = max(max_duration, actual_duration)
                            counters["audio_decoded"] += 1
                            if source_rate != SAMPLE_RATE:
                                counters["source_rate_resampled"] += 1
                        except Exception as exc:  # noqa: BLE001 - record each rejected row
                            counters["rejected_rows"] += 1
                            errors_stream.write(
                                json.dumps(
                                    {
                                        "split": split,
                                        "shard": shard.name,
                                        "row": source_row,
                                        "error": f"{type(exc).__name__}: {exc}",
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                    shard_index += batch.num_rows
            stats["splits"][split] = {
                **dict(counters),
                "expected_rows": EXPECTED_ROWS[split],
                "unique_speakers": len(speakers[split]),
                "audio_hours": round(duration_total / 3600.0, 6),
                "min_duration_seconds": min_duration,
                "max_duration_seconds": max_duration,
                "unique_transcript_count": len(split_text_hashes),
                "unique_source_audio_hashes": len(source_audio_hashes),
            }
    finally:
        errors_stream.close()
        for stream in manifest_streams.values():
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()

    train_speakers = speakers["train"]
    valid_speakers = speakers["valid"]
    stats["train_validation_separation"] = {
        "train_speakers": len(train_speakers),
        "validation_speakers": len(valid_speakers),
        "speaker_overlap_count": len(train_speakers & valid_speakers),
        "speaker_overlap_ids": sorted(train_speakers & valid_speakers),
        "cross_split_duplicate_audio": stats["splits"]["train"].get(
            "cross_split_duplicate_audio", 0
        )
        + stats["splits"]["valid"].get("cross_split_duplicate_audio", 0),
        "note": (
            "The supplied split has speaker overlap; validation is not speaker-disjoint."
        ),
    }

    rejected = sum(stats["splits"][split].get("rejected_rows", 0) for split in EXPECTED_ROWS)
    counts_match = all(
        stats["splits"][split]["rows_seen"] == EXPECTED_ROWS[split]
        and stats["splits"][split]["audio_decoded"] == EXPECTED_ROWS[split]
        for split in EXPECTED_ROWS
    )
    if rejected or not counts_match:
        for temp in temp_manifests.values():
            temp.unlink(missing_ok=True)
        raise RuntimeError(
            "Dataset preparation was incomplete. See rejected_rows.jsonl and "
            f"dataset statistics; rejected={rejected}, counts_match={counts_match}"
        )

    for split, destination in manifest_paths.items():
        os.replace(temp_manifests[split], destination)
        stats["splits"][split]["manifest_sha256"] = sha256_file(destination)
    stats_path = output_root / "dataset_stats.json"
    temp_stats = stats_path.with_suffix(".json.tmp")
    temp_stats.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temp_stats, stats_path)
    return stats


def main() -> None:
    config = json.loads(
        Path(__file__).with_name("config.json").read_text(encoding="utf-8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "data" / "indicvoices" / "kannada",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "data" / "first_module_embedding",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use local Parquet shards without checking/downloading from the Hub.",
    )
    parser.add_argument(
        "--revision",
        default=config["dataset_revision"],
        help="Pinned IndicVoices dataset commit (defaults to config.json).",
    )
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output_root / "prepare.log", encoding="utf-8"),
        ],
        force=True,
    )
    dataset_info = (
        {"repo_id": REPO_ID, "revision": "local-unverified", "downloaded_shards": []}
        if args.skip_download
        else ensure_source_shards(args.dataset_root, args.revision)
    )
    logger.info(
        "Preparing IndicVoices at revision %s; verified reuse=%s, downloaded=%s",
        dataset_info.get("revision"),
        dataset_info.get("verified_shards_reused", "not checked"),
        len(dataset_info.get("downloaded_shards", [])),
    )
    result = prepare_dataset(args.dataset_root, args.output_root, dataset_info)
    logger.info(
        "Preparation complete: train=%s validation=%s speaker overlap=%s",
        result["splits"]["train"]["audio_decoded"],
        result["splits"]["valid"]["audio_decoded"],
        result["train_validation_separation"]["speaker_overlap_count"],
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
