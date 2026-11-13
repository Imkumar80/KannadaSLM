"""Audit local audio and create an explicitly unreviewed pilot manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

FILENAME_RE = re.compile(
    r"^(?P<speaker>[^_]+)_(?P<dialect>[^_]+)_(?P<sentence>[^_]+)_(?P<emotion>[A-Za-z]+)\.(mp3|wav|m4a)$",
    re.IGNORECASE,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_unreviewed_pilot_manifest(
    audio_root: Path,
    output_path: Path,
    data_root: Path,
) -> dict[str, Any]:
    """Create local-only metadata; it intentionally cannot pass publication gate."""
    audio_root = audio_root.resolve()
    data_root = data_root.resolve()
    output_path = output_path.resolve()
    rows = []
    skipped = []
    hashes = {}
    emotions = Counter()
    dialects = Counter()
    speakers = Counter()
    duplicate_files = []
    for path in sorted(audio_root.iterdir()):
        if not path.is_file() or path.suffix.casefold() not in {".mp3", ".wav", ".m4a"}:
            continue
        match = FILENAME_RE.fullmatch(path.name)
        if match is None:
            skipped.append({"file": path.name, "reason": "filename does not match convention"})
            continue
        try:
            info = sf.info(str(path))
            samples, sample_rate = sf.read(
                str(path), dtype="float32", always_2d=True
            )
            if not samples.size or not np.isfinite(samples).all():
                raise ValueError("audio is empty or non-finite")
            if sample_rate != info.samplerate:
                raise ValueError("decoded sample rate differs from file metadata")
        except (OSError, RuntimeError, ValueError) as exc:
            skipped.append({"file": path.name, "reason": f"decode failed: {exc}"})
            continue
        checksum = _sha256(path)
        if checksum in hashes:
            duplicate_files.append([hashes[checksum], path.name])
        hashes[checksum] = path.name
        try:
            relative_path = path.relative_to(data_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"Audio file {path} is outside data_root {data_root}."
            ) from exc
        metadata = {key: value.lower() for key, value in match.groupdict().items()}
        utterance_id = path.stem.lower()
        row = {
            "utterance_id": utterance_id,
            "audio_filepath": relative_path,
            "transcript": None,
            "normalized_transcript": None,
            "semantic_description": None,
            "semantic_category": None,
            "intent": None,
            "semantic_group_id": None,
            "speaker_id": metadata["speaker"],
            "dialect": metadata["dialect"],
            "emotion": metadata["emotion"],
            "recording_condition": "unknown",
            "duration_seconds": len(samples) / sample_rate,
            "sample_rate": sample_rate,
            "channels": samples.shape[1],
            "audio_sha256": checksum,
            "annotation_confidence": 0.0,
            "review_status": "pending_review",
            "annotator_count": 0,
            "source": "local_manual_collection_unverified",
            "source_license": "unknown",
            "redistribution_allowed": False,
            "consent_status": "unknown",
            "publication_releasable": False,
        }
        rows.append(row)
        emotions[metadata["emotion"]] += 1
        dialects[metadata["dialect"]] += 1
        speakers[metadata["speaker"]] += 1
    if not rows:
        raise ValueError(f"No decodable audio files found under {audio_root}.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "audio_root": str(audio_root),
        "manifest_path": str(output_path),
        "utterances": len(rows),
        "unique_speakers": len(speakers),
        "speaker_counts": dict(speakers),
        "dialect_counts": dict(dialects),
        "emotion_counts": dict(emotions),
        "duplicate_audio_files": duplicate_files,
        "rejected_files": skipped,
        "publication_ready": False,
        "blockers": [
            "No transcripts or human-reviewed semantic pair labels are present.",
            "Consent and redistribution rights are unverified.",
            "Speaker/dialect coverage is too small for generalization claims.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = create_unreviewed_pilot_manifest(
        args.audio_root, args.output, args.data_root
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
