"""Dataset schema validation and reproducible speaker/semantic-group splits."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REQUIRED_FIELDS = {
    "utterance_id",
    "audio_filepath",
    "transcript",
    "speaker_id",
    "dialect",
    "recording_condition",
    "semantic_group_id",
    "annotation_confidence",
    "review_status",
    "source",
    "source_license",
    "redistribution_allowed",
    "consent_status",
}

SPLIT_NAMES = ("train", "validation", "test")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row must be a JSON object.")
            rows.append(row)
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_audio_path(data_root: Path, relative_path: str, line_number: int) -> Path:
    path = (data_root / relative_path).resolve()
    root = data_root.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"Line {line_number}: audio path escapes dataset root.")
    if not path.is_file():
        raise FileNotFoundError(f"Line {line_number}: audio file not found: {path}")
    return path


def audit_manifest(
    manifest_path: Path,
    data_root: Path,
    require_publication_clearance: bool = False,
) -> dict[str, Any]:
    rows = read_jsonl(manifest_path)
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")

    ids: set[str] = set()
    audio_hashes: dict[str, str] = {}
    speakers: set[str] = set()
    dialects: Counter[str] = Counter()
    conditions: Counter[str] = Counter()
    durations = []
    sample_rates: Counter[int] = Counter()
    channels: Counter[int] = Counter()
    clipped_files = 0
    silent_files = []
    transcript_count = 0
    transcript_counts: Counter[str] = Counter()
    semantic_group_count = set()
    unresolved_clearance = []
    unresolved_annotations = []
    for line_number, row in enumerate(rows, 1):
        missing = REQUIRED_FIELDS - row.keys()
        if missing:
            raise ValueError(
                f"{manifest_path}:{line_number}: missing fields {sorted(missing)}"
            )
        utterance_id = row["utterance_id"]
        if not isinstance(utterance_id, str) or not utterance_id.strip():
            raise ValueError(f"Line {line_number}: utterance_id must be non-empty.")
        if utterance_id in ids:
            raise ValueError(f"Line {line_number}: duplicate utterance_id {utterance_id!r}.")
        ids.add(utterance_id)
        if row["review_status"] not in {"human_reviewed", "pending_review"}:
            raise ValueError(
                f"Line {line_number}: unsupported review_status {row['review_status']!r}."
            )
        confidence = row["annotation_confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not np.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError(f"Line {line_number}: annotation_confidence must be in [0,1].")
        if not isinstance(row["redistribution_allowed"], bool):
            raise ValueError(
                f"Line {line_number}: redistribution_allowed must be boolean."
            )
        if row["consent_status"] not in {
            "documented",
            "not_applicable_public_source",
            "unknown",
            "withdrawn",
        }:
            raise ValueError(f"Line {line_number}: invalid consent_status.")
        source_license = row["source_license"]
        if (
            not isinstance(source_license, str)
            or source_license.strip().casefold() in {"", "unknown", "unverified"}
        ):
            unresolved_clearance.append(utterance_id)
        if (
            row["consent_status"] in {"unknown", "withdrawn"}
            or not row["redistribution_allowed"]
        ):
            unresolved_clearance.append(utterance_id)
        if (
            row["review_status"] != "human_reviewed"
            or not row.get("transcript")
            or not row.get("semantic_description")
            or not row.get("semantic_category")
            or not row.get("semantic_group_id")
            or int(row.get("annotator_count", 0)) < 2
        ):
            unresolved_annotations.append(utterance_id)

        relative_audio = row["audio_filepath"]
        if not isinstance(relative_audio, str) or not relative_audio:
            raise ValueError(f"Line {line_number}: audio_filepath must be non-empty.")
        audio_path = _safe_audio_path(data_root, relative_audio, line_number)
        try:
            info = sf.info(str(audio_path))
            samples, read_rate = sf.read(
                str(audio_path), dtype="float32", always_2d=True
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Line {line_number}: invalid audio {audio_path}: {exc}") from exc
        if samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError(f"Line {line_number}: audio is empty or non-finite.")
        if read_rate != info.samplerate or samples.shape[1] != info.channels:
            raise ValueError(f"Line {line_number}: audio metadata changed during read.")
        duration = len(samples) / read_rate
        declared_duration = row.get("duration_seconds")
        if declared_duration is not None and not np.isclose(
            float(declared_duration), duration, atol=0.02
        ):
            raise ValueError(
                f"Line {line_number}: declared duration {declared_duration} "
                f"does not match decoded {duration:.4f}s."
            )
        digest = _sha256_file(audio_path)
        previous = audio_hashes.get(digest)
        if previous is not None:
            raise ValueError(
                f"Duplicate audio payload for utterances {previous!r} and {utterance_id!r}."
            )
        audio_hashes[digest] = utterance_id

        transcript = row["transcript"]
        if transcript is not None and not isinstance(transcript, str):
            raise ValueError(f"Line {line_number}: transcript must be a string or null.")
        normalized = row.get("normalized_transcript") or transcript
        if transcript and transcript.strip():
            transcript_count += 1
            transcript_counts[str(normalized).strip().casefold()] += 1
        speaker_id = row["speaker_id"]
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError(f"Line {line_number}: speaker_id must be non-empty.")
        speakers.add(speaker_id)
        declared_rate = row.get("sample_rate")
        if declared_rate is not None and int(declared_rate) != read_rate:
            raise ValueError(f"Line {line_number}: declared sample_rate differs from audio.")
        declared_channels = row.get("channels")
        if declared_channels is not None and int(declared_channels) != samples.shape[1]:
            raise ValueError(f"Line {line_number}: declared channels differ from audio.")
        peak = float(np.max(np.abs(samples)))
        if peak <= 1e-8:
            silent_files.append(utterance_id)
        if peak >= 0.999:
            clipped_files += 1
        dialects[str(row["dialect"])] += 1
        conditions[str(row["recording_condition"])] += 1
        group_id = row["semantic_group_id"]
        if group_id:
            semantic_group_count.add(str(group_id))
        durations.append(duration)
        sample_rates[read_rate] += 1
        channels[samples.shape[1]] += 1

    if require_publication_clearance and (unresolved_clearance or unresolved_annotations):
        raise PermissionError(
            "Publication blocked: "
            f"{len(set(unresolved_clearance))} records have unresolved rights/consent; "
            f"{len(set(unresolved_annotations))} have unresolved annotations."
        )

    return {
        "manifest_path": str(manifest_path.resolve()),
        "dataset_root": str(data_root.resolve()),
        "utterances": len(rows),
        "unique_speakers": len(speakers),
        "unique_semantic_groups": len(semantic_group_count),
        "transcripts_present": transcript_count,
        "transcripts_missing": len(rows) - transcript_count,
        "audio_hours": sum(durations) / 3600.0,
        "duration_min_seconds": min(durations),
        "duration_max_seconds": max(durations),
        "sample_rates": dict(sample_rates),
        "channels": dict(channels),
        "silent_files": silent_files,
        "files_with_peak_at_or_above_0_999": clipped_files,
        "duplicate_transcripts_within_manifest": sum(
            count - 1 for count in transcript_counts.values() if count > 1
        ),
        "dialect_counts": dict(dialects),
        "recording_condition_counts": dict(conditions),
        "duplicate_audio_payloads": 0,
        "unresolved_rights_or_consent": len(set(unresolved_clearance)),
        "unresolved_annotations": len(set(unresolved_annotations)),
        "publication_clearance": not unresolved_clearance and not unresolved_annotations,
    }


class _UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        self.rank.setdefault(item, 0)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def create_grouped_splits(
    rows: list[dict[str, Any]],
    seed: int = 20261112,
    ratios: dict[str, float] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    ratios = ratios if ratios is not None else {"train": 0.8, "validation": 0.1, "test": 0.1}
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"Ratios must define exactly {SPLIT_NAMES}.")
    if any(value <= 0 for value in ratios.values()) or not np.isclose(
        sum(ratios.values()), 1.0
    ):
        raise ValueError("Split ratios must be positive and sum to 1.")
    if not rows:
        raise ValueError("Cannot split an empty dataset.")
    ids = [row.get("utterance_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("Every row requires a non-empty utterance_id.")
    if len(set(ids)) != len(ids):
        raise ValueError("Utterance IDs must be unique before splitting.")

    union = _UnionFind()
    owner: dict[str, str] = {}
    for row in rows:
        utterance_id = row["utterance_id"]
        speaker_id = row.get("speaker_id")
        if not isinstance(speaker_id, str) or not speaker_id.strip():
            raise ValueError(f"Missing speaker_id for utterance {utterance_id!r}.")
        keys = [f"speaker:{speaker_id}"]
        if row.get("semantic_group_id"):
            keys.append(f"semantic:{row['semantic_group_id']}")
        for key in keys:
            previous = owner.setdefault(key, utterance_id)
            union.union(previous, utterance_id)
    components: dict[str, list[str]] = {}
    for utterance_id in ids:
        components.setdefault(union.find(utterance_id), []).append(utterance_id)

    rng = random.Random(seed)
    groups = list(components.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    assigned_counts = {name: 0 for name in SPLIT_NAMES}
    assignment: dict[str, str] = {}
    if len(groups) < len(SPLIT_NAMES):
        raise ValueError(
            "At least three independent speaker/semantic components are required "
            "to produce train, validation, and test splits."
        )
    for group in groups:
        split = max(
            SPLIT_NAMES,
            key=lambda name: (
                -assigned_counts[name] / ratios[name],
                -SPLIT_NAMES.index(name),
            ),
        )
        for utterance_id in group:
            assignment[utterance_id] = split
        assigned_counts[split] += len(group)

    speaker_splits: dict[str, set[str]] = {}
    semantic_splits: dict[str, set[str]] = {}
    for row in rows:
        split = assignment[row["utterance_id"]]
        speaker_splits.setdefault(str(row["speaker_id"]), set()).add(split)
        if row.get("semantic_group_id"):
            semantic_splits.setdefault(str(row["semantic_group_id"]), set()).add(split)
    speaker_leakage = [key for key, values in speaker_splits.items() if len(values) > 1]
    semantic_leakage = [
        key for key, values in semantic_splits.items() if len(values) > 1
    ]
    if speaker_leakage or semantic_leakage:
        raise RuntimeError("Internal error: generated splits leak grouped identities.")
    report = {
        "seed": seed,
        "ratios": ratios,
        "counts": dict(Counter(assignment.values())),
        "components": len(groups),
        "speaker_disjoint": True,
        "semantic_group_disjoint": True,
        "large_component_warning": max(map(len, groups)) > len(rows) * 0.5,
    }
    return assignment, report


def write_grouped_splits(
    rows: list[dict[str, Any]],
    output_dir: Path,
    seed: int = 20261112,
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Write immutable split manifests plus speaker/semantic assignment files."""
    assignment, report = create_grouped_splits(rows, seed=seed, ratios=ratios)
    output_dir.mkdir(parents=True, exist_ok=False)
    speakers: dict[str, str] = {}
    semantic_groups: dict[str, str] = {}
    by_split = {name: [] for name in SPLIT_NAMES}
    for row in rows:
        split = assignment[row["utterance_id"]]
        by_split[split].append(row)
        speakers[str(row["speaker_id"])] = split
        if row.get("semantic_group_id"):
            semantic_groups[str(row["semantic_group_id"])] = split
    for split, split_rows in by_split.items():
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in split_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "utterance_split.json").write_text(
        json.dumps(assignment, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "speaker_split.json").write_text(
        json.dumps(speakers, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "semantic_group_split.json").write_text(
        json.dumps(semantic_groups, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "split_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
