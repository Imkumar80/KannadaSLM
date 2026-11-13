from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from first_module.embedding_evaluation.audio_buffer import IndependentAudioBuffer
from first_module.embedding_evaluation.dataset_builder import (
    create_unreviewed_pilot_manifest,
)
from first_module.embedding_evaluation.manifest import (
    audit_manifest,
    create_grouped_splits,
    read_jsonl,
    write_grouped_splits,
)
from first_module.embedding_evaluation.metrics import (
    embedding_integrity,
    retrieval_metrics,
    semantic_pair_metrics,
)
from first_module.embedding_evaluation.model import (
    EXPECTED_DIMENSION,
    checkpoint_identity,
    masked_mean_pool,
)
from first_module.embedding_evaluation.replay import RecordedAudioReplay


def _row(utterance_id: str, speaker_id: str, semantic_group: str) -> dict:
    return {
        "utterance_id": utterance_id,
        "audio_filepath": f"audio/{utterance_id}.wav",
        "transcript": f"Kannada utterance {utterance_id}",
        "normalized_transcript": f"kannada utterance {utterance_id}",
        "semantic_description": f"Meaning for {utterance_id}",
        "semantic_category": "conversation",
        "intent": "statement",
        "semantic_group_id": semantic_group,
        "speaker_id": speaker_id,
        "dialect": "gulbarga",
        "emotion": "neutral",
        "recording_condition": "quiet-room",
        "annotation_confidence": 0.95,
        "annotator_count": 2,
        "review_status": "human_reviewed",
        "source": "consented_collection_v1",
        "source_license": "CC-BY-4.0",
        "redistribution_allowed": True,
        "consent_status": "documented",
    }


class IndependentAudioBufferTests(unittest.TestCase):
    def test_consumers_have_independent_cursors_and_visible_overflow(self):
        buffer = IndependentAudioBuffer(16_000, queue_capacity=2)
        fast = buffer.register_consumer("vad")
        slow = buffer.register_consumer("encoder")
        first = buffer.publish(np.ones(160, dtype=np.int16), start_time=10.0)
        second = buffer.publish(np.ones(160, dtype=np.int16), start_time=10.01)
        self.assertEqual(fast.read(timeout=0).sequence, first.sequence)
        third = buffer.publish(np.ones(160, dtype=np.int16), start_time=10.02)

        self.assertEqual(fast.read(timeout=0).sequence, second.sequence)
        self.assertEqual(fast.read(timeout=0).sequence, third.sequence)
        self.assertEqual(slow.read(timeout=0).sequence, second.sequence)
        self.assertEqual(slow.read(timeout=0).sequence, third.sequence)
        self.assertEqual(fast.metrics()["gap_count"], 0)
        self.assertEqual(slow.metrics()["gap_count"], 1)
        self.assertEqual(slow.metrics()["gaps"][0]["first_sequence"], first.sequence)
        self.assertEqual(first.sample_rate, 16_000)
        self.assertEqual(first.sample_count, 160)
        self.assertAlmostEqual(first.end_time - first.start_time, 0.01)
        self.assertEqual(buffer.metrics()["published_chunks"], 3)

    def test_drop_newest_records_audio_gap_without_blocking_producer(self):
        buffer = IndependentAudioBuffer(
            16_000, queue_capacity=1, overflow_policy="drop_newest"
        )
        cursor = buffer.register_consumer("prosody")
        for sequence in range(10):
            buffer.publish(
                np.zeros(160, dtype=np.int16),
                start_time=sequence * 0.01,
            )
        metrics = cursor.metrics()
        self.assertEqual(metrics["queue_depth"], 1)
        self.assertEqual(metrics["gap_count"], 9)
        self.assertEqual(metrics["audio_coverage_percent"], 0.0)

    def test_raise_policy_does_not_partially_publish_to_other_consumers(self):
        buffer = IndependentAudioBuffer(16_000, queue_capacity=1, overflow_policy="raise")
        first = buffer.register_consumer("vad")
        second = buffer.register_consumer("encoder")
        buffer.publish(np.zeros(160, dtype=np.int16), start_time=0.0)
        first.read(timeout=0)
        with self.assertRaises(BufferError):
            buffer.publish(np.zeros(160, dtype=np.int16), start_time=0.01)
        self.assertEqual(first.metrics()["queue_depth"], 0)
        self.assertEqual(second.metrics()["queue_depth"], 1)
        self.assertEqual(buffer.metrics()["published_chunks"], 1)

    def test_timestamps_must_be_contiguous(self):
        buffer = IndependentAudioBuffer(16_000)
        buffer.register_consumer("test")
        buffer.publish(np.zeros(160, dtype=np.int16), start_time=4.0)
        with self.assertRaises(ValueError):
            buffer.publish(np.zeros(160, dtype=np.int16), start_time=4.02)

    def test_recorded_replay_fans_out_aligned_audio_to_every_consumer(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "short.wav"
            samples = np.linspace(-0.2, 0.2, 4096, dtype=np.float32)
            sf.write(path, samples, 16_000)
            seen = {"vad": [], "encoder": [], "prosody": []}
            replay = RecordedAudioReplay(
                chunk_samples=256,
                queue_capacity=32,
            )
            report = replay.run(
                path,
                {
                    name: lambda chunk, name=name: seen[name].append(chunk.sequence)
                    for name in seen
                },
                paced=False,
            )
            self.assertEqual(report["chunks_produced"], 16)
            self.assertTrue(all(values == list(range(16)) for values in seen.values()))
            self.assertTrue(
                all(
                    report["consumers"][name]["audio_coverage_percent"] == 100.0
                    for name in seen
                )
            )
            self.assertTrue(
                all(
                    report["consumers"][name]["timestamp_alignment_error_count"] == 0
                    for name in seen
                )
            )


class EncoderIntegrityTests(unittest.TestCase):
    def test_masked_pool_uses_valid_time_frames_not_channel_axis(self):
        encoded = torch.ones((1, EXPECTED_DIMENSION, 7), dtype=torch.float32)
        encoded[:, :, 6] = 100.0
        pooled = masked_mean_pool(encoded, torch.tensor([6]))
        self.assertEqual(tuple(pooled.shape), (1, EXPECTED_DIMENSION))
        self.assertTrue(torch.allclose(pooled, torch.ones_like(pooled)))

    def test_masked_pool_rejects_bad_dimensions_and_lengths(self):
        with self.assertRaises(ValueError):
            masked_mean_pool(torch.ones((1, 7, 9)), torch.tensor([9]))
        with self.assertRaises(ValueError):
            masked_mean_pool(
                torch.ones((1, EXPECTED_DIMENSION, 7)),
                torch.tensor([8]),
            )

    def test_checkpoint_identity_requires_local_sravaani_files_and_dimension(self):
        with tempfile.TemporaryDirectory() as temp:
            model_dir = Path(temp)
            for name in ("model-asr.fp16.ts", "preproc.pt", "model_meta.json"):
                (model_dir / name).write_bytes(b"test")
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "sravaani_tdt",
                        "architectures": ["SraVaaniTDTModel"],
                        "enc_d_model": EXPECTED_DIMENSION,
                        "sample_rate": 16_000,
                    }
                ),
                encoding="utf-8",
            )
            identity = checkpoint_identity(model_dir)
            self.assertEqual(identity["embedding_dimension"], 1024)
            config = json.loads((model_dir / "config.json").read_text())
            config["enc_d_model"] = 512
            (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                checkpoint_identity(model_dir)

    def test_integrity_detects_nonfinite_zero_and_collapsed_vectors(self):
        vectors = np.array(
            [[1.0, 0.0], [1.0, 0.0], [np.nan, 0.0], [0.0, 0.0]],
            dtype=np.float32,
        )
        report = embedding_integrity(vectors, ["a", "b", "c", "d"], seed=4)
        self.assertEqual(report["nonfinite_values"], 1)
        self.assertEqual(report["zero_vectors"], 1)
        self.assertEqual(report["dimension"], 2)


class EvaluationMetricTests(unittest.TestCase):
    def test_similarity_requires_human_reviewed_pairs_and_separates_relations(self):
        vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
        pairs = [
            {
                "left_id": "a",
                "right_id": "b",
                "relation": "same_meaning_different_wording",
                "review_status": "human_reviewed",
                "annotator_count": 2,
                "confidence": 0.95,
            },
            {
                "left_id": "a",
                "right_id": "c",
                "relation": "negation_or_contextual_contrast",
                "review_status": "human_reviewed",
                "annotator_count": 2,
                "confidence": 0.91,
            },
        ]
        result = semantic_pair_metrics(vectors, ["a", "b", "c"], pairs)
        self.assertGreater(result["positive_minus_negative_mean"], 0.8)
        pairs[0]["review_status"] = "pending_review"
        with self.assertRaises(ValueError):
            semantic_pair_metrics(vectors, ["a", "b", "c"], pairs)

    def test_bidirectional_retrieval_handles_multiple_positive_transcripts(self):
        vectors = np.array(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]], dtype=np.float32
        )
        result = retrieval_metrics(
            vectors,
            vectors.copy(),
            positive_keys=[{"same"}, {"same"}, {"other"}],
        )
        self.assertEqual(result["audio_to_text"]["recall_at_1"], 1.0)
        self.assertEqual(result["text_to_audio"]["recall_at_1"], 1.0)
        self.assertEqual(result["audio_to_text"]["median_rank"], 1.0)

    def test_retrieval_rejects_missing_positive_candidate(self):
        with self.assertRaises(ValueError):
            retrieval_metrics(
                np.eye(2),
                np.eye(2),
                positive_keys=[{"a"}, {"b"}],
                query_batch_size=0,
            )


class DatasetManifestTests(unittest.TestCase):
    def _write_dataset(self, root: Path, speaker_count: int = 6):
        (root / "audio").mkdir()
        rows = []
        for index in range(speaker_count):
            row = _row(f"u{index}", f"speaker{index}", f"group{index}")
            signal = np.sin(
                np.arange(1600, dtype=np.float32) * (index + 1) / 80.0
            ) * 0.1
            sf.write(root / row["audio_filepath"], signal, 16_000)
            info = sf.info(str(root / row["audio_filepath"]))
            row["duration_seconds"] = info.duration
            row["sample_rate"] = info.samplerate
            row["channels"] = info.channels
            rows.append(row)
        manifest = root / "utterances.jsonl"
        manifest.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return manifest, rows

    def test_manifest_integrity_and_publication_clearance(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, _ = self._write_dataset(root)
            report = audit_manifest(manifest, root, require_publication_clearance=True)
            self.assertEqual(report["utterances"], 6)
            self.assertEqual(report["unique_speakers"], 6)
            self.assertTrue(report["publication_clearance"])

    def test_unknown_rights_or_unreviewed_labels_block_publication(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, rows = self._write_dataset(root)
            rows[0]["source_license"] = "unknown"
            rows[0]["consent_status"] = "unknown"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            report = audit_manifest(manifest, root)
            self.assertFalse(report["publication_clearance"])
            with self.assertRaises(PermissionError):
                audit_manifest(manifest, root, require_publication_clearance=True)

    def test_splits_are_deterministic_speaker_and_semantic_disjoint(self):
        rows = [
            _row("a1", "speaker-a", "group-a"),
            _row("a2", "speaker-a", "group-a"),
            _row("b1", "speaker-b", "group-b"),
            _row("b2", "speaker-b", "group-b"),
            _row("c1", "speaker-c", "group-c"),
            _row("c2", "speaker-c", "group-c"),
            _row("d1", "speaker-d", "group-d"),
            _row("d2", "speaker-d", "group-d"),
            _row("e1", "speaker-e", "group-e"),
            _row("e2", "speaker-e", "group-e"),
            _row("f1", "speaker-f", "group-f"),
            _row("f2", "speaker-f", "group-f"),
        ]
        split, report = create_grouped_splits(rows, seed=22)
        again, _ = create_grouped_splits(rows, seed=22)
        self.assertEqual(split, again)
        self.assertEqual(set(split.values()), {"train", "validation", "test"})
        self.assertTrue(report["speaker_disjoint"])
        self.assertTrue(report["semantic_group_disjoint"])
        speaker_splits = {}
        for row in rows:
            speaker_splits.setdefault(row["speaker_id"], set()).add(split[row["utterance_id"]])
        self.assertTrue(all(len(values) == 1 for values in speaker_splits.values()))

    def test_insufficient_groups_and_path_traversal_are_rejected(self):
        with self.assertRaises(ValueError):
            create_grouped_splits(
                [
                    _row("a", "speaker-a", "group-a"),
                    _row("b", "speaker-b", "group-b"),
                ]
            )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, rows = self._write_dataset(root)
            rows[0]["audio_filepath"] = "..\\outside.wav"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                audit_manifest(manifest, root)

    def test_grouped_split_writer_outputs_manifests_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, rows = self._write_dataset(root)
            output_dir = root / "splits"

            report = write_grouped_splits(rows, output_dir, seed=22)

            self.assertEqual(report["counts"], {"train": 4, "validation": 1, "test": 1})
            split_rows = {
                split: read_jsonl(output_dir / f"{split}.jsonl")
                for split in ("train", "validation", "test")
            }
            self.assertEqual(sum(map(len, split_rows.values())), len(rows))
            self.assertTrue(all(split_rows.values()))
            self.assertTrue(
                (output_dir / "utterance_split.json").is_file()
                and (output_dir / "speaker_split.json").is_file()
                and (output_dir / "semantic_group_split.json").is_file()
                and (output_dir / "split_report.json").is_file()
            )
            with self.assertRaises(FileExistsError):
                write_grouped_splits(rows, output_dir, seed=22)

    def test_unreviewed_audio_pilot_manifest_does_not_claim_publication_readiness(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            audio_root = root / "source"
            audio_root.mkdir()
            sf.write(
                audio_root / "speakerA_gulbarga_01_happy.wav",
                np.zeros(1600, dtype=np.float32),
                16_000,
            )
            output = root / "pilot.jsonl"
            report = create_unreviewed_pilot_manifest(audio_root, output, root)
            row = json.loads(output.read_text(encoding="utf-8"))
            self.assertFalse(report["publication_ready"])
            self.assertEqual(row["consent_status"], "unknown")
            self.assertFalse(row["redistribution_allowed"])
            self.assertIsNone(row["transcript"])


if __name__ == "__main__":
    unittest.main()
