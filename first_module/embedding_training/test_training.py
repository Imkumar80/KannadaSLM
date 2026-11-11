import io

import numpy as np
import pytest
import soundfile as sf
import torch

from first_module.embedding_training.modeling import masked_mean_pool
from first_module.embedding_training.prepare_dataset import _read_audio, _write_flac
from first_module.embedding_training.train import (
    _batches,
    _check_dataset_revision,
    _positive_pair_mask,
    _resolve_run_directory,
    symmetric_info_nce,
)


def test_batches_rebalance_singleton_without_dropping_examples():
    rows = [{"duration": duration} for duration in (1, 2, 3, 4, 5)]

    batches = _batches(rows, batch_size=4, seed=None)

    assert sorted(len(batch) for batch in batches) == [2, 3]
    assert [row for batch in batches for row in batch] == rows


def test_resume_uses_existing_run_directory_and_rejects_mismatched_run_id(tmp_path):
    data_root = tmp_path / "prepared"
    run_dir = data_root / "runs" / "resume-me"
    checkpoint = run_dir / "checkpoints" / "step-0001.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    (run_dir / "config.json").write_text("{}", encoding="utf-8")

    run_id, resolved_dir, is_resuming = _resolve_run_directory(
        data_root, None, checkpoint
    )

    assert (run_id, resolved_dir, is_resuming) == ("resume-me", run_dir, True)
    with pytest.raises(ValueError, match="belongs to run"):
        _resolve_run_directory(data_root, "different-run", checkpoint)


def test_training_rejects_a_dataset_revision_mismatch():
    with pytest.raises(RuntimeError, match="differs from the pinned configuration"):
        _check_dataset_revision("pinned-commit", "different-commit")
    _check_dataset_revision("pinned-commit", "pinned-commit")
    _check_dataset_revision("pinned-commit", "local-unverified")


def test_masked_mean_pool_preserves_1024_dimension_and_masks_padding():
    encoded = torch.ones(2, 1024, 4)
    encoded[:, :, 2:] = 99
    lengths = torch.tensor([2, 4])

    pooled = masked_mean_pool(encoded, lengths, embedding_dim=1024)

    assert pooled.shape == (2, 1024)
    assert torch.allclose(pooled.norm(dim=1), torch.ones(2))
    assert torch.allclose(pooled[0], pooled[1])


def test_symmetric_info_nce_prefers_matching_pairs():
    audio = torch.eye(4)
    text = torch.eye(4)

    matched_loss = symmetric_info_nce(audio, text, temperature=0.07)
    mismatched_loss = symmetric_info_nce(audio, text.roll(1, dims=0), temperature=0.07)

    assert matched_loss < mismatched_loss


def test_symmetric_info_nce_requires_negative_pairs():
    with pytest.raises(ValueError, match="at least two"):
        symmetric_info_nce(torch.ones(1, 4), torch.ones(1, 4), temperature=0.07)


def test_symmetric_info_nce_treats_duplicate_transcripts_as_positives():
    audio = torch.eye(3)
    text = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rows = [
        {"text": "same", "source_audio_sha256": "audio-a"},
        {"text": "same", "source_audio_sha256": "audio-b"},
        {"text": "different", "source_audio_sha256": "audio-c"},
    ]
    positive_mask = _positive_pair_mask(rows, torch.device("cpu"))

    duplicate_aware_loss = symmetric_info_nce(
        audio, text, temperature=0.07, positive_mask=positive_mask
    )
    diagonal_only_loss = symmetric_info_nce(audio, text, temperature=0.07)

    assert positive_mask.tolist() == [
        [True, True, False],
        [True, True, False],
        [False, False, True],
    ]
    assert duplicate_aware_loss < diagonal_only_loss


def test_audio_preprocessing_writes_readable_16khz_mono_flac(tmp_path):
    source = np.sin(np.linspace(0, 6 * np.pi, 800, dtype=np.float32))[:, None]
    stream = io.BytesIO()
    sf.write(stream, source, 8000, format="WAV", subtype="PCM_16")

    pcm16, source_rate, source_format, _ = _read_audio(stream.getvalue())
    destination = tmp_path / "prepared.flac"
    _write_flac(pcm16, destination)
    info = sf.info(destination)

    assert source_rate == 8000
    assert source_format == "WAV"
    assert info.samplerate == 16000
    assert info.channels == 1
    assert info.format == "FLAC"
