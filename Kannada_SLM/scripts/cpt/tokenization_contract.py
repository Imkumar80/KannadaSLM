"""Shared Lumma content-token and document-boundary contract for CPT."""

from __future__ import annotations

LUMMA_MODEL_ID = "FrontiersMind/Lumma-0.6B-Base"
LUMMA_MODEL_REVISION = "b7c0fcf5997614e74d629c5f4991d02b518e7959"
ENCODING_OPTIONS = {"truncation": False, "add_special_tokens": False}


def encode_content(tokenizer, text: str) -> list[int]:
    """Return content IDs using the scalar encoding used by corpus selection."""
    return list(tokenizer.encode(text, **ENCODING_OPTIONS))


def encode_content_batch(tokenizer, texts: list[str]) -> list[list[int]]:
    """Return content IDs using the training runner's batched tokenizer call."""
    encoded = tokenizer(list(texts), **ENCODING_OPTIONS)
    return [list(row) for row in encoded["input_ids"]]


def append_eos_once(input_ids: list[int], eos_token_id: int) -> list[int]:
    """Append one document boundary without counting it as content."""
    ids = list(input_ids)
    if not ids or ids[-1] != eos_token_id:
        ids.append(eos_token_id)
    return ids
