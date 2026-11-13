"""Embedding integrity, semantic-pair, retrieval, and robustness measurements."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

PAIR_RELATIONS = {
    "same_meaning_different_wording",
    "semantically_related",
    "semantically_unrelated",
    "similar_wording_different_meaning",
    "negation_or_contextual_contrast",
}


def _matrix(vectors: np.ndarray) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Embeddings must be a non-empty 2-D matrix.")
    return matrix


def _unit(vectors: np.ndarray) -> np.ndarray:
    matrix = _matrix(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 0)


def embedding_integrity(
    vectors: np.ndarray,
    utterance_ids: list[str] | None = None,
    seed: int = 0,
    max_pairwise_samples: int = 5000,
) -> dict[str, Any]:
    matrix = _matrix(vectors)
    finite_rows = np.isfinite(matrix).all(axis=1)
    norms = np.linalg.norm(np.where(np.isfinite(matrix), matrix, 0.0), axis=1)
    nonfinite_count = int((~np.isfinite(matrix)).sum())
    zero_rows = int((finite_rows & (norms <= 1e-12)).sum())
    safe = np.where(np.isfinite(matrix), matrix, 0.0)
    variances = safe.var(axis=0)
    if len(matrix) < 2:
        pairwise = np.array([], dtype=np.float64)
    else:
        normalized = _unit(safe)
        rng = np.random.default_rng(seed)
        count = min(max_pairwise_samples, len(matrix) * (len(matrix) - 1) // 2)
        left = rng.integers(0, len(matrix), size=count)
        right = rng.integers(0, len(matrix), size=count)
        valid = left != right
        pairwise = np.sum(normalized[left[valid]] * normalized[right[valid]], axis=1)
    report = {
        "examples": len(matrix),
        "dimension": matrix.shape[1],
        "nonfinite_values": nonfinite_count,
        "nonfinite_rows": int((~finite_rows).sum()),
        "zero_vectors": zero_rows,
        "norm": _distribution(norms),
        "per_dimension_variance": _distribution(variances),
        "dimensions_with_near_zero_variance": int((variances < 1e-10).sum()),
        "pairwise_cosine_sample": _distribution(pairwise),
        "pairwise_sample_count": int(pairwise.size),
        "possible_embedding_collapse": bool(
            len(matrix) > 1 and (variances < 1e-10).sum() == matrix.shape[1]
        ),
    }
    if utterance_ids is not None and len(utterance_ids) != len(matrix):
        raise ValueError("utterance_ids length does not match embedding rows.")
    return report


def _distribution(values: np.ndarray) -> dict[str, float | None]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if not values.size:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "min": float(values.min()),
        "max": float(values.max()),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
    }


def semantic_pair_metrics(
    vectors: np.ndarray,
    utterance_ids: list[str],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    matrix = _matrix(vectors)
    if len(utterance_ids) != len(matrix):
        raise ValueError("utterance_ids length does not match embedding rows.")
    index = {utterance_id: row for row, utterance_id in enumerate(utterance_ids)}
    if len(index) != len(utterance_ids):
        raise ValueError("utterance_ids must be unique.")
    normalized = _unit(matrix)
    scores: dict[str, list[float]] = defaultdict(list)
    seen = set()
    for pair in pairs:
        left_id, right_id = pair.get("left_id"), pair.get("right_id")
        relation = pair.get("relation")
        if relation not in PAIR_RELATIONS:
            raise ValueError(f"Unsupported semantic pair relation: {relation!r}")
        if pair.get("review_status") != "human_reviewed":
            raise ValueError("Semantic pairs must be marked human_reviewed.")
        if int(pair.get("annotator_count", 0)) < 2:
            raise ValueError("Semantic pairs require at least two annotators.")
        confidence = pair.get("confidence")
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not np.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError("Semantic-pair confidence must be in [0,1].")
        if confidence < 0.8:
            raise ValueError("Semantic-pair confidence must be at least 0.8.")
        if left_id not in index or right_id not in index:
            raise ValueError(f"Semantic pair references missing utterance: {pair}")
        key = (left_id, right_id, relation)
        if key in seen:
            raise ValueError(f"Duplicate semantic pair: {key}")
        seen.add(key)
        score = float(
            normalized[index[left_id]] @ normalized[index[right_id]]
        )
        scores[relation].append(score)
    if not scores:
        raise ValueError("No semantic pairs were supplied.")
    result = {relation: _distribution(np.asarray(values)) for relation, values in scores.items()}
    positives = [
        score
        for relation, values in scores.items()
        if relation in {"same_meaning_different_wording", "semantically_related"}
        for score in values
    ]
    negatives = [
        score
        for relation, values in scores.items()
        if relation
        in {"semantically_unrelated", "similar_wording_different_meaning", "negation_or_contextual_contrast"}
        for score in values
    ]
    return {
        "pairs": sum(map(len, scores.values())),
        "by_relation": result,
        "positive_mean_cosine": float(np.mean(positives)) if positives else None,
        "negative_mean_cosine": float(np.mean(negatives)) if negatives else None,
        "positive_minus_negative_mean": (
            float(np.mean(positives) - np.mean(negatives))
            if positives and negatives
            else None
        ),
        "claim_limit": "Similarity is a proxy; human semantic annotations and review remain necessary.",
    }


def retrieval_metrics(
    audio_vectors: np.ndarray,
    text_vectors: np.ndarray,
    positive_mask: np.ndarray | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
    positive_keys: list[set[str]] | None = None,
    query_batch_size: int = 128,
) -> dict[str, Any]:
    audio = _unit(audio_vectors)
    text = _unit(text_vectors)
    if audio.shape[1] != text.shape[1]:
        raise ValueError("Audio and text embedding dimensions must match.")
    if positive_mask is None:
        if positive_keys is not None:
            if len(positive_keys) != len(audio) or len(positive_keys) != len(text):
                raise ValueError("positive_keys must match the audio/text row count.")
            if any(not keys for keys in positive_keys):
                raise ValueError("Each paired retrieval row must have a positive key.")
            audio_to_text = _retrieval_by_keys(
                audio, text, positive_keys, ks, query_batch_size
            )
            text_to_audio = _retrieval_by_keys(
                text, audio, positive_keys, ks, query_batch_size
            )
            return {
                "audio_to_text": audio_to_text,
                "text_to_audio": text_to_audio,
                "queries": {"audio": len(audio), "text": len(text)},
                "positive_rule": "A pair is positive when its supplied key sets intersect.",
            }
        if len(audio) != len(text):
            raise ValueError("Paired retrieval requires same-sized inputs or positive metadata.")
        return {
            "audio_to_text": _retrieval_direction(
                audio, text, None, ks, query_batch_size
            ),
            "text_to_audio": _retrieval_direction(
                text, audio, None, ks, query_batch_size
            ),
            "queries": {"audio": len(audio), "text": len(text)},
        }
    positives = np.asarray(positive_mask, dtype=bool)
    if positives.shape != (len(audio), len(text)):
        raise ValueError("positive_mask must have shape (audio_count, text_count).")
    if np.any(~positives.any(axis=1)) or np.any(~positives.any(axis=0)):
        raise ValueError("Every retrieval query/candidate needs at least one positive.")
    result = {
        "audio_to_text": _retrieval_direction(
            audio, text, positives, ks, query_batch_size
        ),
        "text_to_audio": _retrieval_direction(
            text, audio, positives.T, ks, query_batch_size
        ),
        "queries": {"audio": len(audio), "text": len(text)},
    }
    return result


def _retrieval_by_keys(
    queries: np.ndarray,
    candidates: np.ndarray,
    keys: list[set[str]],
    ks: tuple[int, ...],
    query_batch_size: int,
) -> dict[str, Any]:
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be positive.")
    first_ranks = []
    for start in range(0, len(queries), query_batch_size):
        stop = min(start + query_batch_size, len(queries))
        positives = np.zeros((stop - start, len(candidates)), dtype=bool)
        for local_index, query_keys in enumerate(keys[start:stop]):
            positives[local_index] = [
                bool(query_keys.intersection(candidate_keys))
                for candidate_keys in keys
            ]
        if np.any(~positives.any(axis=1)):
            raise ValueError("A retrieval query has no positive candidate.")
        scores = queries[start:stop] @ candidates.T
        ranked_positive = np.take_along_axis(
            positives, np.argsort(-scores, axis=1), axis=1
        )
        first_ranks.extend((np.argmax(ranked_positive, axis=1) + 1).tolist())
    return _rank_report(np.asarray(first_ranks), len(candidates), ks)


def _retrieval_direction(
    queries: np.ndarray,
    candidates: np.ndarray,
    positives: np.ndarray | None,
    ks: tuple[int, ...],
    query_batch_size: int,
) -> dict[str, Any]:
    if query_batch_size <= 0:
        raise ValueError("query_batch_size must be positive.")
    first_ranks = []
    for start in range(0, len(queries), query_batch_size):
        stop = min(start + query_batch_size, len(queries))
        scores = queries[start:stop] @ candidates.T
        if positives is None:
            rows = np.arange(stop - start)
            cols = np.arange(start, stop)
            batch_positives = np.zeros_like(scores, dtype=bool)
            batch_positives[rows, cols] = True
        else:
            batch_positives = positives[start:stop]
            if np.any(~batch_positives.any(axis=1)):
                raise ValueError("A retrieval query has no positive candidate.")
        order = np.argsort(-scores, axis=1)
        ranked_positive = np.take_along_axis(batch_positives, order, axis=1)
        first_ranks.extend((np.argmax(ranked_positive, axis=1) + 1).tolist())
    return _rank_report(np.asarray(first_ranks), len(candidates), ks)


def _rank_report(
    first_ranks: np.ndarray, candidate_count: int, ks: tuple[int, ...]
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "median_rank": float(np.median(first_ranks)),
        "mean_rank": float(np.mean(first_ranks)),
    }
    for k in ks:
        result[f"recall_at_{k}"] = float(
            (first_ranks <= min(k, candidate_count)).mean()
        )
    return result


def grouped_integrity(
    vectors: np.ndarray,
    utterance_ids: list[str],
    labels: list[str],
) -> dict[str, Any]:
    matrix = _matrix(vectors)
    if len(utterance_ids) != len(matrix) or len(labels) != len(matrix):
        raise ValueError("IDs/labels must correspond one-to-one with embeddings.")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    return {
        label: {
            "count": len(indices),
            "integrity": embedding_integrity(matrix[indices], [utterance_ids[i] for i in indices]),
        }
        for label, indices in sorted(groups.items())
    }
