"""Reference-free candidate aggregation methods for Round 21.

All methods return scores for every candidate.  Ties are resolved by the
lowest candidate index so that results are stable across platforms.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class AggregationResult:
    selected_index: int
    scores: np.ndarray
    confidence: float
    top1_top2_margin: float


def _finish(scores: np.ndarray) -> AggregationResult:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Candidate scores must be a nonempty finite vector.")
    order = np.argsort(-values, kind="stable")
    margin = float(values[order[0]] - values[order[1]]) if len(order) > 1 else float("inf")
    scale = float(np.max(values) - np.min(values))
    confidence = margin / scale if scale > 0 else 0.0
    return AggregationResult(int(order[0]), values, float(confidence), margin)


def _similarities(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
) -> np.ndarray:
    teachers = np.asarray(teacher_embeddings, dtype=np.float64)
    candidates = np.asarray(candidate_embeddings, dtype=np.float64)
    if teachers.ndim != 2 or candidates.ndim != 2:
        raise ValueError("Teacher and candidate embeddings must be matrices.")
    if not len(teachers) or not len(candidates) or teachers.shape[1] != candidates.shape[1]:
        raise ValueError("Teacher and candidate embedding dimensions do not match.")
    if not np.isfinite(teachers).all() or not np.isfinite(candidates).all():
        raise ValueError("Embeddings must be finite.")
    return teachers @ candidates.T


def mean_embedding(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    if teacher_weights is None:
        scores = similarities.mean(axis=0)
    else:
        weights = _weights(teacher_weights, len(similarities))
        scores = weights @ similarities
    return _finish(scores)


def majority_voting(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    picks = similarities.argmax(axis=1)
    weights = (
        np.ones(len(picks), dtype=np.float64)
        if teacher_weights is None
        else _weights(teacher_weights, len(picks), normalize=False)
    )
    return _finish(np.bincount(picks, weights=weights, minlength=similarities.shape[1]))


def soft_voting(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    temperature: float,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite.")
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    logits = similarities / temperature
    logits -= logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    weights = (
        np.full(len(similarities), 1 / len(similarities))
        if teacher_weights is None
        else _weights(teacher_weights, len(similarities))
    )
    return _finish(weights @ probabilities)


def borda_count(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    order = np.argsort(-similarities, axis=1, kind="stable")
    points = np.empty_like(similarities)
    rows = np.arange(len(similarities))[:, None]
    points[rows, order] = np.arange(similarities.shape[1] - 1, -1, -1)
    weights = (
        np.full(len(similarities), 1 / len(similarities))
        if teacher_weights is None
        else _weights(teacher_weights, len(similarities))
    )
    return _finish(weights @ points)


def reciprocal_rank_fusion(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    rank_constant: float = 60.0,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    if not np.isfinite(rank_constant) or rank_constant < 0:
        raise ValueError("rank_constant must be finite and nonnegative.")
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    order = np.argsort(-similarities, axis=1, kind="stable")
    ranks = np.empty_like(similarities)
    rows = np.arange(len(similarities))[:, None]
    ranks[rows, order] = np.arange(1, similarities.shape[1] + 1)
    contributions = 1.0 / (rank_constant + ranks)
    weights = (
        np.full(len(similarities), 1 / len(similarities))
        if teacher_weights is None
        else _weights(teacher_weights, len(similarities))
    )
    return _finish(weights @ contributions)


def cosine_mbr(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    """Cosine MBR.

    For L2-normalized embeddings this score is
    mean_t <teacher_t, candidate>, exactly the mean-embedding score.  It is
    exposed for verification, not presented as a distinct method.
    """
    return mean_embedding(teacher_embeddings, candidate_embeddings, teacher_weights)


def utility_mbr(
    teacher_candidate_utilities: np.ndarray,
    teacher_weights: Optional[np.ndarray] = None,
) -> AggregationResult:
    utilities = np.asarray(teacher_candidate_utilities, dtype=np.float64)
    if utilities.ndim != 2 or not utilities.size or not np.isfinite(utilities).all():
        raise ValueError("Utilities must be a nonempty finite [teachers, candidates] matrix.")
    weights = (
        np.full(len(utilities), 1 / len(utilities))
        if teacher_weights is None
        else _weights(teacher_weights, len(utilities))
    )
    return _finish(weights @ utilities)


def confidence_weighted(
    teacher_embeddings: np.ndarray,
    candidate_embeddings: np.ndarray,
) -> AggregationResult:
    similarities = _similarities(teacher_embeddings, candidate_embeddings)
    if similarities.shape[1] == 1:
        weights = np.ones(len(similarities))
    else:
        top_two = np.partition(similarities, -2, axis=1)[:, -2:]
        weights = top_two[:, 1] - top_two[:, 0]
        if weights.sum() <= 0:
            weights = np.ones(len(similarities))
    weights /= weights.sum()
    return _finish(weights @ similarities)


def candidate_self_consistency(candidate_embeddings: np.ndarray) -> AggregationResult:
    candidates = np.asarray(candidate_embeddings, dtype=np.float64)
    if candidates.ndim != 2 or not len(candidates) or not np.isfinite(candidates).all():
        raise ValueError("Candidate embeddings must be a nonempty finite matrix.")
    return _finish((candidates @ candidates.T).mean(axis=1))


def _weights(values: np.ndarray, count: int, normalize: bool = True) -> np.ndarray:
    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Teacher weights must be a finite nonnegative vector.")
    if weights.sum() <= 0:
        raise ValueError("At least one teacher weight must be positive.")
    return weights / weights.sum() if normalize else weights
