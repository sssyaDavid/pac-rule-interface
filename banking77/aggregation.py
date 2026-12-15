"""Noiseless aggregation for BANKING77 teacher predictions.

Primary method is majority voting. Ties break to the lowest class index
unless an explicit alternative is requested.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def _as_valid(labels: Sequence[int | None]) -> list[int]:
    return [int(x) for x in labels if x is not None]


def majority_vote(
    labels: Sequence[int | None],
    n_classes: int,
    tie_break: str = "lowest_index",
    seed: int = 0,
) -> tuple[int, dict]:
    valid = _as_valid(labels)
    if not valid:
        return 0, {
            "support": 0,
            "margin": 0.0,
            "invalid": True,
            "distinct": 0,
            "tie_break": tie_break,
        }
    counts = np.bincount(valid, minlength=n_classes)
    top = int(counts.max())
    tied = np.flatnonzero(counts == top)
    if tie_break == "lowest_index":
        pick = int(tied[0])
    elif tie_break == "highest_index":
        pick = int(tied[-1])
    elif tie_break == "random":
        pick = int(np.random.default_rng(seed).choice(tied))
    else:
        raise ValueError(f"Unknown tie-break rule: {tie_break}")
    ordered = np.sort(counts)
    margin = float(ordered[-1] - ordered[-2]) if len(ordered) > 1 else float(ordered[-1])
    return pick, {
        "support": top,
        "margin": margin,
        "invalid": False,
        "distinct": int(np.count_nonzero(counts)),
        "tie_break": tie_break,
        "tied_classes": [int(x) for x in tied],
    }


def majority_vote_random_tie(
    labels: Sequence[int | None],
    n_classes: int,
    seed: int,
) -> int:
    pick, _ = majority_vote(labels, n_classes, tie_break="random", seed=seed)
    return pick


def mean_probability(probs: np.ndarray) -> tuple[int, np.ndarray]:
    values = np.asarray(probs, dtype=np.float64)
    if values.ndim != 2 or not len(values):
        raise ValueError("Probability matrix must be teachers x classes.")
    mean = values.mean(axis=0)
    return int(np.argmax(mean)), mean


def mean_logits(logits: np.ndarray) -> tuple[int, np.ndarray]:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not len(values):
        raise ValueError("Logit matrix must be teachers x classes.")
    mean = values.mean(axis=0)
    return int(np.argmax(mean)), mean


def consensus_only(world_preds: Sequence[int]) -> tuple[int | None, bool]:
    values = [int(v) for v in world_preds]
    if values and all(v == values[0] for v in values):
        return int(values[0]), True
    return None, False


def consensus_or_fallback(
    world_preds: Sequence[int],
    public_fallback: int,
) -> tuple[int, bool]:
    pick, agreed = consensus_only(world_preds)
    if agreed and pick is not None:
        return int(pick), True
    return int(public_fallback), False


def mix_teacher_labels(
    mask: Sequence[int],
    private_labels: Sequence[int | None],
    public_labels: Sequence[int | None],
) -> list[int | None]:
    if not (len(mask) == len(private_labels) == len(public_labels)):
        raise ValueError("Mask and teacher label lists must have the same length.")
    out = []
    for bit, priv, pub in zip(mask, private_labels, public_labels):
        out.append(priv if int(bit) else pub)
    return out


def mix_teacher_matrix(
    mask: Sequence[int],
    private: np.ndarray,
    public: np.ndarray,
) -> np.ndarray:
    bits = np.asarray(mask, dtype=bool)[:, None]
    private = np.asarray(private)
    public = np.asarray(public)
    if private.shape != public.shape or private.shape[0] != len(mask):
        raise ValueError("Teacher matrices must align with the membership mask.")
    return np.where(bits, private, public)


def random_prediction(n_classes: int, seed: int) -> int:
    if n_classes < 1:
        raise ValueError("n_classes must be positive.")
    return int(np.random.default_rng(seed).integers(0, n_classes))


def prior_mean_vote(world_preds: Sequence[int], n_classes: int) -> tuple[int, dict]:
    """Diagnostic reference: majority over world predictions, not a public baseline."""
    return majority_vote(list(world_preds), n_classes)


def full_information_vote(
    private_labels: Sequence[int | None],
    public_labels: Sequence[int | None],
    n_classes: int,
) -> tuple[int, dict]:
    return majority_vote(list(private_labels) + list(public_labels), n_classes)


def single_teacher(labels: Sequence[int | None], index: int = 0) -> int | None:
    if not labels:
        return None
    return labels[int(index)]
