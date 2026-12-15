"""Finite-world enumeration and replacement-world utilities."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Sequence

import numpy as np

try:
    from .aggregation import (
        consensus_only,
        consensus_or_fallback,
        majority_vote,
        mix_teacher_labels,
        prior_mean_vote,
    )
except ImportError:
    from aggregation import (
        consensus_only,
        consensus_or_fallback,
        majority_vote,
        mix_teacher_labels,
        prior_mean_vote,
    )


def worlds_for_ratio(teachers: int, private_count: int) -> list[list[int]]:
    if teachers < 1:
        raise ValueError("teachers must be positive.")
    if private_count < 0 or private_count > teachers:
        raise ValueError("Invalid private_count.")
    worlds = []
    for chosen in combinations(range(teachers), private_count):
        mask = [0] * teachers
        for index in chosen:
            mask[index] = 1
        worlds.append(mask)
    expected = math.comb(teachers, private_count)
    if len(worlds) != expected:
        raise AssertionError("World enumeration size mismatch.")
    if len({tuple(mask) for mask in worlds}) != expected:
        raise AssertionError("World enumeration produced duplicate masks.")
    return worlds


def balanced_half_private_worlds(teachers: int = 8) -> list[list[int]]:
    """Enumerate every world with exactly teachers/2 private slots."""
    if teachers % 2:
        raise ValueError("Balanced worlds require an even teacher count.")
    worlds = worlds_for_ratio(teachers, teachers // 2)
    if teachers == 8 and len(worlds) != 70:
        raise AssertionError("Eight teachers at 50% must enumerate C(8,4)=70 worlds.")
    return worlds


def replacement_worlds(teachers: int = 8) -> dict[str, list[list[int]]]:
    """Exact enumeration at 0/25/50/75/100 percent private teachers."""
    mapping = {}
    for ratio in (0, 25, 50, 75, 100):
        count = int(round(teachers * ratio / 100.0))
        mapping[str(ratio)] = worlds_for_ratio(teachers, count)
    if teachers == 8:
        if len(mapping["50"]) != 70:
            raise AssertionError("Eight teachers at 50% must enumerate 70 worlds.")
        if len(mapping["25"]) != 28 or len(mapping["75"]) != 28:
            raise AssertionError("Eight teachers at 25/75 must enumerate 28 worlds.")
    return mapping


def expected_accuracy(preds: Sequence[int], gold: int) -> float:
    if not preds:
        raise ValueError("Cannot average an empty prediction list.")
    return float(np.mean([int(int(p) == int(gold)) for p in preds]))


def prediction_entropy(preds: Sequence[int]) -> float:
    values, counts = np.unique(np.asarray(list(preds), dtype=np.int64), return_counts=True)
    probs = counts / counts.sum()
    return float(-(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum())


def replacement_curve_labels(
    private_labels: list[int | None],
    public_labels: list[int | None],
    n_classes: int,
    ratios: tuple[int, ...] = (0, 25, 50, 75, 100),
) -> dict[str, dict]:
    teachers = len(private_labels)
    out = {}
    worlds = replacement_worlds(teachers)
    for ratio in ratios:
        masks = worlds[str(ratio)]
        preds = []
        for mask in masks:
            mixed = mix_teacher_labels(mask, private_labels, public_labels)
            pred, meta = majority_vote(mixed, n_classes)
            preds.append(pred)
        values, counts = np.unique(preds, return_counts=True)
        out[str(ratio)] = {
            "accuracy_indicator_mean_needs_gold": True,
            "predictions": preds,
            "worlds": len(masks),
            "distinct_predictions": int(len(values)),
            "entropy": prediction_entropy(preds),
            "majority_prediction": int(values[int(counts.argmax())]),
            "consensus": bool(len(values) == 1),
        }
    return out


def world_prediction_summary(
    private_labels: Sequence[int | None],
    public_labels: Sequence[int | None],
    n_classes: int,
    gold: int,
    public_fallback: int,
    tie_break: str = "lowest_index",
    seed: int = 0,
) -> dict:
    teachers = len(private_labels)
    worlds = replacement_worlds(teachers)
    out = {}
    for ratio, masks in worlds.items():
        preds = []
        supports = []
        margins = []
        for mask in masks:
            mixed = mix_teacher_labels(mask, private_labels, public_labels)
            pred, meta = majority_vote(mixed, n_classes, tie_break=tie_break, seed=seed)
            preds.append(pred)
            supports.append(meta["support"])
            margins.append(meta["margin"])
        consensus_pred, agreed = consensus_only(preds)
        fallback_pred, _ = consensus_or_fallback(preds, public_fallback)
        prior_pred, prior_meta = prior_mean_vote(preds, n_classes)
        values, counts = np.unique(preds, return_counts=True)
        out[ratio] = {
            "worlds": len(masks),
            "predictions": preds,
            "expected_accuracy": expected_accuracy(preds, gold),
            "correct_prediction_probability": expected_accuracy(preds, gold),
            "distinct_predictions": int(len(values)),
            "entropy": prediction_entropy(preds),
            "majority_prediction": int(prior_pred),
            "majority_support": int(prior_meta["support"]),
            "mean_vote_support": float(np.mean(supports)),
            "mean_vote_margin": float(np.mean(margins)),
            "top1_top2_margin": float(np.mean(margins)),
            "consensus": bool(agreed),
            "consensus_prediction": consensus_pred,
            "consensus_fallback_prediction": int(fallback_pred),
            "world_disagreement": bool(not agreed),
            "public_private_disagreement": bool(
                majority_vote(public_labels, n_classes)[0]
                != majority_vote(private_labels, n_classes)[0]
            ),
        }
    return out


def disagreement_partition(
    consensus: bool,
    public_correct: bool,
    private_correct: bool,
    replacement_correct_prob: float,
) -> str:
    if consensus:
        return "A_consensus"
    if (not public_correct) and replacement_correct_prob > 0:
        return "C_public_wrong_private_world_can_correct"
    if public_correct and ((not private_correct) or replacement_correct_prob < 1):
        return "D_private_hurts"
    return "B_disputed"
