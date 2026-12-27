"""Semantic decoding helpers for Round 30. Uses public candidate geometry only."""
from __future__ import annotations

import numpy as np

import round30_core as C


def prior_winner_distribution(picks_w: np.ndarray) -> np.ndarray:
    counts = np.bincount(picks_w, minlength=C.N_CANDIDATES).astype(np.float64)
    return counts / counts.sum()


def decode_semantic_family(q, kernel, picks_w, posterior, scores_wk, texts, hybrid_lambdas):
    winners = np.flatnonzero(np.bincount(picks_w, minlength=C.N_CANDIDATES))
    out = {
        "map": C.map_from_q(q),
        "semantic_mbr": C.semantic_mbr(q, kernel),
        "semantic_mbr_winners": C.semantic_mbr(q, kernel, allowed=winners),
        "expected_esa": C.expected_esa_utility(posterior, scores_wk),
        "text_map": C.exact_text_aggregate(q, texts),
    }
    for lam in hybrid_lambdas:
        out[f"hybrid_{lam:.2f}"] = C.hybrid_decode(q, kernel, lam)
    return out


def prior_semantic_mbr(picks_w, kernel):
    q = prior_winner_distribution(picks_w)
    return C.semantic_mbr(q, kernel)
