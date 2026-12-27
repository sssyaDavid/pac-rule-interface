"""Dynamic one-hot PAC trajectories and Bayesian / semantic decoders for Round 30."""
from __future__ import annotations

import math

import numpy as np

import round28_core as C28
import round30_core as C
import round30_semantic as S


def pac_noise_trace(values, log_posterior, budget) -> float:
    if budget <= 0 or np.all(values == values[0]):
        return 0.0
    singular, basis, centered = C28.pac_subspace(values, log_posterior)
    # trace(Sigma) = sum sigma_i^2 = (sum singular)^2 / (2 budget)
    s = float(np.maximum(singular, 0.0).sum())
    return float((s * s) / (2.0 * budget))


def simulate_onehot_session(data, world, budgets, rng, nq, hybrid_lambdas, collect_diag=True):
    """Run one dynamic one-hot PAC session and decode every query on the same trajectory.

    Decoding never receives the true world. The true world is used only by the PAC release.
    """
    picks = data["picks"][:nq]
    onehot = data["onehot"][:nq]
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    prior = np.full(C.N_WORLDS, 1.0 / C.N_WORLDS)
    out = {name: np.zeros(nq, dtype=np.int16) for name in (
        "noisy_argmax", "history_map", "full_map", "semantic_mbr", "semantic_mbr_winners",
        "expected_esa", "text_map", "prior_modal", "prior_semantic_mbr"
    )}
    for lam in hybrid_lambdas:
        out[f"hybrid_{lam:.2f}"] = np.zeros(nq, dtype=np.int16)
    charged = np.zeros(nq, dtype=np.float64)
    trace = np.zeros(nq, dtype=np.float64)
    diag = {
        "post_entropy": np.zeros(nq),
        "kl_prior_post": np.zeros(nq),
        "map_ne_noisy": np.zeros(nq),
        "map_ne_modal": np.zeros(nq),
        "obs_changed": np.zeros(nq),
        "change_correct": np.zeros(nq),
        "change_wrong": np.zeros(nq),
        "history_fid": np.zeros(nq),
        "full_fid": np.zeros(nq),
    }
    modal = C29_modal(picks)
    for q in range(nq):
        values = onehot[q]
        b = float(budgets[q])
        hist_post = C.posterior_from_log(log_post)
        q_hist = C.winner_distribution(hist_post, picks[q])
        out["history_map"][q] = C.map_from_q(q_hist)
        out["prior_modal"][q] = modal[q]
        out["prior_semantic_mbr"][q] = S.prior_semantic_mbr(picks[q], data["kernel"][q])
        unanimous = bool(np.all(values == values[0]))
        if unanimous:
            released = values[0]
            paid = False
            # posterior unchanged
        elif b <= 0:
            # Non-constant query with zero budget: do not release the true winner.
            released = None
            paid = False
        else:
            trace[q] = pac_noise_trace(values, log_post, b)
            released, log_post, paid, rank = C28.pac_step_diag(values, log_post, world, b, rng)
            log_post = C.normalize_log_posterior(log_post)
            charged[q] = b if paid else 0.0
        full_post = C.posterior_from_log(log_post)
        q_full = C.winner_distribution(full_post, picks[q])
        if released is None:
            # fall back to history-only decisions; no true-world access
            noisy = int(out["history_map"][q])
        else:
            noisy = int(np.argmax(released))
        out["noisy_argmax"][q] = noisy
        family = S.decode_semantic_family(
            q_full, data["kernel"][q], picks[q], full_post, data["inner"][q],
            data["cands"][q], hybrid_lambdas)
        out["full_map"][q] = family["map"]
        out["semantic_mbr"][q] = family["semantic_mbr"]
        out["semantic_mbr_winners"][q] = family["semantic_mbr_winners"]
        out["expected_esa"][q] = family["expected_esa"]
        out["text_map"][q] = family["text_map"]
        for lam in hybrid_lambdas:
            out[f"hybrid_{lam:.2f}"][q] = family[f"hybrid_{lam:.2f}"]
        if collect_diag:
            true = int(picks[q, world])
            diag["post_entropy"][q] = C.entropy(full_post)
            diag["kl_prior_post"][q] = C.kl_div(full_post, prior)
            diag["map_ne_noisy"][q] = float(out["full_map"][q] != noisy)
            diag["map_ne_modal"][q] = float(out["full_map"][q] != modal[q])
            changed = float(out["full_map"][q] != out["history_map"][q])
            diag["obs_changed"][q] = changed
            diag["history_fid"][q] = float(out["history_map"][q] == true)
            diag["full_fid"][q] = float(out["full_map"][q] == true)
            if changed:
                if out["full_map"][q] == true and out["history_map"][q] != true:
                    diag["change_correct"][q] = 1.0
                elif out["full_map"][q] != true:
                    diag["change_wrong"][q] = 1.0
    return out, charged, trace, diag


def C29_modal(picks_qw):
    nq = picks_qw.shape[0]
    modal = np.zeros(nq, dtype=np.int16)
    for q in range(nq):
        counts = np.bincount(picks_qw[q], minlength=C.N_CANDIDATES)
        modal[q] = int(np.argmax(counts))
    return modal


def simulate_mean_session(data, world, budget_per_query, rng, nq):
    means = data["worlds"]["means"][:nq]
    cand = data["cand"][:nq]
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    picks = np.zeros(nq, dtype=np.int16)
    for q in range(nq):
        released, log_post, paid, rank = C28.pac_step_diag(
            means[q], log_post, world, budget_per_query, rng)
        log_post = C.normalize_log_posterior(log_post)
        picks[q] = int((cand[q] @ released).argmax())
    return picks
