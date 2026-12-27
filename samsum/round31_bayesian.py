"""Round 31 dynamic one-hot PAC simulation with corrected change accounting."""
from __future__ import annotations

import math

import numpy as np

import round28_core as C28
import round30_core as C30
import round30_semantic as S30
import round31_core as C


def simulate_session(data, world, budgets, rng, query_ids, decode_semantic=True):
    query_ids = np.asarray(query_ids, dtype=int)
    nq = len(query_ids)
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    out = {k: np.zeros(nq, dtype=np.int16) for k in (
        "noisy_argmax", "history_map", "full_map", "semantic_mbr", "text_map",
        "expected_esa", "prior_modal", "prior_semantic")}
    diag_keys = (
        "id_change", "text_change", "semantic_change",
        "correct_to_correct", "correct_to_wrong", "wrong_to_correct", "wrong_to_wrong",
        "history_fid", "full_fid", "prior_fid",
    )
    diag = {k: np.zeros(nq) for k in diag_keys}
    charged = np.zeros(nq)
    for i, q in enumerate(query_ids):
        values = data["onehot"][q]
        picks_w = data["picks"][q]
        b = float(budgets[i])
        hist_post = C30.posterior_from_log(log_post)
        q_hist = C30.winner_distribution(hist_post, picks_w)
        history = C30.map_from_q(q_hist)
        prior_counts = np.bincount(picks_w, minlength=C.N_CANDIDATES)
        prior_modal = int(np.argmax(prior_counts))
        prior_sem = S30.prior_semantic_mbr(picks_w, data["kernel"][q])
        unanimous = bool(np.all(values == values[0]))
        if unanimous:
            released = values[0]
        elif b <= 0:
            released = None
        else:
            released, log_post, paid, rank = C28.pac_step_diag(values, log_post, int(world), b, rng)
            log_post = C30.normalize_log_posterior(log_post)
            charged[i] = b if paid else 0.0
        full_post = C30.posterior_from_log(log_post)
        q_full = C30.winner_distribution(full_post, picks_w)
        full = C30.map_from_q(q_full)
        noisy = int(np.argmax(released)) if released is not None else history
        semantic = C30.semantic_mbr(q_full, data["kernel"][q]) if decode_semantic else full
        text_pick = C30.exact_text_aggregate(q_full, data["cands"][q])
        esa = C30.expected_esa_utility(full_post, data["inner"][q])
        out["noisy_argmax"][i] = noisy
        out["history_map"][i] = history
        out["full_map"][i] = full
        out["semantic_mbr"][i] = semantic
        out["text_map"][i] = text_pick
        out["expected_esa"][i] = esa
        out["prior_modal"][i] = prior_modal
        out["prior_semantic"][i] = prior_sem
        true = int(picks_w[world])
        texts = data["cands"][q]
        sem_changed = float(history != full and (data["cand"][q, history] @ data["cand"][q, full]) < 1.0 - 1e-6)
        ch = C.classify_change(history, full, true, texts[history], texts[full], texts[true], sem_changed)
        for k, v in ch.items():
            diag[k][i] = v
        diag["history_fid"][i] = float(history == true)
        diag["full_fid"][i] = float(full == true)
        diag["prior_fid"][i] = float(prior_modal == true)
    return out, charged, diag


def simulate_mean(data, world, budget, rng, query_ids):
    query_ids = np.asarray(query_ids, dtype=int)
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    picks = np.zeros(len(query_ids), dtype=np.int16)
    for i, q in enumerate(query_ids):
        released, log_post, paid, rank = C28.pac_step_diag(
            data["worlds"]["means"][q], log_post, int(world), budget, rng)
        log_post = C30.normalize_log_posterior(log_post)
        picks[i] = int((data["cand"][q] @ released).argmax())
    return picks
