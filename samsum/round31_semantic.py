"""Semantic Bayes risk and semantic value of information for Round 31."""
from __future__ import annotations

import math

import numpy as np

import round28_core as C28
import round30_core as C30
import round31_core as C


def bayes_semantic_risk(q, kernel):
    return float(1.0 - np.max(kernel @ q))


def estimate_svoi(data, query, budget, n_mc, rng):
    picks_w = data["picks"][query]
    values = data["onehot"][query]
    kernel = data["kernel"][query]
    log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    post = C30.posterior_from_log(log_post)
    q = C30.winner_distribution(post, picks_w)
    r0 = bayes_semantic_risk(q, kernel)
    if budget <= 0 or np.all(values == values[0]):
        return {"svoi": 0.0, "risk_prior": r0}
    risks = []
    for _ in range(n_mc):
        s = int(rng.choice(C.N_WORLDS, p=post))
        released, new_log, paid, rank = C28.pac_step_diag(values, log_post, s, budget, rng)
        new_log = C30.normalize_log_posterior(new_log)
        q_new = C30.winner_distribution(C30.posterior_from_log(new_log), picks_w)
        risks.append(bayes_semantic_risk(q_new, kernel))
    return {"svoi": float(r0 - np.mean(risks)), "risk_prior": r0, "risk_post": float(np.mean(risks))}
