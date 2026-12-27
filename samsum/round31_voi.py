"""Value-of-information estimation and budget optimization for Round 31.

VOI uses the prior predictive distribution. It never reads the hidden true world
of an evaluation session, references, or ROUGE.
"""
from __future__ import annotations

import math

import numpy as np

import round28_core as C28
import round30_core as C30
import round31_core as C


def estimate_query_voi(data, query, budget, n_mc, rng, log_post=None):
    """Return VOI, change probability, and the low-variance gain estimate."""
    picks_w = data["picks"][query]
    values = data["onehot"][query]
    if log_post is None:
        log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
    post = C30.posterior_from_log(log_post)
    q = C30.winner_distribution(post, picks_w)
    a_prior = int(np.argmax(q))
    if budget <= 0 or np.all(values == values[0]) or n_mc <= 0:
        return {"voi": 0.0, "change_prob": 0.0, "a_prior": a_prior, "prior_acc": float(q.max())}
    gains = np.zeros(n_mc)
    changes = 0
    for i in range(n_mc):
        s = int(rng.choice(C.N_WORLDS, p=post))
        released, new_log, paid, rank = C28.pac_step_diag(values, log_post, s, budget, rng)
        new_log = C30.normalize_log_posterior(new_log)
        q_new = C30.winner_distribution(C30.posterior_from_log(new_log), picks_w)
        gains[i] = float(q_new.max() - q_new[a_prior])
        if int(np.argmax(q_new)) != a_prior:
            changes += 1
    return {
        "voi": float(gains.mean()),
        "change_prob": changes / n_mc,
        "a_prior": a_prior,
        "prior_acc": float(q.max()),
        "gain_min": float(gains.min()),
    }


def voi_curve(data, query, budgets, n_mc, rng):
    rows = []
    for b in budgets:
        rec = estimate_query_voi(data, query, float(b), n_mc, rng)
        rec["budget"] = float(b)
        rec["voi_per_budget"] = rec["voi"] / b if b > 0 else 0.0
        rows.append(rec)
    return rows


def two_winner_analytic_voi(picks_w, budget, n_grid=41):
    """Numerical 1-D check for a two-winner query under the initial uniform prior.

    The two one-hot outputs differ by a single direction. This integrates the
    Gaussian observation on that coordinate and returns the predictive VOI.
    """
    stats = C.winner_stats(picks_w)
    if stats["winner_count"] != 2 or budget <= 0:
        return None
    winners = np.flatnonzero(np.bincount(picks_w, minlength=C.N_CANDIDATES))
    # Reduce worlds to the winner label.
    label = (picks_w == winners[1]).astype(np.float64)
    p1 = float(label.mean())
    p0 = 1.0 - p1
    # Output coordinate: 0 or 1. Variance of the label under uniform worlds.
    var = p0 * p1
    # PAC 1-D calibration: sigma^2 = lambda / (2b) with lambda = var, because
    # sqrt(lambda) * sqrt(lambda) / (2b) = lambda / (2b).
    sigma2 = var / (2.0 * budget)
    sigma = math.sqrt(max(sigma2, 1e-18))
    # Prior predictive: draw label, observe N(label, sigma^2), update.
    # Use Gauss-Hermite on the observation noise.
    xs, ws = np.polynomial.hermite.hermgauss(n_grid)
    # hermgauss integrates exp(-x^2) f(x); normal density uses z = sqrt(2) sigma x
    voi = 0.0
    prior_acc = max(p0, p1)
    a_prior = 0 if p0 >= p1 else 1
    for lab, p_lab in ((0.0, p0), (1.0, p1)):
        for x, w in zip(xs, ws):
            y = lab + math.sqrt(2.0) * sigma * x
            # likelihood
            ll0 = -0.5 * ((y - 0.0) / sigma) ** 2
            ll1 = -0.5 * ((y - 1.0) / sigma) ** 2
            m = max(ll0, ll1)
            u0 = p0 * math.exp(ll0 - m)
            u1 = p1 * math.exp(ll1 - m)
            z = u0 + u1
            q0, q1 = u0 / z, u1 / z
            gain = (max(q0, q1) - (q0 if a_prior == 0 else q1))
            voi += p_lab * (w / math.sqrt(math.pi)) * gain
    return {"voi": float(voi), "prior_acc": prior_acc, "sigma": sigma, "p1": p1}


def allocate_proportional(weights, total_budget, active_mask):
    weights = np.asarray(weights, dtype=np.float64).copy()
    weights[~active_mask] = 0.0
    if weights.sum() <= 1e-15:
        budgets = np.zeros_like(weights)
        n = int(active_mask.sum())
        if n:
            budgets[active_mask] = total_budget / n
        return budgets, True
    return total_budget * weights / weights.sum(), False


def dp_allocate(values, total_units):
    """values[q, u] = objective at u units. Maximize sum subject to sum u <= total_units."""
    values = np.asarray(values, dtype=np.float64)
    nq, n_u = values.shape
    total_units = int(total_units)
    neg = -1e100
    dp = np.full((nq + 1, total_units + 1), neg)
    choice = np.zeros((nq + 1, total_units + 1), dtype=int)
    dp[0, 0] = 0.0
    for q in range(nq):
        for used in range(total_units + 1):
            if dp[q, used] <= neg / 2:
                continue
            for u in range(n_u):
                if used + u <= total_units:
                    cand = dp[q, used] + values[q, u]
                    if cand > dp[q + 1, used + u]:
                        dp[q + 1, used + u] = cand
                        choice[q + 1, used + u] = u
    end = int(np.argmax(dp[nq]))
    alloc = np.zeros(nq, dtype=int)
    used = end
    for q in range(nq, 0, -1):
        u = int(choice[q, used])
        alloc[q - 1] = u
        used -= u
    return alloc, float(dp[nq, end])


def greedy_allocate(values, total_units):
    values = np.asarray(values, dtype=np.float64)
    nq, n_u = values.shape
    alloc = np.zeros(nq, dtype=int)
    used = 0
    while used < total_units:
        best = None
        best_gain = 0.0
        for q in range(nq):
            if alloc[q] + 1 >= n_u:
                continue
            gain = values[q, alloc[q] + 1] - values[q, alloc[q]]
            if gain > best_gain:
                best_gain = gain
                best = q
        if best is None:
            break
        alloc[best] += 1
        used += 1
    return alloc
