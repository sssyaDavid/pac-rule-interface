"""Mutual-information constrained discrete candidate selection for Round 29."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

import round29_core as C


def _safe_channel_from_logits(log_q):
    log_q = log_q - logsumexp(log_q, axis=1, keepdims=True)
    q = np.exp(log_q)
    q = np.maximum(q, 0.0)
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-300)
    return q


def blahut_arimoto(distortion: np.ndarray, beta: float, prior=None, qbar0=None, n_iter=250, tol=1e-12):
    """q(j|s) ∝ qbar(j) exp(-beta d(s,j)). Returns channel, diagnostics."""
    dist = np.asarray(distortion, dtype=np.float64)
    nw, nk = dist.shape
    if prior is None:
        prior = np.full(nw, 1.0 / nw)
    if qbar0 is None:
        qbar = np.full(nk, 1.0 / nk)
    else:
        qbar = np.asarray(qbar0, dtype=np.float64).copy()
        qbar = np.maximum(qbar, 0.0)
        qbar /= max(qbar.sum(), 1e-300)
    last = None
    q = None
    for it in range(n_iter):
        log_q = np.log(np.maximum(qbar, 1e-300))[None, :] - beta * dist
        q = _safe_channel_from_logits(log_q)
        qbar_new = prior @ q
        delta = float(np.max(np.abs(qbar_new - qbar)))
        qbar = qbar_new
        if last is not None and delta < tol:
            return q, {"iters": it + 1, "converged": True, "delta": delta, "qbar": qbar}
        last = delta
    return q, {"iters": n_iter, "converged": delta < 1e-8, "delta": float(delta), "qbar": qbar}


def channel_mi(q, prior=None) -> float:
    return C.channel_mutual_information(q, prior)


def zero_mi_utility_channel(utility: np.ndarray, prior=None, allowed=None) -> np.ndarray:
    """World-independent channel maximizing expected utility: put mass on best mean action."""
    util = np.asarray(utility, dtype=np.float64)
    nw, nk = util.shape
    if prior is None:
        prior = np.full(nw, 1.0 / nw)
    mean_u = prior @ util
    if allowed is not None:
        mask = np.zeros(nk, dtype=bool)
        mask[np.asarray(allowed, dtype=int)] = True
        mean_u = np.where(mask, mean_u, -np.inf)
    j = int(np.argmax(mean_u))
    q = np.zeros((nw, nk), dtype=np.float64)
    q[:, j] = 1.0
    return q


def mix_channels(q, q0, alpha):
    return (1.0 - alpha) * q + alpha * q0


def optimize_channel(utility: np.ndarray, budget: float, prior=None, allowed=None,
                     n_iter=250, warm=None) -> dict:
    """Maximize expected utility subject to I(S;J) <= budget.

    Uses regret distortion d(s,j) = max_k u(s,k) - u(s,j) on the allowed action set.
    """
    util = np.asarray(utility, dtype=np.float64).copy()
    nw, nk = util.shape
    if prior is None:
        prior = np.full(nw, 1.0 / nw)
    allowed_idx = np.arange(nk) if allowed is None else np.asarray(allowed, dtype=int)
    if allowed_idx.size == 0:
        raise ValueError("empty action set")
    # restrict
    util_r = util[:, allowed_idx]
    # constant utility or zero budget
    regret = util_r.max(axis=1, keepdims=True) - util_r
    q0_r = zero_mi_utility_channel(util_r, prior)
    if budget <= 0 or float(np.max(np.abs(util_r - util_r[:1]))) <= 1e-15:
        q = np.zeros((nw, nk))
        q[:, allowed_idx] = q0_r
        return _pack(q, util, prior, budget, beta=0.0, mixed=False, mix_alpha=0.0,
                     diagnostics={"reason": "zero_budget_or_constant", "converged": True})

    # unconstrained deterministic best response
    jstar = util_r.argmax(axis=1)
    q_det_r = np.zeros((nw, util_r.shape[1]))
    q_det_r[np.arange(nw), jstar] = 1.0
    mi_det = channel_mi(q_det_r, prior)
    if mi_det <= budget + 1e-12:
        q = np.zeros((nw, nk))
        q[:, allowed_idx] = q_det_r
        return _pack(q, util, prior, budget, beta=float("inf"), mixed=False, mix_alpha=0.0,
                     diagnostics={"reason": "deterministic_feasible", "mi_det": mi_det, "converged": True})

    def channel_at(beta, qbar0=None):
        q_r, diag = blahut_arimoto(regret, beta, prior=prior, qbar0=qbar0, n_iter=n_iter)
        return q_r, diag

    # binary search beta so MI ~= budget
    lo, hi = 0.0, 1.0
    q_hi, diag_hi = channel_at(hi, None if warm is None else warm)
    while channel_mi(q_hi, prior) < budget and hi < 1e8:
        hi *= 2.0
        q_hi, diag_hi = channel_at(hi, diag_hi["qbar"])
    best_q, best_diag, best_beta = q_hi, diag_hi, hi
    qbar_warm = diag_hi["qbar"]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        q_mid, diag_mid = channel_at(mid, qbar_warm)
        mi_mid = channel_mi(q_mid, prior)
        qbar_warm = diag_mid["qbar"]
        if mi_mid > budget:
            hi = mid
        else:
            lo = mid
            best_q, best_diag, best_beta = q_mid, diag_mid, mid
        if hi - lo < 1e-10 * max(1.0, hi):
            break

    mi = channel_mi(best_q, prior)
    mixed = False
    mix_alpha = 0.0
    if mi > budget + 1e-10:
        # conservative mix with zero-MI feasible channel
        # binary search alpha
        a_lo, a_hi = 0.0, 1.0
        for _ in range(40):
            a = 0.5 * (a_lo + a_hi)
            q_mix = mix_channels(best_q, q0_r, a)
            if channel_mi(q_mix, prior) > budget:
                a_lo = a
            else:
                a_hi = a
        mix_alpha = a_hi
        best_q = mix_channels(best_q, q0_r, mix_alpha)
        mi = channel_mi(best_q, prior)
        mixed = True

    q = np.zeros((nw, nk))
    q[:, allowed_idx] = best_q
    # final feasibility clamp
    if channel_mi(q, prior) > budget + 1e-8:
        q[:, :] = 0.0
        q[:, allowed_idx] = q0_r
        mixed = True
        mix_alpha = 1.0
    return _pack(q, util, prior, budget, beta=best_beta, mixed=mixed, mix_alpha=mix_alpha,
                 diagnostics=best_diag)


def _pack(q, util, prior, budget, beta, mixed, mix_alpha, diagnostics):
    mi = channel_mi(q, prior)
    exp_u = float(np.sum(prior[:, None] * q * util))
    return {
        "q": q,
        "mi": mi,
        "budget": budget,
        "feasible": bool(mi <= budget + 1e-8),
        "expected_utility": exp_u,
        "beta": beta if math.isfinite(beta) else None,
        "beta_infinite": not math.isfinite(beta) if isinstance(beta, float) else False,
        "mixed_with_zero_mi": mixed,
        "mix_alpha": mix_alpha,
        "diagnostics": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in diagnostics.items() if k != "qbar"},
    }


def exact_channel_metrics(q_qwk, picks_qw, inner_qwk, cand, rouge, same_text, winner_sets):
    """Exact expectations under uniform world prior and channel q[q,s,j]."""
    nq, nw, nk = q_qwk.shape
    prior = 1.0 / nw
    rougeL = np.zeros(nq)
    rouge1 = np.zeros(nq)
    rouge2 = np.zeros(nq)
    fidelity = np.zeros(nq)
    text_fid = np.zeros(nq)
    regret = np.zeros(nq)
    semfid = np.zeros(nq)
    nonwinner = np.zeros(nq)
    util = np.zeros(nq)
    mi = np.zeros(nq)
    for q in range(nq):
        channel = q_qwk[q]
        mi[q] = channel_mi(channel)
        marg = channel.mean(axis=0)
        rouge1[q] = float(marg @ rouge[q, :, 0])
        rouge2[q] = float(marg @ rouge[q, :, 1])
        rougeL[q] = float(marg @ rouge[q, :, 2])
        winners = set(int(x) for x in winner_sets[q])
        nw_mask = np.array([j not in winners for j in range(nk)])
        nonwinner[q] = float(marg[nw_mask].sum()) if nw_mask.any() else 0.0
        for s in range(nw):
            jstar = int(picks_qw[q, s])
            fidelity[q] += prior * channel[s, jstar]
            text_fid[q] += prior * float(channel[s] @ same_text[q, :, jstar].astype(np.float64))
            u = inner_qwk[q, s]
            regret[q] += prior * float(channel[s] @ (u.max() - u))
            util[q] += prior * float(channel[s] @ u)
            semfid[q] += prior * float(channel[s] @ (cand[q] @ cand[q, jstar]))
    return {
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougeL,
        "decision_fidelity": fidelity,
        "decision_fidelity_text": text_fid,
        "semantic_regret": regret,
        "semantic_fidelity": semfid,
        "nonwinner_rate": nonwinner,
        "expected_utility": util,
        "mi": mi,
    }


def cvxpy_verify_discrete(seed=1, nw=4, nk=3, budget=0.05) -> dict:
    import cvxpy as cp
    rng = np.random.default_rng(seed)
    util = rng.normal(size=(nw, nk))
    prior = np.full(nw, 1.0 / nw)
    ours = optimize_channel(util, budget, prior=prior, n_iter=400)
    q = cp.Variable((nw, nk), nonneg=True)
    qbar = prior @ q
    # MI = sum_s prior_s sum_j q_sj log(q_sj / qbar_j)
    mi = 0
    for s in range(nw):
        mi += prior[s] * cp.sum(cp.rel_entr(q[s, :], qbar))
    cons = [cp.sum(q, axis=1) == 1, mi <= budget]
    obj = cp.sum(cp.multiply(cp.multiply(prior[:, None], q), util))
    prob = cp.Problem(cp.Maximize(obj), cons)
    prob.solve(solver=cp.SCS, eps=1e-5, max_iters=20000)
    return {
        "status": prob.status,
        "ours_utility": ours["expected_utility"],
        "cvxpy_utility": float(prob.value) if prob.value is not None else None,
        "ours_mi": ours["mi"],
        "budget": budget,
        "ours_feasible": ours["feasible"],
        "utility_gap": None if prob.value is None else float(prob.value) - ours["expected_utility"],
    }


def allocate_utility_aware(curves, total_budget, grid):
    """curves[q, g] = expected regret at grid budget grid[g]. Minimize sum regret.

    Discrete DP over queries. grid must start at 0 and be increasing.
    """
    curves = np.asarray(curves, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    nq, ng = curves.shape
    # scale budgets to integer units
    unit = grid[1] - grid[0] if ng > 1 else total_budget
    if unit <= 0:
        return np.zeros(nq), curves[:, 0]
    max_units = int(round(total_budget / unit))
    # dp[q+1, u] = min regret using first q queries and u units
    inf = 1e100
    dp = np.full((nq + 1, max_units + 1), inf)
    choice = np.zeros((nq + 1, max_units + 1), dtype=int)
    dp[0, 0] = 0.0
    # map grid index to units
    grid_units = np.array([int(round(b / unit)) for b in grid])
    for q in range(nq):
        for u in range(max_units + 1):
            if dp[q, u] >= inf:
                continue
            for g, gu in enumerate(grid_units):
                if u + gu <= max_units and curves[q, g] + dp[q, u] < dp[q + 1, u + gu]:
                    dp[q + 1, u + gu] = curves[q, g] + dp[q, u]
                    choice[q + 1, u + gu] = g
    # best feasible units
    end = int(np.argmin(dp[nq]))
    alloc_g = np.zeros(nq, dtype=int)
    u = end
    for q in range(nq, 0, -1):
        g = choice[q, u]
        alloc_g[q - 1] = g
        u -= grid_units[g]
    budgets = grid[alloc_g]
    # if leftover, give to query with largest marginal? already optimal on grid
    return budgets, curves[np.arange(nq), alloc_g]
