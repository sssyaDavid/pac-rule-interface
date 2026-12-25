"""Decision-aware and candidate-projection Gaussian PAC calibration for Round 29."""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import sqrtm

import round29_core as C


def population_cov(values: np.ndarray, prior=None) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    nw = values.shape[0]
    if prior is None:
        prior = np.full(nw, 1.0 / nw)
    mu = prior @ values
    centered = values - mu
    return (centered * prior[:, None]).T @ centered


def support_basis(cov: np.ndarray, rel_tol=None):
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.maximum(evals, 0.0)
    if rel_tol is None:
        rel_tol = max(cov.shape) * np.finfo(float).eps
    thresh = max(evals.max() * rel_tol, 0.0) if evals.size else 0.0
    keep = evals > thresh
    if not np.any(keep):
        return np.zeros((cov.shape[0], 0)), np.zeros(0), evals
    return evecs[:, keep], evals[keep], evals


def original_sigma_eigs(lam: np.ndarray, budget: float) -> np.ndarray:
    lam = np.asarray(lam, dtype=np.float64)
    if budget <= 0 or lam.size == 0 or float(np.sum(np.sqrt(np.maximum(lam, 0.0)))) <= 0:
        return np.full_like(lam, np.inf)
    root = np.sqrt(np.maximum(lam, 0.0))
    return root * root.sum() / (2.0 * budget)


def info_bound(cov: np.ndarray, sigma: np.ndarray) -> float:
    """0.5 * Tr(C Sigma^{-1}) on the joint support. Infinite if support is uncovered."""
    cov = 0.5 * (np.asarray(cov, float) + np.asarray(cov, float).T)
    sigma = 0.5 * (np.asarray(sigma, float) + np.asarray(sigma, float).T)
    U, lam, _ = support_basis(cov)
    if U.shape[1] == 0:
        return 0.0
    sig_r = U.T @ sigma @ U
    # support containment: C must lie in range(Sigma)
    try:
        inv = np.linalg.inv(sig_r)
    except np.linalg.LinAlgError:
        return float("inf")
    # residual of C outside Sigma range
    # reconstruct Sigma on ambient space is unnecessary if we stay in U
    val = 0.5 * float(np.trace(np.diag(lam) @ inv))
    return val


def psd_sqrt(mat: np.ndarray, floor=0.0):
    mat = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(mat)
    evals = np.maximum(evals, floor)
    return (evecs * np.sqrt(evals)) @ evecs.T, evals, evecs


def inv_sqrt_pd(mat: np.ndarray, floor=1e-12):
    mat = 0.5 * (mat + mat.T)
    evals, evecs = np.linalg.eigh(mat)
    evals = np.maximum(evals, floor)
    return (evecs * (1.0 / np.sqrt(evals))) @ evecs.T


def calibrate_original(values: np.ndarray, budget: float) -> dict:
    cov = population_cov(values)
    U, lam, all_evals = support_basis(cov)
    r = U.shape[1]
    if budget <= 0 or r == 0:
        return {
            "constant": r == 0,
            "rank": int(r),
            "basis": U,
            "sigma_eigs": np.zeros(r),
            "noise_energy": 0.0 if r == 0 else float("inf"),
            "info": 0.0,
            "cov": cov,
            "budget": budget,
            "method": "original",
        }
    sig = original_sigma_eigs(lam, budget)
    # ambient Sigma on support: U diag(sig) U.T
    info = float(0.5 * np.sum(lam / sig))
    return {
        "constant": False,
        "rank": int(r),
        "basis": U,
        "sigma_eigs": sig,
        "noise_energy": float(sig.sum()),
        "info": info,
        "cov": cov,
        "budget": budget,
        "method": "original",
        "cov_eigs": lam,
        "all_cov_eigs": all_evals,
    }


def candidate_difference_weights(cand: np.ndarray, scores_prior: np.ndarray, kind: str,
                                 tau: float, topk: int) -> np.ndarray:
    """W = sum_{i<j} w_ij d_ij d_ij^T. scores_prior must not use the secret world."""
    k, d = cand.shape
    W = np.zeros((d, d), dtype=np.float64)
    # winner frequency from prior scores: use rank-1 frequency if provided as probs length k
    if kind == "frequency" and scores_prior.ndim == 1 and scores_prior.shape[0] == k and scores_prior.max() <= 1.0 + 1e-9:
        freq = scores_prior
        score = None
    else:
        freq = None
        score = scores_prior if scores_prior.ndim == 1 else scores_prior.mean(axis=0)
    order = np.argsort(-score) if score is not None else np.arange(k)
    top = set(order[: max(2, topk)].tolist())
    for i in range(k):
        for j in range(i + 1, k):
            if kind == "uniform":
                w = 1.0
            elif kind == "frequency":
                if freq is None:
                    # fall back to softmax of prior scores
                    z = score - score.max()
                    p = np.exp(z / max(tau, 1e-8))
                    p = p / p.sum()
                    w = 0.5 * (p[i] + p[j])
                else:
                    w = 0.5 * (freq[i] + freq[j])
            elif kind == "topk":
                w = 1.0 if (i in top and j in top) else 0.0
            elif kind == "margin":
                w = math.exp(-abs(float(score[i] - score[j])) / max(tau, 1e-12))
            elif kind == "semantic":
                w = max(0.0, 1.0 - float(cand[i] @ cand[j]))
            else:
                raise ValueError(kind)
            if w <= 0:
                continue
            diff = cand[i] - cand[j]
            W += w * np.outer(diff, diff)
    return 0.5 * (W + W.T)


def calibrate_decision_aware(values: np.ndarray, W: np.ndarray, budget: float, eta: float) -> dict:
    cov = population_cov(values)
    U, lam, all_evals = support_basis(cov)
    r = U.shape[1]
    if budget <= 0 or r == 0:
        return {
            "constant": r == 0,
            "rank": int(r),
            "basis": U,
            "sigma_r": np.zeros((r, r)),
            "noise_energy": 0.0 if r == 0 else float("inf"),
            "weighted_noise": 0.0 if r == 0 else float("inf"),
            "info": 0.0,
            "cov": cov,
            "budget": budget,
            "method": "decision_aware",
            "eta": eta,
        }
    C_r = np.diag(lam)
    W_r = U.T @ W @ U
    W_r = 0.5 * (W_r + W_r.T) + eta * np.eye(r)
    # closed form
    W_sqrt, w_eigs, w_vecs = psd_sqrt(W_r, floor=0.0)
    W_inv_sqrt = inv_sqrt_pd(W_r, floor=1e-15)
    A = W_sqrt @ C_r @ W_sqrt
    A = 0.5 * (A + A.T)
    A_sqrt, a_eigs, _ = psd_sqrt(A, floor=0.0)
    scale = float(np.sqrt(np.maximum(a_eigs, 0.0)).sum()) / (2.0 * budget)
    Sigma_r = scale * (W_inv_sqrt @ A_sqrt @ W_inv_sqrt)
    Sigma_r = 0.5 * (Sigma_r + Sigma_r.T)
    # numerical floor
    s_eigs, s_vecs = np.linalg.eigh(Sigma_r)
    s_eigs = np.maximum(s_eigs, 1e-18)
    Sigma_r = (s_vecs * s_eigs) @ s_vecs.T
    info = float(0.5 * np.trace(C_r @ np.linalg.inv(Sigma_r)))
    # if slightly over budget due to numerics, scale noise up
    if info > budget * (1.0 + 1e-8):
        Sigma_r *= info / budget
        info = float(0.5 * np.trace(C_r @ np.linalg.inv(Sigma_r)))
    weighted = float(np.trace(W_r @ Sigma_r))
    return {
        "constant": False,
        "rank": int(r),
        "basis": U,
        "sigma_r": Sigma_r,
        "noise_energy": float(np.trace(Sigma_r)),
        "weighted_noise": weighted,
        "info": info,
        "cov": cov,
        "budget": budget,
        "method": "decision_aware",
        "eta": eta,
        "cov_eigs": lam,
        "W_r": W_r,
    }


def sample_release(true_value: np.ndarray, cal: dict, rng: np.random.Generator) -> np.ndarray:
    if cal.get("constant") or cal["rank"] == 0 or cal["budget"] <= 0:
        return np.asarray(true_value, dtype=np.float64).copy()
    U = cal["basis"]
    coords = U.T @ true_value
    if "sigma_eigs" in cal:
        noise = rng.normal(size=cal["rank"]) * np.sqrt(cal["sigma_eigs"])
    else:
        # correlated noise in support coordinates
        L = np.linalg.cholesky(cal["sigma_r"] + 1e-18 * np.eye(cal["rank"]))
        noise = L @ rng.normal(size=cal["rank"])
    released = true_value + U @ noise
    # keep the component of true_value orthogonal to U unchanged; noise only in support
    return released


def pick_from_release(released: np.ndarray, cand: np.ndarray) -> int:
    return int((cand @ released).argmax())


def candidate_projection(cand: np.ndarray, trunc=None):
    """Return projector P onto span{c_j - mean}, and rank."""
    centered = cand - cand.mean(axis=0, keepdims=True)
    # SVD of [K, D]
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    tol = max(centered.shape) * np.finfo(float).eps * (s[0] if s.size else 1.0)
    rank = int(np.sum(s > tol))
    if trunc is not None:
        rank = min(rank, int(trunc))
    if rank == 0:
        P = np.zeros((cand.shape[1], cand.shape[1]))
        basis = np.zeros((cand.shape[1], 0))
    else:
        basis = vt[:rank].T
        P = basis @ basis.T
    return P, basis, rank, s


def project_values(values: np.ndarray, P: np.ndarray) -> np.ndarray:
    return values @ P.T


def verify_projection_ranking(means: np.ndarray, cand: np.ndarray, P: np.ndarray) -> dict:
    raw = means @ cand.T
    proj = (means @ P.T) @ cand.T
    agree = float(np.mean(raw.argmax(axis=1) == proj.argmax(axis=1)))
    # margins
    def margins(scores):
        part = np.partition(scores, -2, axis=1)
        return part[:, -1] - part[:, -2]
    return {
        "ranking_agreement": agree,
        "score_max_abs_diff": float(np.max(np.abs((raw - raw.mean(1, keepdims=True)) - (proj - proj.mean(1, keepdims=True))))),
        "margin_mae": float(np.mean(np.abs(margins(raw) - margins(proj)))),
    }


def cvxpy_verify_decision_aware(seed=0, dim=5, budget=0.05, eta=1e-3) -> dict:
    import cvxpy as cp
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim))
    Cmat = A @ A.T + 0.05 * np.eye(dim)
    B = rng.normal(size=(dim, dim))
    W = B @ B.T + eta * np.eye(dim)
    # closed form on full space
    W_sqrt, _, _ = psd_sqrt(W)
    W_inv_sqrt = inv_sqrt_pd(W)
    M = W_sqrt @ Cmat @ W_sqrt
    M_sqrt, m_eigs, _ = psd_sqrt(M)
    scale = float(np.sqrt(np.maximum(m_eigs, 0.0)).sum()) / (2.0 * budget)
    Sigma_cf = scale * (W_inv_sqrt @ M_sqrt @ W_inv_sqrt)
    Sigma_cf = 0.5 * (Sigma_cf + Sigma_cf.T)
    obj_cf = float(np.trace(W @ Sigma_cf))
    info_cf = float(0.5 * np.trace(Cmat @ np.linalg.inv(Sigma_cf)))

    Sigma = cp.Variable((dim, dim), PSD=True)
    # 0.5 Tr(C Sigma^{-1}) <= b  <=>  [[Sigma, C^{1/2}], [C^{1/2}, 2b I]] >> 0 after scaling
    # Use Tr(C^{1/2} Sigma^{-1} C^{1/2}) <= 2b via matrix fractional
    Csqrt, _, _ = psd_sqrt(Cmat)
    cons = [cp.matrix_frac(Csqrt, Sigma) <= 2.0 * budget]
    # matrix_frac(X, Y) = Tr(X.T Y^{-1} X) for Y>>0? cvxpy matrix_frac(X,P) is sum of columns x_i^T P^{-1} x_i
    # For X = Csqrt, Tr(Csqrt Sigma^{-1} Csqrt) = Tr(C Sigma^{-1}). Yes if Csqrt symmetric.
    prob = cp.Problem(cp.Minimize(cp.trace(W @ Sigma)), cons)
    prob.solve(solver=cp.SCS, eps=1e-6, max_iters=20000)
    Sigma_cvx = np.array(Sigma.value)
    obj_cvx = float(np.trace(W @ Sigma_cvx))
    info_cvx = float(0.5 * np.trace(Cmat @ np.linalg.inv(Sigma_cvx)))
    return {
        "status": prob.status,
        "closed_form_objective": obj_cf,
        "cvxpy_objective": obj_cvx,
        "relative_objective_gap": abs(obj_cf - obj_cvx) / max(abs(obj_cvx), 1e-12),
        "closed_form_info": info_cf,
        "cvxpy_info": info_cvx,
        "budget": budget,
        "closed_form_feasible": info_cf <= budget * 1.001,
        "cvxpy_feasible": info_cvx <= budget * 1.01,
    }


def verify_w_identity_recovers_original(values: np.ndarray, budget: float, eta=0.0) -> dict:
    cal0 = calibrate_original(values, budget)
    d = values.shape[1]
    W = np.eye(d)
    cal1 = calibrate_decision_aware(values, W, budget, eta=eta)
    if cal0["rank"] == 0:
        return {"rank": 0, "max_abs_sigma_diff": 0.0, "info0": 0.0, "info1": 0.0}
    # compare Sigma on support
    Sig0 = np.diag(cal0["sigma_eigs"])
    # original basis may differ by rotation; compare noise energy and info, plus Sigma action
    U = cal0["basis"]
    Sig1 = cal1["sigma_r"]
    # rotate decision-aware sigma into original eigenbasis: both live in same support, bases may differ
    U1 = cal1["basis"]
    Sigma0_amb = U @ Sig0 @ U.T
    Sigma1_amb = U1 @ Sig1 @ U1.T
    return {
        "rank": cal0["rank"],
        "noise_energy_original": cal0["noise_energy"],
        "noise_energy_w_identity": cal1["noise_energy"],
        "info_original": cal0["info"],
        "info_w_identity": cal1["info"],
        "max_abs_sigma_diff": float(np.max(np.abs(Sigma0_amb - Sigma1_amb))),
        "budget": budget,
    }
