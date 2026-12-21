"""Round 28 shared cache loading, privacy accounting, worlds, and statistics.

This round is a mechanism diagnosis on the already-viewed Round 27 queries.
No LLM generation is performed. Candidate selection never reads a reference.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / ".deps"))

import round27_core as C27  # noqa: E402
from compare_replacement_esa import binary_mi_budget, pac_step  # noqa: E402

METRICS = ("rouge1", "rouge2", "rougeL")
ROUND = 28
N_TEACHERS = 100
N_PAC_GROUPS = 200
N_CANDIDATES = 100
N_WORLDS = 128
SESSION_LENGTH = 100
DELTA = 5e-5
SHOTS = 4

CONFIG_PATH = REPO / "samsum" / "config_round28.json"
R27_OUT = REPO / "outputs" / "samsum" / "round27"


def load_config(path=None) -> dict:
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding="utf-8"))


def out_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    p = REPO / cfg["out"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def write_json(path, value) -> None:
    C27.write_json(path, value)


def read_json(path, default=None):
    return C27.read_json(path, default)


def sha256_file(path) -> str:
    return C27.sha256_file(path)


def sha256_json(value) -> str:
    return C27.sha256_json(value)


def git_commit() -> str:
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def json_safe(o):
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return json_safe(o.tolist())
    if isinstance(o, (np.floating, float)):
        x = float(o)
        return None if not math.isfinite(x) else x
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# --------------------------------------------------------------------------- cache
def load_round27_arrays(r27: Path | None = None):
    r27 = Path(r27 or R27_OUT)
    plan = read_json(r27 / "generation_plan.json")
    if not plan:
        raise FileNotFoundError(f"missing generation_plan.json in {r27}")
    nq = len(plan["query_indices"])
    keys = ("cand_emb", "pac_emb", "dp_emb", "empty") + tuple(
        f"{g}_rouge_{v}" for g in ("cand", "pac", "dp") for v in ("plain", "stem"))
    store = {k: [] for k in keys}
    hashes, refs, cands = [], [], []
    missing = []
    for slot in range(nq):
        ap = r27 / "arrays" / f"{slot:04d}.npz"
        tp = r27 / "text_cache" / f"{slot:04d}.json"
        if not ap.exists() or not tp.exists():
            missing.append(slot)
            continue
        with np.load(ap) as z:
            for k in keys:
                store[k].append(np.asarray(z[k]))
        rec = read_json(tp)
        hashes.append(rec["candidate_sha256"])
        refs.append(rec["reference"])
        cands.append(rec["candidates"])
    if missing:
        raise FileNotFoundError(f"Round 27 cache missing slots {missing[:8]} (n={len(missing)})")
    arrays = {k: np.stack(v) for k, v in store.items()}
    return plan, arrays, hashes, refs, cands


def build_worlds(arrays: dict):
    cand = arrays["cand_emb"]
    pac = arrays["pac_emb"]
    masks = C27.complement_masks(N_PAC_GROUPS, N_TEACHERS, N_WORLDS, C27.SEEDS["pac_masks"])
    m = masks.astype(np.float64)
    means = np.einsum("wj,qjd->qwd", m, pac) / N_TEACHERS
    picks = np.einsum("qwd,qkd->qwk", means, cand).argmax(axis=2)
    onehot = np.eye(N_CANDIDATES)[picks]
    disagree = np.any(picks != picks[:, :1], axis=1)
    scores = np.einsum("qwd,qkd->qwk", means, cand)
    return {
        "masks": masks,
        "means": means,
        "picks": picks,
        "onehot": onehot,
        "disagree": disagree,
        "scores": scores,
        "cand": cand,
    }


def public_centroid_picks(cand: np.ndarray) -> np.ndarray:
    return np.array([(cand[q] @ cand[q].mean(axis=0)).argmax() for q in range(len(cand))], dtype=int)


def support_and_probs(picks_qw: np.ndarray):
    """picks_qw: [Q, W] -> support lists, probability matrix [Q, K], entropy, max p, margin."""
    nq, nw = picks_qw.shape
    probs = np.zeros((nq, N_CANDIDATES), dtype=np.float64)
    supports, entropy, maxp, margin, mode = [], np.zeros(nq), np.zeros(nq), np.zeros(nq), np.zeros(nq, dtype=int)
    for q in range(nq):
        counts = np.bincount(picks_qw[q], minlength=N_CANDIDATES).astype(np.float64)
        p = counts / nw
        probs[q] = p
        sup = np.flatnonzero(counts)
        supports.append(sup)
        pos = p[p > 0]
        entropy[q] = float(-(pos * np.log(pos)).sum()) if len(pos) else 0.0
        order = np.argsort(-p)
        maxp[q] = float(p[order[0]])
        margin[q] = float(p[order[0]] - p[order[1]]) if N_CANDIDATES > 1 else float(p[order[0]])
        mode[q] = int(order[0])
    return {
        "supports": supports,
        "probs": probs,
        "entropy": entropy,
        "maxp": maxp,
        "margin": margin,
        "mode": mode,
        "support_size": np.array([len(s) for s in supports], dtype=int),
    }


def picks_to_rouge(picks, rouge):
    picks = np.asarray(picks)
    q = np.arange(rouge.shape[0])
    if picks.ndim == 1:
        return rouge[q, picks]
    return rouge[q, picks]


# --------------------------------------------------------------------------- privacy accounting
def analytic_gaussian_sigma(sensitivity: float, eps: float, delta: float = DELTA) -> float:
    """Balle-Wang analytic Gaussian mechanism (un-subsampled)."""
    if sensitivity <= 0:
        return 0.0

    def delta_of(sigma):
        if sigma <= 0:
            return 1.0
        a = sensitivity / (2.0 * sigma)
        b = eps * sigma / sensitivity
        return float(ndtr(a - b) - math.exp(eps) * ndtr(-a - b))

    lo, hi = 1e-12, max(1.0, sensitivity * 50.0 / max(eps, 1e-6))
    while delta_of(hi) > delta:
        hi *= 2.0
        if hi > 1e8:
            break
    return float(brentq(lambda s: delta_of(s) - delta, lo, hi, xtol=1e-12, rtol=1e-12))


def classic_gaussian_sigma(sensitivity: float, eps: float, delta: float = DELTA) -> float:
    return float(sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / eps)


def prv_unsampled_gaussian_epsilon(sigma: float, sensitivity: float, steps: int, delta: float = DELTA):
    from prv_accountant import GaussianMechanism, PRVAccountant
    # prv_accountant sets mu = l2_sensitivity / noise_multiplier, so noise_multiplier is sigma.
    acc = PRVAccountant(
        prvs=[GaussianMechanism(noise_multiplier=float(sigma), l2_sensitivity=float(sensitivity))],
        max_self_compositions=[steps], eps_error=0.01, delta_error=delta / 1000)
    lo, est, hi = acc.compute_epsilon(delta=delta, num_self_compositions=[steps])
    return float(lo), float(est), float(hi)


def session_l2_sensitivity(per_query_l2: float, n_queries: int = SESSION_LENGTH) -> float:
    """Fixed teachers: replacing one group can change every query, so L2 adds in quadrature."""
    return float(per_query_l2 * math.sqrt(n_queries))


def calibrate_session_gaussian(per_query_l2: float, eps: float, n_queries: int = SESSION_LENGTH,
                               delta: float = DELTA) -> dict:
    sens = session_l2_sensitivity(per_query_l2, n_queries)
    sigma_analytic = analytic_gaussian_sigma(sens, eps, delta)
    sigma_classic = classic_gaussian_sigma(sens, eps, delta)
    # Per-query noise equals session noise because the released object is the concatenation.
    rec = {
        "epsilon_target": eps,
        "delta": delta,
        "per_query_l2_sensitivity": per_query_l2,
        "session_l2_sensitivity": sens,
        "n_queries": n_queries,
        "sigma_analytic": sigma_analytic,
        "sigma_classic": sigma_classic,
        "adjacency": "replace one 4-shot teacher group among 100 fixed active slots",
        "subsampling_amplification": False,
        "accountant": "analytic Gaussian (Balle-Wang) on the concatenated session release; PRV re-check",
    }
    try:
        rec["prv_epsilon_lower_estimate_upper"] = list(
            prv_unsampled_gaussian_epsilon(sigma_analytic, sens, 1, delta))
    except Exception as e:
        rec["prv_error"] = f"{type(e).__name__}: {e}"
    return rec


def exponential_mechanism_pick(scores: np.ndarray, eps_q: float, sensitivity: float, rng) -> int:
    logits = eps_q * scores / (2.0 * sensitivity)
    logits = logits - logits.max()
    p = np.exp(logits)
    p /= p.sum()
    return int(rng.choice(len(scores), p=p))


def advanced_composition_eps(eps_q: float, k: int, delta_prime: float) -> float:
    return float(math.sqrt(2.0 * k * math.log(1.0 / delta_prime)) * eps_q + k * eps_q * (math.exp(eps_q) - 1.0))


def mi_budget_for_bound(t: float) -> float:
    if t <= 0.5:
        return 0.0
    return float(binary_mi_budget(t))


def invert_mi_to_bound(budget: float) -> float:
    return C27.invert_mi_to_bound(budget)


# --------------------------------------------------------------------------- finite-world Gaussian
def _matched_distances(dist, masks, cost_fn=None):
    from scipy.optimize import linear_sum_assignment
    teachers = masks.shape[1]
    out_rows = []
    for j in range(teachers):
        out = np.flatnonzero(masks[:, j] == 0)
        inc = np.flatnonzero(masks[:, j] == 1)
        d = dist[np.ix_(out, inc)]
        cost = d if cost_fn is None else cost_fn(d)
        rows, cols = linear_sum_assignment(cost)
        out_rows.append(d[rows, cols])
    return np.asarray(out_rows)


def coupling_risk(matched, sigma):
    if sigma <= 0:
        return float(np.where(matched > 0, 1.0, 0.5).mean(axis=1).max())
    return float(ndtr(matched / (2 * sigma)).mean(axis=1).max())


def finite_world_sigma(sq_dist, masks, target, refine=4):
    dist = np.sqrt(np.maximum(sq_dist, 0.0))
    matched = _matched_distances(dist, masks)
    if matched.max() <= 0:
        return 0.0, 0.5
    sigma = None
    for _ in range(refine + 1):
        def risk(s, m=matched):
            return coupling_risk(m, s) - target
        hi = float(matched.max()) / (2 * max(1e-12, __import__("scipy").special.ndtri(target))) * 2
        lo = hi * 1e-9
        if risk(lo) <= 0:
            new_sigma = lo
        else:
            new_sigma = brentq(risk, lo, hi, xtol=1e-12, rtol=1e-12)
        if sigma is not None and abs(new_sigma - sigma) <= 1e-10 * max(sigma, 1e-12):
            sigma = new_sigma
            break
        sigma = new_sigma
        s_now = sigma
        matched = _matched_distances(dist, masks, cost_fn=lambda d, s=s_now: ndtr(d / (2 * s)))
    return float(sigma), coupling_risk(matched, sigma)


def session_sq_distances_select(picks_qw: np.ndarray) -> np.ndarray:
    """Squared session distance of one-hot releases: 2 per disagreeing query."""
    worlds = picks_qw.shape[1]
    sq = np.zeros((worlds, worlds))
    for q in range(picks_qw.shape[0]):
        sq += 2.0 * (picks_qw[q][:, None] != picks_qw[q][None, :])
    return sq


def session_sq_distances_mean(means_qwd: np.ndarray) -> np.ndarray:
    worlds = means_qwd.shape[1]
    sq = np.zeros((worlds, worlds))
    for q in range(means_qwd.shape[0]):
        gram = means_qwd[q] @ means_qwd[q].T
        diag = np.diag(gram)
        sq += np.maximum(diag[:, None] + diag[None, :] - 2 * gram, 0.0)
    return sq


def r17_matched_sigma(masks, session_length, target, slot_scale=1.0, norm=N_TEACHERS):
    return C27.matched_gaussian_sigma(masks, session_length, target, norm, slot_scale)


# --------------------------------------------------------------------------- PAC variants
def pac_subspace(values, log_posterior):
    """PAC subspace that keeps Round 27 directions and restores any dropped world difference."""
    shifted = log_posterior - np.max(log_posterior)
    posterior = np.exp(shifted)
    posterior = posterior / posterior.sum()
    centered = values - posterior @ values
    weighted = np.sqrt(np.maximum(posterior, 0.0)[:, None]) * centered
    if float(np.linalg.norm(weighted)) <= 0.0:
        # Posterior mass underflowed; keep the unweighted world geometry.
        centered = values - values.mean(axis=0)
        weighted = centered
    _, singular, right = np.linalg.svd(weighted, full_matrices=False)
    if singular[0] <= 0:
        raise FloatingPointError("Nonconstant world outputs with zero numerical rank.")
    thresh = singular[0] * max(weighted.shape) * np.finfo(float).eps
    keep = singular > thresh
    if not np.any(keep):
        keep[0] = True
    while True:
        basis = right[keep].T
        residual = centered - (centered @ basis) @ basis.T
        if np.max(np.abs(residual)) <= 1e-10 or bool(np.all(keep)):
            break
        dropped = np.flatnonzero(~keep)
        keep[dropped[0]] = True
    return singular[keep], right[keep].T, centered


def pac_step_diag(values, log_posterior, true_world, budget, rng):
    """Round 27 PAC step, with a residual repair when a concentrated posterior drops a direction."""
    if np.all(values == values[0]):
        return values[0], log_posterior, False, 0
    try:
        rel, updated, paid, rank = C27.pac_step_diag(values, log_posterior, true_world, budget, rng)
        if np.all(np.isfinite(updated)) and np.all(np.isfinite(rel)):
            return rel, updated, paid, rank
        raise FloatingPointError("nonfinite PAC update")
    except FloatingPointError:
        singular, basis, centered = pac_subspace(values, log_posterior)
        std = np.sqrt(np.maximum(singular, 0.0) * singular.sum() / (2 * budget))
        std = np.maximum(std, 1e-8)
        coordinates = centered @ basis
        noise_coordinates = rng.normal(size=len(std)) * std
        observed = coordinates[true_world] + noise_coordinates
        likelihood = -0.5 * np.sum(((observed - coordinates) / std) ** 2, axis=1)
        likelihood = np.clip(likelihood, -1e6, 0.0)
        updated = log_posterior + likelihood
        updated -= logsumexp(updated)
        return values[true_world] + basis @ noise_coordinates, updated, True, int(len(singular))


def pac_step_isotropic(values, log_posterior, true_world, budget, rng):
    """Same PAC subspace and per-query MI budget; isotropic covariance.

    PAC uses std_i = sqrt(s_i * sum(s) / (2 * budget)).  The isotropic control
    keeps the same total noise energy sum_i std_i^2 = (sum s)^2 / (2 * budget)
    and spreads it equally across the PAC subspace.  When the spectrum is flat
    the two mechanisms coincide.
    """
    if np.all(values == values[0]):
        return values[0], log_posterior, False, 0, 0.0, 0.0
    singular, basis, centered = pac_subspace(values, log_posterior)
    pac_std = np.sqrt(np.maximum(singular, 0.0) * singular.sum() / (2 * budget))
    rank = int(len(singular))
    iso_var = float(np.sum(pac_std ** 2) / rank)
    iso_std = math.sqrt(max(iso_var, 1e-24))
    coordinates = centered @ basis
    noise_coordinates = rng.normal(size=rank) * iso_std
    observed = coordinates[true_world] + noise_coordinates
    likelihood = -0.5 * np.sum(((observed - coordinates) / iso_std) ** 2, axis=1)
    updated = log_posterior + likelihood
    updated -= logsumexp(updated)
    theory_energy = float(rank * iso_var)
    actual_energy = float(np.sum(noise_coordinates ** 2))
    return values[true_world] + basis @ noise_coordinates, updated, True, rank, theory_energy, actual_energy


def pac_noise_energy(values, log_posterior, budget):
    """Theoretical PAC noise energy on the current posterior, without sampling."""
    if np.all(values == values[0]) or budget <= 0:
        return 0.0, 0
    try:
        singular, _, _ = pac_subspace(values, log_posterior)
    except FloatingPointError:
        return 0.0, 0
    std = np.sqrt(np.maximum(singular, 0.0) * singular.sum() / (2 * budget))
    return float(np.sum(std ** 2)), int(len(singular))


def pac_step_prior_cov(values, log_posterior, true_world, budget, rng):
    """PAC release with covariance from the uniform world prior rather than the posterior."""
    if np.all(values == values[0]):
        return values[0], log_posterior, False, 0
    prior_log = np.full(len(values), -math.log(len(values)))
    singular, basis, centered = pac_subspace(values, prior_log)
    std = np.sqrt(np.maximum(singular, 0.0) * singular.sum() / (2 * budget))
    std = np.maximum(std, 1e-12)
    coordinates = centered @ basis
    noise_coordinates = rng.normal(size=len(std)) * std
    observed = coordinates[true_world] + noise_coordinates
    # Posterior still updates with the actual anisotropic? Use isotropic-equivalent likelihood
    # on the same coordinates with the prior-derived std.
    likelihood = -0.5 * np.sum(((observed - coordinates) / std) ** 2, axis=1)
    updated = log_posterior + likelihood
    updated -= logsumexp(updated)
    return values[true_world] + basis @ noise_coordinates, updated, True, int(len(singular))


def pac_step_always_charge(values, log_posterior, true_world, budget, rng):
    """Same as PAC but never skip a consensus query; if rank is 0, release noiselessly and still 'pay' 0 extra."""
    if np.all(values == values[0]):
        # Charge the step budget in accounting even though the release is determined.
        return values[0], log_posterior, True, 0
    return pac_step_diag(values, log_posterior, true_world, budget, rng)


def isotropic_release(values, true_world, sigma, rng, basis=None):
    if sigma <= 0:
        return values[true_world].copy()
    if basis is None or basis.size == 0:
        noise = rng.normal(0.0, sigma, size=values.shape[1])
        return values[true_world] + noise
    z = rng.normal(0.0, sigma, size=basis.shape[1])
    return values[true_world] + basis @ z


def world_span_basis(values_wd: np.ndarray) -> np.ndarray:
    centered = values_wd - values_wd.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    if s[0] <= 0:
        return np.zeros((values_wd.shape[1], 0))
    keep = s > s[0] * max(centered.shape) * np.finfo(float).eps
    return vt[keep].T.copy()


# --------------------------------------------------------------------------- statistics
def paired_query_bootstrap(diff, repeats=10000, seed=0):
    diff = np.asarray(diff, dtype=float)
    q = diff.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, q, size=(repeats, q))
    means = diff[idx].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0)


def session_bootstrap(session_means, repeats=10000, seed=0):
    x = np.asarray(session_means, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(repeats, len(x)))
    means = x[idx].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0)


def two_way_bootstrap(per_session_query, repeats=2000, seed=0):
    """per_session_query: [S, Q] differences. Resample sessions and queries."""
    x = np.asarray(per_session_query, dtype=float)
    s, q = x.shape
    rng = np.random.default_rng(seed)
    means = np.empty(repeats)
    for i in range(repeats):
        si = rng.integers(0, s, size=s)
        qi = rng.integers(0, q, size=q)
        means[i] = x[si][:, qi].mean()
    return np.quantile(means, [0.025, 0.975])


def bootstrap_pvalue(diff, repeats=10000, seed=0):
    """Two-sided query-bootstrap p-value for mean(diff)=0."""
    diff = np.asarray(diff, dtype=float)
    obs = float(diff.mean())
    rng = np.random.default_rng(seed)
    q = len(diff)
    idx = rng.integers(0, q, size=(repeats, q))
    means = diff[idx].mean(axis=1)
    # Centered bootstrap
    centered = means - obs
    p = float(np.mean(np.abs(centered) >= abs(obs) - 1e-15))
    return min(1.0, max(p, 1.0 / (repeats + 1)))


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def cohens_d_paired(diff):
    diff = np.asarray(diff, dtype=float)
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    return 0.0 if sd == 0 else float(diff.mean() / sd)


def win_tie_loss(a, b, tol=1e-12):
    d = np.asarray(a) - np.asarray(b)
    return int((d > tol).sum()), int((np.abs(d) <= tol).sum()), int((d < -tol).sum())


def summarise_scores(per_query_by_rep, seed, repeats_boot=10000):
    x = np.asarray(per_query_by_rep, dtype=float)
    if x.ndim == 2:
        x = x[None]
    x100 = 100 * x
    per_query = x100.mean(axis=0)
    rep_means = x100.mean(axis=1)
    mean = per_query.mean(axis=0)
    sd = rep_means.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(x.shape[-1])
    mc = 1.96 * sd / math.sqrt(len(x)) if len(x) > 1 else np.zeros(x.shape[-1])
    qlo, qhi = paired_query_bootstrap(per_query, repeats=repeats_boot, seed=seed)
    return {
        "mean": mean, "sd_over_repeats": sd, "n_repeats": int(len(x)),
        "mc_halfwidth95": mc, "query_ci95_low": qlo, "query_ci95_high": qhi,
        "per_query": per_query, "rep_means": rep_means,
    }


# --------------------------------------------------------------------------- status / checkpoints
def write_status(out: Path, **updates):
    path = out / "STATUS.json"
    st = read_json(path, {}) or {}
    st.update(updates)
    st["updated"] = time.strftime("%F %T")
    write_json(path, json_safe(st))
    write_json(out / "progress.json", json_safe({
        "stage": st.get("stage"),
        "experiment_status": st.get("experiment_status"),
        "updated": st["updated"],
        "completed_stages": st.get("completed_stages", []),
    }))


def mark_stage(out: Path, name: str):
    (out / "stages").mkdir(parents=True, exist_ok=True)
    (out / "stages" / f"{name}.done").write_text(time.strftime("%F %T") + "\n")


def stage_done(out: Path, name: str) -> bool:
    return (out / "stages" / f"{name}.done").exists()


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
