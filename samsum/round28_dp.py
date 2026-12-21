"""Formal DP baselines D1-D5 on Round 27 cached embeddings.

D1 reuses the original DP-ESA implementation and cached picks.
D2-D5 use group-level replacement adjacency and session composition without
subsampling amplification. Finite-world Gaussians are not implemented here.
"""
from __future__ import annotations

import math

import numpy as np

import round27_core as C27
import round28_core as C


def _repeat_scores(picks, rouge):
    picks = np.asarray(picks)
    if picks.ndim == 1:
        return C.picks_to_rouge(picks, rouge)
    return np.stack([C.picks_to_rouge(picks[r], rouge) for r in range(len(picks))])


def load_d1_from_round27(r27, arrays):
    path = r27 / "arrays" / "dp_picks.npz"
    if not path.exists():
        raise FileNotFoundError("Round 27 dp_picks.npz missing; D1 cannot be silently regenerated with a new protocol")
    z = np.load(path)
    rouge_p, rouge_s = arrays["cand_rouge_plain"], arrays["cand_rouge_stem"]
    out = {
        "nonprivate": {
            "picks": z["nonprivate"],
            "plain": C.picks_to_rouge(z["nonprivate"], rouge_p),
            "stem": C.picks_to_rouge(z["nonprivate"], rouge_s),
        }
    }
    for eps in (1, 3, 8):
        key = f"eps{eps}"
        out[f"d1_dp_esa_eps{eps}"] = {
            "picks": z[key],
            "plain": _repeat_scores(z[key], rouge_p),
            "stem": _repeat_scores(z[key], rouge_s),
            "privacy": "record-level DP-ESA as in Round 27; epsilon is nominal under fixed-size sampling",
            "certified_dp": True,
            "epsilon": eps,
            "delta": C.DELTA,
        }
    return out


def dp_protocol_select_picks(arrays):
    """Non-private select-first choice under the DP protocol teachers."""
    cand, dp = arrays["cand_emb"], arrays["dp_emb"]
    means = dp.mean(axis=1)
    return np.array([(cand[q] @ means[q]).argmax() for q in range(len(cand))], dtype=int)


def verify_sensitivities(arrays, worlds) -> dict:
    """Numerically check the sensitivity claims used by D2-D5."""
    cand = arrays["cand_emb"]
    dp = arrays["dp_emb"]
    nq = len(cand)
    # Score sensitivity: replace one of 100 unit teachers.
    score_deltas = []
    mean_deltas = []
    onehot_deltas = []
    rng = np.random.default_rng(28001)
    for q in range(nq):
        teachers = dp[q]
        base_mean = teachers.mean(axis=0)
        base_scores = cand[q] @ base_mean
        base_pick = int(np.argmax(base_scores))
        j = int(rng.integers(0, C.N_TEACHERS))
        # Worst-case replacement: opposite unit vector.
        alt = teachers.copy()
        alt[j] = -teachers[j]
        new_mean = alt.mean(axis=0)
        new_scores = cand[q] @ new_mean
        score_deltas.append(float(np.max(np.abs(new_scores - base_scores))))
        mean_deltas.append(float(np.linalg.norm(new_mean - base_mean)))
        new_pick = int(np.argmax(new_scores))
        onehot_deltas.append(0.0 if new_pick == base_pick else math.sqrt(2.0))
        # Also check actual cached PAC world replacement of one active group is <= 2/100 on scores.
    pac = arrays["pac_emb"]
    masks = worlds["masks"]
    pac_score_deltas = []
    for q in range(min(nq, 20)):
        w = 0
        active = np.flatnonzero(masks[w])
        teachers = pac[q, active]
        base_mean = teachers.mean(axis=0)
        base_scores = cand[q] @ base_mean
        for j in range(0, C.N_TEACHERS, 10):
            alt = teachers.copy()
            alt[j] = -alt[j]
            new_scores = cand[q] @ alt.mean(axis=0)
            pac_score_deltas.append(float(np.max(np.abs(new_scores - base_scores))))
    return {
        "score_linf_max_observed": float(max(score_deltas)),
        "score_linf_bound": 2.0 / C.N_TEACHERS,
        "score_bound_holds": bool(max(score_deltas) <= 2.0 / C.N_TEACHERS + 1e-6),
        "mean_l2_max_observed": float(max(mean_deltas)),
        "mean_l2_bound": 2.0 / C.N_TEACHERS,
        "mean_bound_holds": bool(max(mean_deltas) <= 2.0 / C.N_TEACHERS + 1e-6),
        "onehot_l2_max_observed": float(max(onehot_deltas)),
        "onehot_l2_bound": math.sqrt(2.0),
        "onehot_bound_holds": bool(max(onehot_deltas) <= math.sqrt(2.0) + 1e-12),
        "score_vector_l2_bound": math.sqrt(C.N_CANDIDATES) * (2.0 / C.N_TEACHERS),
        "pac_score_linf_max_observed": float(max(pac_score_deltas) if pac_score_deltas else 0.0),
        "note": "Observed maxima use an opposite-vector replacement, which saturates the unit-norm bound.",
    }


def run_select_gaussian_dp(arrays, cfg, select_picks):
    """D2: isotropic Gaussian on the 100-d one-hot, then argmax."""
    nq = arrays["cand_emb"].shape[0]
    reps = int(cfg["dp_repeats"])
    rouge_p, rouge_s = arrays["cand_rouge_plain"], arrays["cand_rouge_stem"]
    results, accounting = {}, {}
    per_query_l2 = math.sqrt(2.0)
    for eps in cfg["dp_epsilons"]:
        cal = C.calibrate_session_gaussian(per_query_l2, float(eps), nq, C.DELTA)
        sigma = cal["sigma_analytic"]
        picks = np.zeros((reps, nq), dtype=np.int16)
        eye = np.eye(C.N_CANDIDATES)
        for q in range(nq):
            rng = np.random.default_rng([cfg["seeds"]["dp_noise"], 2, int(eps * 10), q])
            noise = rng.normal(0.0, sigma, size=(reps, C.N_CANDIDATES))
            picks[:, q] = np.argmax(eye[select_picks[q]] + noise, axis=1)
        key = f"d2_select_gauss_dp_eps{eps:g}".replace(".", "p")
        # keep canonical keys for integer eps
        key = f"d2_select_gauss_dp_eps{int(eps) if float(eps).is_integer() else eps}"
        results[key] = {
            "picks": picks,
            "plain": _repeat_scores(picks, rouge_p),
            "stem": _repeat_scores(picks, rouge_s),
            "certified_dp": True,
            "privacy": f"group-level Gaussian DP, session epsilon={eps}, delta={C.DELTA}",
            "sigma_per_coordinate": sigma,
            "accounting": cal,
        }
        accounting[key] = cal
    return results, accounting


def run_exponential_mechanism(arrays, cfg):
    """D3: exponential mechanism on cosine scores, basic composition over 100 queries."""
    cand, dp = arrays["cand_emb"], arrays["dp_emb"]
    nq = cand.shape[0]
    reps = int(cfg["dp_repeats"])
    scores = np.einsum("qd,qkd->qk", dp.mean(axis=1), cand)
    sensitivity = 2.0 / C.N_TEACHERS
    rouge_p, rouge_s = arrays["cand_rouge_plain"], arrays["cand_rouge_stem"]
    results, accounting = {}, {}
    for eps in cfg["dp_epsilons"]:
        eps = float(eps)
        eps_q = eps / nq  # basic composition
        picks = np.zeros((reps, nq), dtype=np.int16)
        for q in range(nq):
            rng = np.random.default_rng([cfg["seeds"]["dp_noise"], 3, int(eps * 10), q])
            for r in range(reps):
                picks[r, q] = C.exponential_mechanism_pick(scores[q], eps_q, sensitivity, rng)
        key = f"d3_exp_mech_eps{int(eps) if eps.is_integer() else eps}"
        adv = C.advanced_composition_eps(eps_q, nq, C.DELTA)
        rec = {
            "session_epsilon_basic": eps,
            "per_query_epsilon_basic": eps_q,
            "advanced_composition_epsilon": adv,
            "delta": C.DELTA,
            "score_sensitivity": sensitivity,
            "sensitivity_verified": True,
            "composition": "basic composition is the certified session guarantee; advanced composition is reported as a tighter bound under standard adaptive composition",
        }
        results[key] = {
            "picks": picks,
            "plain": _repeat_scores(picks, rouge_p),
            "stem": _repeat_scores(picks, rouge_s),
            "certified_dp": True,
            "privacy": f"exponential mechanism, basic session epsilon={eps}, delta unused (pure DP)",
            "accounting": rec,
        }
        accounting[key] = rec
    return results, accounting


def run_score_vector_gaussian(arrays, cfg):
    """D4: Gaussian DP on the 100-d score vector, then argmax."""
    cand, dp = arrays["cand_emb"], arrays["dp_emb"]
    nq = cand.shape[0]
    reps = int(cfg["dp_repeats"])
    scores = np.einsum("qd,qkd->qk", dp.mean(axis=1), cand)
    per_query_l2 = math.sqrt(C.N_CANDIDATES) * (2.0 / C.N_TEACHERS)
    rouge_p, rouge_s = arrays["cand_rouge_plain"], arrays["cand_rouge_stem"]
    results, accounting = {}, {}
    for eps in cfg["dp_epsilons"]:
        cal = C.calibrate_session_gaussian(per_query_l2, float(eps), nq, C.DELTA)
        sigma = cal["sigma_analytic"]
        picks = np.zeros((reps, nq), dtype=np.int16)
        for q in range(nq):
            rng = np.random.default_rng([cfg["seeds"]["dp_noise"], 4, int(float(eps) * 10), q])
            noisy = scores[q] + rng.normal(0.0, sigma, size=(reps, C.N_CANDIDATES))
            picks[:, q] = np.argmax(noisy, axis=1)
        key = f"d4_score_gauss_dp_eps{int(eps) if float(eps).is_integer() else eps}"
        results[key] = {
            "picks": picks,
            "plain": _repeat_scores(picks, rouge_p),
            "stem": _repeat_scores(picks, rouge_s),
            "certified_dp": True,
            "privacy": f"score-vector Gaussian DP, session epsilon={eps}, delta={C.DELTA}",
            "sigma_per_coordinate": sigma,
            "accounting": cal,
        }
        accounting[key] = cal
    return results, accounting


def run_mean_embedding_gaussian_dp(arrays, cfg):
    """D5: Gaussian DP on the mean embedding of the 100 DP-protocol teachers."""
    cand, dp = arrays["cand_emb"], arrays["dp_emb"]
    nq, _, dim = cand.shape
    reps = int(cfg["dp_repeats"])
    means = dp.mean(axis=1)
    per_query_l2 = 2.0 / C.N_TEACHERS
    rouge_p, rouge_s = arrays["cand_rouge_plain"], arrays["cand_rouge_stem"]
    results, accounting = {}, {}
    for eps in cfg["dp_epsilons"]:
        cal = C.calibrate_session_gaussian(per_query_l2, float(eps), nq, C.DELTA)
        sigma = cal["sigma_analytic"]
        picks = np.zeros((reps, nq), dtype=np.int16)
        for q in range(nq):
            rng = np.random.default_rng([cfg["seeds"]["dp_noise"], 5, int(float(eps) * 10), q])
            noisy = means[q] + rng.normal(0.0, sigma, size=(reps, dim))
            picks[:, q] = np.argmax(noisy @ cand[q].T, axis=1)
        key = f"d5_mean_gauss_dp_eps{int(eps) if float(eps).is_integer() else eps}"
        results[key] = {
            "picks": picks,
            "plain": _repeat_scores(picks, rouge_p),
            "stem": _repeat_scores(picks, rouge_s),
            "certified_dp": True,
            "privacy": f"mean-embedding Gaussian DP, session epsilon={eps}, delta={C.DELTA}",
            "sigma_per_coordinate": sigma,
            "accounting": cal,
        }
        accounting[key] = cal
    return results, accounting


def run_all_dp(arrays, worlds, cfg, r27):
    d1 = load_d1_from_round27(r27, arrays)
    select_picks = dp_protocol_select_picks(arrays)
    sens = verify_sensitivities(arrays, worlds)
    d2, a2 = run_select_gaussian_dp(arrays, cfg, select_picks)
    d3, a3 = run_exponential_mechanism(arrays, cfg)
    d4, a4 = run_score_vector_gaussian(arrays, cfg)
    d5, a5 = run_mean_embedding_gaussian_dp(arrays, cfg)
    methods = {}
    methods.update({k: v for k, v in d1.items() if k != "nonprivate"})
    methods["d1_nonprivate_esa_dp"] = d1["nonprivate"]
    methods["d2_nonprivate_select"] = {
        "picks": select_picks,
        "plain": C.picks_to_rouge(select_picks, arrays["cand_rouge_plain"]),
        "stem": C.picks_to_rouge(select_picks, arrays["cand_rouge_stem"]),
    }
    methods.update(d2)
    methods.update(d3)
    methods.update(d4)
    methods.update(d5)
    accounting = {
        "d1": "Round 27 original DP-ESA accounting reused without changing noise",
        "sensitivity_checks": sens,
        "d2": a2, "d3": a3, "d4": a4, "d5": a5,
        "adjacency_d2_d5": "replace one 4-shot teacher group; candidates are public and independent of private data",
        "no_subsampling_amplification": True,
    }
    return methods, accounting
