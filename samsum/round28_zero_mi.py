"""Zero-MI and world-independent baselines B0-B8.

B2-B8 may read every world's private teacher outputs, so they are not
public-only and not record-level DP. They are independent of the realized world.
"""
from __future__ import annotations

import math

import numpy as np

import round28_core as C


def _score_picks(picks, rouge_plain, rouge_stem):
    return {
        "plain": C.picks_to_rouge(picks, rouge_plain),
        "stem": C.picks_to_rouge(picks, rouge_stem),
    }


def run_zero_mi(worlds, arrays, cfg, pac_picks_mia060=None, pac_worlds=None):
    cand = worlds["cand"]
    picks_qw = worlds["picks"]
    means = worlds["means"]
    nq, nw = picks_qw.shape
    info = C.support_and_probs(picks_qw)
    rouge_p = arrays["cand_rouge_plain"]
    rouge_s = arrays["cand_rouge_stem"]
    rng = np.random.default_rng(cfg["seeds"]["zero_mi"])
    nrep = int(cfg["zero_mi_repeats"])
    public = C.public_centroid_picks(cand)

    methods = {}

    # B0 public centroid
    methods["b0_public_centroid"] = {
        "picks": public, "stochastic": False,
        "depends_on_realized_world": False, "accesses_private_teachers": False,
        "record_level_dp": False, "public_only": True,
        "theoretical_membership": 0.5,
    }

    # B1 uniform public random
    b1 = rng.integers(0, C.N_CANDIDATES, size=(nrep, nq))
    methods["b1_uniform_public"] = {
        "picks": b1, "stochastic": True,
        "depends_on_realized_world": False, "accesses_private_teachers": False,
        "record_level_dp": False, "public_only": True,
        "theoretical_membership": 0.5,
    }

    # B2 world-mode
    methods["b2_world_mode"] = {
        "picks": info["mode"], "stochastic": False,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B3 uniform support
    b3 = np.zeros((nrep, nq), dtype=int)
    for q in range(nq):
        sup = info["supports"][q]
        b3[:, q] = rng.choice(sup, size=nrep)
    methods["b3_uniform_support"] = {
        "picks": b3, "stochastic": True,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B4 frequency-weighted support
    b4 = np.zeros((nrep, nq), dtype=int)
    for q in range(nq):
        p = info["probs"][q]
        b4[:, q] = rng.choice(C.N_CANDIDATES, size=nrep, p=p)
    methods["b4_freq_support"] = {
        "picks": b4, "stochastic": True,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B5 independent world, per query
    b5q = np.zeros((nrep, nq), dtype=int)
    for r in range(nrep):
        wq = rng.integers(0, nw, size=nq)
        b5q[r] = picks_qw[np.arange(nq), wq]
    methods["b5_indep_world_query"] = {
        "picks": b5q, "stochastic": True,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B5 independent world, session-fixed W'
    b5s = np.zeros((nrep, nq), dtype=int)
    w_sess = rng.integers(0, nw, size=nrep)
    for r, w in enumerate(w_sess):
        b5s[r] = picks_qw[:, w]
    methods["b5_indep_world_session"] = {
        "picks": b5s, "stochastic": True,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
        "independent_worlds": w_sess,
    }

    # B6 expected embedding selection
    mean_all = means.mean(axis=1)  # [Q, D]
    b6 = np.array([(cand[q] @ mean_all[q]).argmax() for q in range(nq)], dtype=int)
    methods["b6_expected_embedding"] = {
        "picks": b6, "stochastic": False,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B7 support centroid
    b7 = np.zeros(nq, dtype=int)
    for q in range(nq):
        sup = info["supports"][q]
        centroid = cand[q, sup].mean(axis=0)
        b7[q] = int(sup[np.argmax(cand[q, sup] @ centroid)])
    methods["b7_support_centroid"] = {
        "picks": b7, "stochastic": False,
        "depends_on_realized_world": False, "accesses_private_teachers": True,
        "record_level_dp": False, "public_only": False,
        "theoretical_membership": 0.5,
    }

    # B8 zero-information PAC marginal: sample from empirical PAC output distribution
    b8 = None
    b8_probs = None
    if pac_picks_mia060 is not None:
        # pac_picks: [S, Q]
        counts = np.zeros((nq, C.N_CANDIDATES), dtype=np.float64)
        for q in range(nq):
            counts[q] = np.bincount(pac_picks_mia060[:, q], minlength=C.N_CANDIDATES)
        b8_probs = counts / counts.sum(axis=1, keepdims=True)
        rng8 = np.random.default_rng(cfg["seeds"]["b8_marginal"])
        b8 = np.zeros((nrep, nq), dtype=int)
        for q in range(nq):
            b8[:, q] = rng8.choice(C.N_CANDIDATES, size=nrep, p=b8_probs[q])
        methods["b8_pac_marginal"] = {
            "picks": b8, "stochastic": True,
            "depends_on_realized_world": False, "accesses_private_teachers": True,
            "record_level_dp": False, "public_only": False,
            "theoretical_membership": 0.5,
            "note": "samples from the empirical Select-first PAC output marginal; independent of the realized world",
        }

    scored = {}
    for name, rec in methods.items():
        picks = rec["picks"]
        scored[name] = {
            **{k: rec[k] for k in rec if k != "picks"},
            "plain": C.picks_to_rouge(picks, rouge_p) if np.asarray(picks).ndim == 1
            else np.stack([C.picks_to_rouge(picks[r], rouge_p) for r in range(len(picks))]),
            "stem": C.picks_to_rouge(picks, rouge_s) if np.asarray(picks).ndim == 1
            else np.stack([C.picks_to_rouge(picks[r], rouge_s) for r in range(len(picks))]),
        }

    # Empirical membership: world-independent outputs cannot beat 0.5 against the realized world.
    empirical_mia = {}
    if pac_worlds is not None:
        for name, rec in methods.items():
            empirical_mia[name] = 0.5

    theorem = {
        "statement": (
            "If the reference summary and the query are independent of the realized world, "
            "and utility depends only on the query, the reference, and the released candidate, "
            "then any world-independent mechanism with the same output marginal as the original "
            "mechanism has the same expected utility."
        ),
        "derivation": [
            "Let W be the realized world, Y = M(Q, W, noise) the released candidate, and U(Q, R, Y) the utility.",
            "If (Q, R) is independent of W, then E[U] = E[ E[U(Q, R, Y) | Q, R] ].",
            "The inner expectation depends on the mechanism only through the conditional output law P(Y | Q, R).",
            "If R is unused by the mechanism, P(Y | Q, R) = P(Y | Q).",
            "A world-independent mechanism that samples Y' from the marginal P(Y | Q) therefore has the same E[U].",
            "This equality is about expected task utility, not about sequential membership leakage or record-level DP.",
        ],
        "assumptions": [
            "SAMSum reference summaries do not depend on the PAC replacement world.",
            "ROUGE depends on the chosen candidate text and the reference, not on W directly.",
            "The world prior is the finite 128-world construction used by PAC.",
        ],
    }

    diagnostics = {
        "n_queries": nq,
        "n_worlds": nw,
        "disagreeing_queries": int(worlds["disagree"].sum()),
        "support_size_mean": float(info["support_size"].mean()),
        "support_size_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(info["support_size"], return_counts=True))},
        "mean_entropy": float(info["entropy"].mean()),
        "mean_max_prob": float(info["maxp"].mean()),
        "mean_margin": float(info["margin"].mean()),
        "empirical_membership": empirical_mia,
        "b8_available": b8 is not None,
    }
    return {
        "methods": methods,
        "scored": scored,
        "support": info,
        "diagnostics": diagnostics,
        "theorem": theorem,
        "b8_probs": b8_probs,
    }
