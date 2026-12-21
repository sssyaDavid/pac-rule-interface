"""PAC ablations, finite-world Gaussians, and session simulation for Round 28."""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time

import numpy as np
from scipy.special import logsumexp

import round28_core as C

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

G = {}


def log(msg):
    C.log(msg)


def calibrate_finite_world(worlds, target: float) -> dict:
    masks = worlds["masks"]
    nq = worlds["picks"].shape[0]
    sq_sel = C.session_sq_distances_select(worlds["picks"])
    sq_mean = C.session_sq_distances_mean(worlds["means"])
    s_r17, b_r17 = C.r17_matched_sigma(masks, nq, target, slot_scale=1.0, norm=C.N_TEACHERS)
    s_mfw, b_mfw = C.finite_world_sigma(sq_mean, masks, target)
    s_sfw, b_sfw = C.finite_world_sigma(sq_sel, masks, target)
    # Support-only select distances equal full one-hot distances because unused
    # coordinates are identically zero in every world.
    return {
        "target": target,
        "pac_session_mi_nats": C.mi_budget_for_bound(target),
        "g1_mean_r17_sigma": float(s_r17),
        "g1_mean_r17_bound": float(b_r17),
        "g2_mean_fw_sigma": float(s_mfw),
        "g2_mean_fw_bound": float(b_mfw),
        "g3_mean_fw_span_sigma": float(s_mfw),
        "g4_select_fw_all_sigma": float(s_sfw),
        "g4_select_fw_all_bound": float(b_sfw),
        "g5_select_fw_support_sigma": float(s_sfw),
        "g6_select_fw_span_sigma": float(s_sfw),
        "g7_note": "G7 uses PAC MI accounting with isotropic covariance; it is not a finite-world Gaussian and not DP.",
        "note": "G1-G6 are finite-world or Round-17 matched Gaussians, not formal DP. G7 is PAC-MI isotropic.",
    }


def _gauss_update(log_post, release, world_out, sigma):
    if sigma <= 0:
        return log_post
    log_post = log_post - 0.5 * np.sum(((release - world_out) / sigma) ** 2, axis=-1)
    return log_post - logsumexp(log_post)


def run_one_session(task):
    s, budget, target, methods = task
    worlds = G["worlds"]
    cand = worlds["cand"]
    nq, nw = worlds["picks"].shape
    rng0 = np.random.default_rng([G["seed"], s])
    world = int(rng0.integers(nw))
    order = rng0.permutation(nq)
    cal = G["cal"]
    step = budget / nq
    out = {"session": s, "world": world, "picks": {}, "charged": {}, "rank": {}, "fidelity": {},
           "noise_theory": {}, "noise_actual": {}}
    true_picks = worlds["picks"][:, world]

    for method in methods:
        method_id = G["method_ids"][method]
        rng = np.random.default_rng([G["seed"], s, method_id, int(round(target * 1000))])
        picks = np.zeros(nq, dtype=np.int16)
        charged = np.zeros(nq, dtype=np.int8)
        rank = np.zeros(nq, dtype=np.int16)
        log_post = np.full(nw, -math.log(nw))
        remaining = float(budget)
        n_left = nq
        theory_e = 0.0
        actual_e = 0.0
        for q in order:
            if method == "pac_select":
                te, _ = C.pac_noise_energy(worlds["onehot"][q], log_post, step)
                rel, log_post, paid, r = C.pac_step_diag(worlds["onehot"][q], log_post, world, step, rng)
                picks[q] = int(np.argmax(rel))
                charged[q] = paid
                rank[q] = r
                theory_e += te
                if paid:
                    actual_e += float(np.sum((rel - worlds["onehot"][q, world]) ** 2))
            elif method == "pac_mean":
                rel, log_post, paid, r = C.pac_step_diag(worlds["means"][q], log_post, world, step, rng)
                picks[q] = int((cand[q] @ rel).argmax())
                charged[q] = paid
                rank[q] = r
            elif method == "pac_select_prior":
                rel, log_post, paid, r = C.pac_step_prior_cov(worlds["onehot"][q], log_post, world, step, rng)
                picks[q] = int(np.argmax(rel))
                charged[q] = paid
                rank[q] = r
            elif method == "pac_select_always":
                rel, log_post, paid, r = C.pac_step_always_charge(worlds["onehot"][q], log_post, world, step, rng)
                picks[q] = int(np.argmax(rel))
                charged[q] = 1
                rank[q] = r
            elif method == "pac_select_adaptive":
                # Remaining budget split over remaining queries; world-set entropy is a legal schedule.
                alloc = remaining / max(n_left, 1)
                rel, log_post, paid, r = C.pac_step_diag(worlds["onehot"][q], log_post, world, alloc, rng)
                picks[q] = int(np.argmax(rel))
                charged[q] = paid
                rank[q] = r
                if paid:
                    remaining -= alloc
                n_left -= 1
            elif method == "pac_select_support":
                sup = np.unique(worlds["picks"][q])
                vals = worlds["onehot"][q][:, sup]
                rel, log_post, paid, r = C.pac_step_diag(vals, log_post, world, step, rng)
                picks[q] = int(sup[int(np.argmax(rel))])
                charged[q] = paid
                rank[q] = r
            elif method == "g1_mean_r17":
                sigma = cal["g1_mean_r17_sigma"]
                rel = worlds["means"][q, world] + rng.normal(0.0, sigma, worlds["means"].shape[2])
                log_post = _gauss_update(log_post, rel, worlds["means"][q], sigma)
                picks[q] = int((cand[q] @ rel).argmax())
                charged[q] = 1
            elif method == "g2_mean_fw":
                sigma = cal["g2_mean_fw_sigma"]
                rel = worlds["means"][q, world] + (rng.normal(0.0, sigma, worlds["means"].shape[2]) if sigma > 0 else 0)
                log_post = _gauss_update(log_post, rel, worlds["means"][q], sigma)
                picks[q] = int((cand[q] @ rel).argmax())
                charged[q] = 1
            elif method == "g3_mean_fw_span":
                sigma = cal["g3_mean_fw_span_sigma"]
                basis = C.world_span_basis(worlds["means"][q])
                if basis.shape[1] and sigma > 0:
                    z = rng.normal(0.0, sigma, basis.shape[1])
                    rel = worlds["means"][q, world] + basis @ z
                    coords = (rel - worlds["means"][q]) @ basis
                    lp = log_post - 0.5 * np.sum((coords / sigma) ** 2, axis=1)
                    log_post = lp - logsumexp(lp)
                else:
                    rel = worlds["means"][q, world]
                picks[q] = int((cand[q] @ rel).argmax())
                charged[q] = 1
            elif method == "g4_select_fw_all":
                sigma = cal["g4_select_fw_all_sigma"]
                oh = worlds["onehot"][q]
                rel = oh[world] + (rng.normal(0.0, sigma, C.N_CANDIDATES) if sigma > 0 else 0)
                log_post = _gauss_update(log_post, rel, oh, sigma)
                picks[q] = int(np.argmax(rel))
                charged[q] = 1
            elif method == "g5_select_fw_support":
                sigma = cal["g5_select_fw_support_sigma"]
                sup = np.unique(worlds["picks"][q])
                oh = worlds["onehot"][q]
                if len(sup) > 1 and sigma > 0:
                    rel_s = oh[world, sup] + rng.normal(0.0, sigma, len(sup))
                    log_post = _gauss_update(log_post, rel_s, oh[:, sup], sigma)
                    picks[q] = int(sup[int(np.argmax(rel_s))])
                else:
                    picks[q] = int(worlds["picks"][q, world])
                charged[q] = 1
            elif method == "g6_select_fw_span":
                sigma = cal["g6_select_fw_span_sigma"]
                basis = C.world_span_basis(worlds["onehot"][q])
                oh = worlds["onehot"][q]
                if basis.shape[1] and sigma > 0:
                    z = rng.normal(0.0, sigma, basis.shape[1])
                    rel = oh[world] + basis @ z
                    coords = (rel - oh) @ basis
                    lp = log_post - 0.5 * np.sum((coords / sigma) ** 2, axis=1)
                    log_post = lp - logsumexp(lp)
                else:
                    rel = oh[world]
                picks[q] = int(np.argmax(rel))
                charged[q] = 1
            elif method in ("g7_select_iso_mi", "pac_select_iso"):
                # Same PAC subspace and MI budget; isotropic covariance.
                rel, log_post, paid, r, te, ae = C.pac_step_isotropic(
                    worlds["onehot"][q], log_post, world, step, rng)
                picks[q] = int(np.argmax(rel))
                charged[q] = paid
                rank[q] = r
                theory_e += te
                actual_e += ae
            else:
                raise ValueError(method)
        out["picks"][method] = picks
        out["charged"][method] = charged
        out["rank"][method] = rank
        out["fidelity"][method] = float((picks == true_picks).mean())
        out["noise_theory"][method] = float(theory_e)
        out["noise_actual"][method] = float(actual_e)
        post = np.exp(log_post)
        p = post @ worlds["masks"]
        guess_ok = np.where(np.abs(p - 0.5) < 1e-12, 0.5, (p > 0.5) == worlds["masks"][world].astype(bool))
        out.setdefault("attack", {})[method] = float(np.mean(guess_ok))
    return out


def simulate_methods(worlds, methods, target, sessions, seed, workers, cache_path=None):
    if cache_path and cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        log(f"loaded cached simulation {cache_path.name}")
        return z["results"].tolist(), z["cal"].item()
    budget = C.mi_budget_for_bound(target) if target > 0.5 else 0.0
    log(f"calibrating finite-world Gaussians target={target:.3f} sessions={sessions}")
    cal = calibrate_finite_world(worlds, max(target, 0.5000001) if target <= 0.5 else target)
    log(f"calibration done target={target:.3f}")
    if target <= 0.5:
        # Zero-information: infinite noise / no PAC spend. Handled by caller via world-independent baselines.
        cal["zero_information"] = True
    G.update(worlds=worlds, cal=cal, seed=seed,
             method_ids={name: i + 1 for i, name in enumerate(methods)})
    tasks = [(s, budget if budget > 0 else 1e-12, target, methods) for s in range(sessions)]
    results = [None] * sessions
    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(run_one_session, tasks, chunksize=2), 1):
            results[res["session"]] = res
            if k % 200 == 0 or k == sessions:
                log(f"sessions {k}/{sessions} target={target:.3f} ({time.time() - t0:.0f}s)")
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, results=np.array(results, dtype=object), cal=np.array(cal, dtype=object))
    return results, cal


def pack_method_scores(results, method, rouge):
    picks = np.stack([r["picks"][method] for r in results])
    scores = np.stack([C.picks_to_rouge(picks[s], rouge) for s in range(len(picks))])
    fidelity = np.array([r["fidelity"][method] for r in results])
    attack = np.array([r["attack"][method] for r in results])
    return picks, scores, fidelity, attack


MAIN_METHODS = (
    "pac_select",
    "pac_mean",
    "pac_select_prior",
    "pac_select_always",
    "pac_select_adaptive",
    "pac_select_support",
    "g1_mean_r17",
    "g2_mean_fw",
    "g3_mean_fw_span",
    "g4_select_fw_all",
    "g5_select_fw_support",
    "g6_select_fw_span",
    "g7_select_iso_mi",
)

CURVE_METHODS = (
    "pac_select",
    "pac_mean",
    "g5_select_fw_support",
    "g7_select_iso_mi",
    "g1_mean_r17",
)
