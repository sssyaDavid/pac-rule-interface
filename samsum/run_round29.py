#!/usr/bin/env python3
"""Round 29 pipeline: decision-aware PAC privacy optimization on Round 27 caches."""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / ".deps"))

import round29_core as C
import round29_gauss as G
import round29_discrete as D
import round28_core as C28

START = time.time()


def peak_cpu_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def status_write(out: Path, **kwargs):
    prev = C.read_json(out / "status.json", {}) or {}
    prev.update(kwargs)
    prev["elapsed_time"] = time.time() - START
    prev["git_commit"] = C.git_commit()
    prev["peak_cpu_memory_gb"] = peak_cpu_gb()
    C.write_json(out / "status.json", prev)


def mark_done(out: Path, name: str):
    (out / "stages").mkdir(parents=True, exist_ok=True)
    (out / "stages" / f"{name}.done").write_text(time.strftime("%F %T") + "\n")
    st = C.read_json(out / "status.json", {}) or {}
    done = list(st.get("completed_tasks") or [])
    if name not in done:
        done.append(name)
    status_write(out, completed_tasks=done, last_checkpoint=name, current_phase=name)


def is_done(out: Path, name: str) -> bool:
    return (out / "stages" / f"{name}.done").exists()


def save_npz(path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **kwargs)


# --------------------------------------------------------------------------- evaluation helpers
def eval_picks_against_worlds(picks, worlds_idx, data, util):
    """picks: [N,Q] or [Q]; worlds_idx: [N] or scalar. Returns per-query means and session means."""
    picks = np.asarray(picks)
    rouge = data["rouge"]
    cand = data["cand"]
    inner = util["inner"]
    cosine = util["cosine"]
    true_picks_qw = util["picks_inner"]
    same = data["same_text"]
    disagree = data["disagree"]
    if picks.ndim == 1:
        picks = picks[None, :]
        worlds_idx = np.array([int(worlds_idx)])
    n, nq = picks.shape
    q = np.arange(nq)
    rouge_s = np.zeros((n, nq, 3))
    fid = np.zeros((n, nq))
    tfid = np.zeros((n, nq))
    regret = np.zeros((n, nq))
    sem = np.zeros((n, nq))
    nreg = np.zeros((n, nq))
    for i in range(n):
        w = int(worlds_idx[i]) if np.ndim(worlds_idx) else int(worlds_idx)
        # if worlds_idx is per session
        if np.ndim(worlds_idx) == 1 and len(worlds_idx) == n:
            w = int(worlds_idx[i])
        tp = true_picks_qw[:, w]
        pk = picks[i]
        rouge_s[i] = rouge[q, pk]
        fid[i] = (pk == tp).astype(np.float64)
        tfid[i] = same[q, pk, tp].astype(np.float64)
        u = inner[:, w, :]
        regret[i] = u[q, tp] - u[q, pk]
        span = u.max(axis=1) - u.min(axis=1)
        nreg[i] = np.where(span > 1e-12, regret[i] / span, 0.0)
        sem[i] = np.einsum("qd,qd->q", cand[q, tp], cand[q, pk])
    return {
        "rouge1_q": rouge_s[:, :, 0].mean(axis=0),
        "rouge2_q": rouge_s[:, :, 1].mean(axis=0),
        "rougeL_q": rouge_s[:, :, 2].mean(axis=0),
        "fidelity_q": fid.mean(axis=0),
        "text_fidelity_q": tfid.mean(axis=0),
        "regret_q": regret.mean(axis=0),
        "norm_regret_q": nreg.mean(axis=0),
        "semfid_q": sem.mean(axis=0),
        "rougeL_session": rouge_s[:, :, 2].mean(axis=1),
        "regret_session": regret.mean(axis=1),
        "fidelity_session": fid.mean(axis=1),
        "regret_all": regret,
        "n": n,
        "fidelity_disagree": float(fid[:, disagree].mean()) if disagree.any() else None,
        "text_fidelity_disagree": float(tfid[:, disagree].mean()) if disagree.any() else None,
        "regret_summary": C.summarize_regret(regret),
        "norm_regret_summary": C.summarize_regret(nreg),
    }


def summarize_eval(ev, name, certified=True, static=True, extra=None):
    rec = {
        "method": name,
        "n": ev["n"],
        "rouge1": float(ev["rouge1_q"].mean()) * (100.0 if ev["rouge1_q"].mean() <= 1.5 else 1.0),
        "rouge2": float(ev["rouge2_q"].mean()) * (100.0 if ev["rouge2_q"].mean() <= 1.5 else 1.0),
        "rougeL": float(ev["rougeL_q"].mean()) * (100.0 if ev["rougeL_q"].mean() <= 1.5 else 1.0),
        "decision_fidelity": float(ev["fidelity_q"].mean()),
        "decision_fidelity_text": float(ev["text_fidelity_q"].mean()),
        "decision_fidelity_disagree": ev["fidelity_disagree"],
        "semantic_fidelity": float(ev["semfid_q"].mean()),
        "semantic_regret": float(ev["regret_q"].mean()),
        "normalized_regret": float(ev["norm_regret_q"].mean()),
        "regret_median": ev["regret_summary"]["median"],
        "regret_p90": ev["regret_summary"]["p90"],
        "regret_p95": ev["regret_summary"]["p95"],
        "regret_worst": ev["regret_summary"]["worst"],
        "certified_pac": certified,
        "static": static,
    }
    # Round 27 caches store ROUGE already in 0-100? Check: cand rouge mean was 0.267. So multiply by 100.
    if extra:
        rec.update(extra)
    return rec


def rouge_scale(x):
    x = float(x)
    return x * 100.0 if x <= 1.5 else x


def fix_rouge_fields(rec):
    for k in ("rouge1", "rouge2", "rougeL"):
        if k in rec and rec[k] is not None and rec[k] <= 1.5:
            rec[k] = rec[k] * 100.0
    return rec


# --------------------------------------------------------------------------- calibration builders
def build_query_calibrations(data, util, budget, cfg, nq=None):
    worlds = data["worlds"]
    cand = data["cand"]
    means = worlds["means"]
    nq = nq or means.shape[0]
    eta = cfg["decision_aware"]["eta"]
    tau = cfg["decision_aware"]["tau"]
    topk = cfg["decision_aware"]["topk"]
    picks = util["picks_inner"]
    out = {k: [] for k in (
        "mean_static", "onehot_static", "da_uniform", "da_frequency", "da_margin",
        "da_semantic", "da_topk", "proj_exact", "proj_da_margin")}
    proj_info = []
    W_store = {k: [] for k in ("uniform", "frequency", "margin", "semantic", "topk")}
    for q in range(nq):
        values = means[q]
        out["mean_static"].append(G.calibrate_original(values, budget))
        onehot = np.eye(C.N_CANDIDATES)[picks[q]]
        out["onehot_static"].append(G.calibrate_original(onehot, budget))
        prior_scores = util["inner"][q].mean(axis=0)
        freq = np.bincount(picks[q], minlength=C.N_CANDIDATES).astype(np.float64)
        freq /= freq.sum()
        weights = {
            "uniform": G.candidate_difference_weights(cand[q], prior_scores, "uniform", tau, topk),
            "frequency": G.candidate_difference_weights(cand[q], freq, "frequency", tau, topk),
            "margin": G.candidate_difference_weights(cand[q], prior_scores, "margin", tau, topk),
            "semantic": G.candidate_difference_weights(cand[q], prior_scores, "semantic", tau, topk),
            "topk": G.candidate_difference_weights(cand[q], prior_scores, "topk", tau, topk),
        }
        for name, W in weights.items():
            W_store[name].append(W)
            out[f"da_{name}"].append(G.calibrate_decision_aware(values, W, budget, eta))
        P, basis, rank, svals = G.candidate_projection(cand[q], trunc=None)
        v = G.project_values(values, P)
        out["proj_exact"].append(G.calibrate_original(v, budget))
        W_margin = weights["margin"]
        # decision-aware in projected representation: use same W, covariance of projected means
        out["proj_da_margin"].append(G.calibrate_decision_aware(v, W_margin, budget, eta))
        check = G.verify_projection_ranking(values, cand[q], P)
        proj_info.append({
            "query": q,
            "projected_rank": rank,
            "original_cov_rank": int(out["mean_static"][-1]["rank"]),
            "projected_cov_rank": int(out["proj_exact"][-1]["rank"]),
            "ranking_agreement": check["ranking_agreement"],
            "score_max_abs_diff": check["score_max_abs_diff"],
            "original_noise_energy": out["mean_static"][-1]["noise_energy"],
            "projected_noise_energy": out["proj_exact"][-1]["noise_energy"],
            "singular_values_head": svals[:8].tolist(),
        })
    return out, proj_info, W_store


def simulate_static_gaussian(data, util, cals, kind, n_sessions, seed, nq=None, budget_ok=True):
    means = data["worlds"]["means"]
    cand = data["cand"]
    picks_qw = util["picks_inner"]
    nq = nq or means.shape[0]
    rng = np.random.default_rng(seed)
    worlds_idx = rng.integers(0, C.N_WORLDS, size=n_sessions)
    picks = np.zeros((n_sessions, nq), dtype=np.int16)
    flip = 0
    total = 0
    projectors = None
    if kind == "proj":
        projectors = [G.candidate_projection(cand[q])[0] for q in range(nq)]
    for i in range(n_sessions):
        w = int(worlds_idx[i])
        for q in range(nq):
            cal = cals[q]
            if kind == "onehot":
                true_val = np.eye(C.N_CANDIDATES)[picks_qw[q, w]]
                released = G.sample_release(true_val, cal, rng)
                picks[i, q] = int(released.argmax())
            elif kind == "proj":
                true_val = projectors[q] @ means[q, w]
                released = G.sample_release(true_val, cal, rng)
                picks[i, q] = G.pick_from_release(released, cand[q])
            else:
                released = G.sample_release(means[q, w], cal, rng)
                picks[i, q] = G.pick_from_release(released, cand[q])
            total += 1
            if picks[i, q] != picks_qw[q, w]:
                flip += 1
    return picks, worlds_idx, {"ranking_flip_rate": flip / max(total, 1)}


def simulate_dynamic_pac(data, util, budget, n_sessions, seed, representation="mean", nq=None):
    """Original posterior-adaptive PAC. representation in {mean, onehot}."""
    import round27_core as C27
    means = data["worlds"]["means"]
    cand = data["cand"]
    picks_qw = util["picks_inner"]
    nq = nq or means.shape[0]
    rng_world = np.random.default_rng(seed)
    worlds_idx = rng_world.integers(0, C.N_WORLDS, size=n_sessions)
    picks = np.zeros((n_sessions, nq), dtype=np.int16)
    b = budget  # per query if uniform; caller passes session budget? We pass per-query budget.
    for i in range(n_sessions):
        rng = np.random.default_rng([seed, i])
        log_post = np.full(C.N_WORLDS, -math.log(C.N_WORLDS))
        w = int(worlds_idx[i])
        for q in range(nq):
            if representation == "onehot":
                values = np.eye(C.N_CANDIDATES)[picks_qw[q]]
            else:
                values = means[q]
            released, log_post, paid, rank = C28.pac_step_diag(values, log_post, w, b, rng)
            if representation == "onehot":
                picks[i, q] = int(np.asarray(released).argmax())
            else:
                picks[i, q] = int((cand[q] @ released).argmax())
    return picks, worlds_idx


def load_round28_dynamic(n_sessions=None):
    path = C.R28_OUT / "cache" / "main_sim.npz"
    z = np.load(path, allow_pickle=True)
    results = z["results"]
    n = len(results) if n_sessions is None else min(n_sessions, len(results))
    worlds = np.array([int(results[i]["world"]) for i in range(n)])
    mean_picks = np.stack([np.asarray(results[i]["picks"]["pac_mean"], dtype=np.int16) for i in range(n)])
    sel_picks = np.stack([np.asarray(results[i]["picks"]["pac_select"], dtype=np.int16) for i in range(n)])
    return mean_picks, sel_picks, worlds


# --------------------------------------------------------------------------- phases
def phase_diagnostics(out, data, util, cfg, smoke=False):
    nq = 10 if smoke else data["cand"].shape[0]
    cand = data["cand"][:nq]
    rouge = data["rouge"][:nq]
    inner = util["inner"][:nq]
    cosine = util["cosine"][:nq]
    picks_qw = util["picks_inner"][:nq]
    same = data["same_text"][:nq]
    disagree = data["disagree"][:nq]
    # slice data views
    view = dict(data)
    view["cand"] = cand
    view["rouge"] = rouge
    view["same_text"] = same
    view["disagree"] = disagree
    util_v = {"inner": inner, "cosine": cosine, "picks_inner": picks_qw}

    # cache utility tensors
    save_npz(out / "cache" / "utility_tensor.npz",
             inner=util["inner"], cosine=util["cosine"],
             picks_inner=util["picks_inner"], picks_cosine=util["picks_cosine"])

    worlds_eval = np.arange(C.N_WORLDS)
    # Non-private ESA: average over all worlds, one pick per query-world
    esa_picks = picks_qw.T  # [W, Q]
    ev_esa = eval_picks_against_worlds(esa_picks, worlds_eval, view, util_v)

    a0 = C.public_centroid_picks(cand)
    a1 = C.public_greedy_picks(cand)
    a8 = C.modal_winner_picks(picks_qw)
    a9 = C.max_expected_utility_picks(inner)

    # public methods independent of world: evaluate against every world equally
    def eval_world_independent(picks_q, n_rep_worlds=C.N_WORLDS):
        pk = np.repeat(picks_q[None, :], n_rep_worlds, axis=0)
        return eval_picks_against_worlds(pk, np.arange(n_rep_worlds), view, util_v)

    results = {}
    results["public_centroid"] = fix_rouge_fields(summarize_eval(eval_world_independent(a0), "public_centroid", certified=False))
    results["public_greedy"] = fix_rouge_fields(summarize_eval(eval_world_independent(a1), "public_greedy", certified=False))
    results["nonprivate_esa"] = fix_rouge_fields(summarize_eval(ev_esa, "nonprivate_esa", certified=False, static=False))
    results["modal_winner"] = fix_rouge_fields(summarize_eval(eval_world_independent(a8), "modal_winner", certified=False))
    results["max_expected_utility"] = fix_rouge_fields(summarize_eval(eval_world_independent(a9), "max_expected_utility", certified=False))

    # A2 public random
    rng = np.random.default_rng(cfg["seeds"]["random_candidate"])
    n_rand = 20 if smoke else 2000
    rand_picks = rng.integers(0, C.N_CANDIDATES, size=(n_rand, nq))
    rand_worlds = rng.integers(0, C.N_WORLDS, size=n_rand)
    results["public_random"] = fix_rouge_fields(summarize_eval(
        eval_picks_against_worlds(rand_picks, rand_worlds, view, util_v), "public_random", certified=False))

    # A6 independent world
    rng = np.random.default_rng(cfg["seeds"]["independent_world"])
    n_sess = 20 if smoke else 2000
    actual = rng.integers(0, C.N_WORLDS, size=n_sess)
    alt = rng.integers(0, C.N_WORLDS, size=n_sess)
    indep_picks = np.stack([picks_qw[:, int(alt[i])] for i in range(n_sess)])
    ev_ind = eval_picks_against_worlds(indep_picks, actual, view, util_v)
    results["independent_world"] = fix_rouge_fields(summarize_eval(ev_ind, "independent_world", certified=True))
    # MI check: output depends only on alt world, independent of actual
    # empirical: channel from actual world to pick should be nearly identical across actual worlds
    # theoretical MI = 0
    results["independent_world"]["conditional_mi_theoretical"] = 0.0
    results["independent_world"]["rougeL_minus_esa"] = results["independent_world"]["rougeL"] - results["nonprivate_esa"]["rougeL"]

    # A7 uniform among winners
    rng = np.random.default_rng(cfg["seeds"]["uniform_winners"])
    wsets = C.winner_sets(picks_qw)
    uni = np.zeros((n_sess, nq), dtype=np.int16)
    act = rng.integers(0, C.N_WORLDS, size=n_sess)
    for i in range(n_sess):
        for q in range(nq):
            uni[i, q] = int(rng.choice(wsets[q]))
    results["uniform_winners"] = fix_rouge_fields(summarize_eval(
        eval_picks_against_worlds(uni, act, view, util_v), "uniform_winners", certified=True))

    # ranking stability
    stab = C.ranking_stability(inner, picks_qw, cand, rouge[:, :, 2])
    # covariance rank
    for q in range(nq):
        cov = G.population_cov(data["worlds"]["means"][q])
        _, lam, _ = G.support_basis(cov)
        stab[q]["effective_cov_rank"] = int(len(lam))
        # effective rank
        if len(lam):
            p = lam / lam.sum()
            stab[q]["effective_cov_rank_entropy"] = float(np.exp(-(p * np.log(p)).sum()))
        else:
            stab[q]["effective_cov_rank_entropy"] = 0.0

    C.write_json(out / "phase_a_baselines.json", results)
    C.write_json(out / "ranking_stability.json", stab)
    # per-query stores for later gains
    save_npz(out / "cache" / "baseline_query_metrics.npz",
             esa_rougeL=ev_esa["rougeL_q"], esa_regret=ev_esa["regret_q"], esa_fid=ev_esa["fidelity_q"],
             esa_sem=ev_esa["semfid_q"],
             centroid_rougeL=eval_world_independent(a0)["rougeL_q"],
             modal_rougeL=eval_world_independent(a8)["rougeL_q"],
             maxeu_rougeL=eval_world_independent(a9)["rougeL_q"],
             indep_rougeL=ev_ind["rougeL_q"], indep_regret=ev_ind["regret_q"],
             modal_regret=eval_world_independent(a8)["regret_q"],
             maxeu_regret=eval_world_independent(a9)["regret_q"],
             centroid_regret=eval_world_independent(a0)["regret_q"],
             uniform_regret=eval_picks_against_worlds(uni, act, view, util_v)["regret_q"],
             uniform_rougeL=eval_picks_against_worlds(uni, act, view, util_v)["rougeL_q"])
    return results, stab


def phase_math_checks(out, data, util, cfg):
    q = 0
    values = data["worlds"]["means"][q]
    budget = C.mi_budget_for_bound(0.60) / C.SESSION_LENGTH
    w_id = G.verify_w_identity_recovers_original(values, budget, eta=0.0)
    cvx = G.cvxpy_verify_decision_aware(seed=0, dim=4, budget=0.05, eta=1e-3)
    disc = D.cvxpy_verify_discrete(seed=1, nw=4, nk=3, budget=0.08)
    P, _, rank, _ = G.candidate_projection(data["cand"][q])
    proj = G.verify_projection_ranking(values, data["cand"][q], P)
    cal = G.calibrate_original(values, budget)
    cal_da = G.calibrate_decision_aware(values, G.candidate_difference_weights(
        data["cand"][q], util["inner"][q].mean(0), "margin", cfg["decision_aware"]["tau"], cfg["decision_aware"]["topk"]),
        budget, cfg["decision_aware"]["eta"])
    rec = {
        "w_identity": w_id,
        "cvxpy_decision_aware": cvx,
        "cvxpy_discrete": disc,
        "projection_query0": proj,
        "projection_rank_query0": rank,
        "original_info": cal["info"],
        "original_budget": budget,
        "original_feasible": cal["info"] <= budget * 1.001 + 1e-12,
        "margin_info": cal_da["info"],
        "margin_feasible": cal_da["info"] <= budget * 1.001 + 1e-12,
        "inner_cosine_ranking_agreement": util["ranking_agreement"],
    }
    C.write_json(out / "math_checks.json", rec)
    ok = (
        rec["original_feasible"] and rec["margin_feasible"]
        and proj["ranking_agreement"] == 1.0
        and cvx.get("closed_form_feasible")
        and disc.get("ours_feasible")
    )
    rec["passed"] = bool(ok)
    C.write_json(out / "math_checks.json", rec)
    return rec


def phase_main(out, data, util, cfg, smoke=False):
    nq = 10 if smoke else 100
    n_sess = cfg["sessions"]["smoke_sessions"] if smoke else cfg["sessions"]["main_gaussian"]
    B = C.mi_budget_for_bound(cfg["main_membership_bound"])
    b = B / C.SESSION_LENGTH
    C.log(f"main budget B={B:.16f} b={b:.16e} sessions={n_sess} queries={nq}")

    # slice
    view, util_v = slice_data(data, util, nq)

    t0 = time.time()
    cals, proj_info, W_store = build_query_calibrations(view, util_v, b, cfg, nq=nq)
    C.write_json(out / "projection_diagnostics.json", proj_info)
    C.log(f"calibration seconds {time.time()-t0:.2f}")

    # feasibility
    feas = {}
    for name, lst in cals.items():
        infos = [c["info"] for c in lst]
        feas[name] = {
            "max_info": float(np.max(infos)),
            "budget": b,
            "all_feasible": bool(np.all(np.array(infos) <= b * 1.001 + 1e-12)),
            "mean_noise_energy": float(np.mean([c["noise_energy"] for c in lst])),
            "mean_rank": float(np.mean([c["rank"] for c in lst])),
        }
    C.write_json(out / "privacy_feasibility_main.json", feas)

    results = {}
    query_store = {}

    # dynamic M1/M2 from Round 28 if full and not smoke
    if (not smoke) and nq == 100:
        mean_picks, sel_picks, worlds_idx = load_round28_dynamic(n_sess)
        ev = eval_picks_against_worlds(mean_picks, worlds_idx, view, util_v)
        results["mean_embedding_pac_dynamic"] = fix_rouge_fields(summarize_eval(ev, "mean_embedding_pac_dynamic", True, False))
        query_store["mean_embedding_pac_dynamic"] = ev
        ev = eval_picks_against_worlds(sel_picks, worlds_idx, view, util_v)
        results["select_first_onehot_pac_dynamic"] = fix_rouge_fields(summarize_eval(ev, "select_first_onehot_pac_dynamic", True, False))
        query_store["select_first_onehot_pac_dynamic"] = ev
        results["mean_embedding_pac_dynamic"]["source"] = "round28_main_sim_2000"
        results["select_first_onehot_pac_dynamic"]["source"] = "round28_main_sim_2000"
    else:
        picks, worlds_idx = simulate_dynamic_pac(view, util_v, b, n_sess, cfg["seeds"]["sessions"], "mean", nq)
        ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
        results["mean_embedding_pac_dynamic"] = fix_rouge_fields(summarize_eval(ev, "mean_embedding_pac_dynamic", True, False))
        query_store["mean_embedding_pac_dynamic"] = ev
        picks, worlds_idx = simulate_dynamic_pac(view, util_v, b, n_sess, cfg["seeds"]["sessions"] + 1, "onehot", nq)
        ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
        results["select_first_onehot_pac_dynamic"] = fix_rouge_fields(summarize_eval(ev, "select_first_onehot_pac_dynamic", True, False))
        query_store["select_first_onehot_pac_dynamic"] = ev

    static_jobs = [
        ("mean_embedding_pac_static", "mean_static", "mean"),
        ("select_first_onehot_pac_static", "onehot_static", "onehot"),
        ("decision_aware_uniform_pac_static", "da_uniform", "mean"),
        ("decision_aware_frequency_pac_static", "da_frequency", "mean"),
        ("decision_aware_margin_pac_static", "da_margin", "mean"),
        ("decision_aware_semantic_pac_static", "da_semantic", "mean"),
        ("decision_aware_topk_pac_static", "da_topk", "mean"),
        ("exact_candidate_projection_pac_static", "proj_exact", "proj"),
        ("projection_decision_aware_margin_pac_static", "proj_da_margin", "proj"),
    ]
    seed0 = cfg["seeds"]["sessions"]
    for i, (name, cal_name, kind) in enumerate(static_jobs):
        t1 = time.time()
        picks, worlds_idx, extra = simulate_static_gaussian(
            view, util_v, cals[cal_name], kind, n_sess, seed0 + 10 + i, nq=nq)
        ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
        rec = fix_rouge_fields(summarize_eval(ev, name, True, True, extra))
        rec["mean_noise_energy"] = feas[cal_name]["mean_noise_energy"]
        rec["mean_rank"] = feas[cal_name]["mean_rank"]
        rec["max_info"] = feas[cal_name]["max_info"]
        rec["runtime_seconds"] = time.time() - t1
        results[name] = rec
        query_store[name] = ev
        C.log(f"{name} ROUGE-L={rec['rougeL']:.4f} regret={rec['semantic_regret']:.6f} t={rec['runtime_seconds']:.1f}s")
        save_npz(out / "cache" / f"picks_{name}.npz", picks=picks, worlds=worlds_idx)

    # truncated projection noiseless agreement + static PAC
    trunc_rows = []
    for dim in cfg["projection_truncation_dims"]:
        agree = []
        loss = []
        cals_t = []
        for q in range(nq):
            P, _, rank, _ = G.candidate_projection(view["cand"][q], trunc=dim)
            chk = G.verify_projection_ranking(view["worlds"]["means"][q], view["cand"][q], P)
            agree.append(chk["ranking_agreement"])
            loss.append(chk["margin_mae"])
            v = G.project_values(view["worlds"]["means"][q], P)
            cals_t.append(G.calibrate_original(v, b))
        # simulate using truncated projector stored by recomputing in a custom loop
        rng = np.random.default_rng(seed0 + 100 + dim)
        worlds_idx = rng.integers(0, C.N_WORLDS, size=n_sess)
        picks = np.zeros((n_sess, nq), dtype=np.int16)
        projectors = [G.candidate_projection(view["cand"][q], trunc=dim)[0] for q in range(nq)]
        for i in range(n_sess):
            w = int(worlds_idx[i])
            for q in range(nq):
                true_val = projectors[q] @ view["worlds"]["means"][q, w]
                released = G.sample_release(true_val, cals_t[q], rng)
                picks[i, q] = G.pick_from_release(released, view["cand"][q])
        ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
        rec = fix_rouge_fields(summarize_eval(ev, f"truncated_projection_pac_d{dim}", True, True))
        rec["noiseless_ranking_agreement"] = float(np.mean(agree))
        rec["noiseless_margin_mae"] = float(np.mean(loss))
        rec["trunc_dim"] = dim
        rec["strict_decision_preservation"] = False
        results[f"truncated_projection_pac_d{dim}"] = rec
        query_store[f"truncated_projection_pac_d{dim}"] = ev
        trunc_rows.append(rec)
        C.log(f"trunc {dim} agree={rec['noiseless_ranking_agreement']:.4f} ROUGE-L={rec['rougeL']:.4f}")
    C.write_json(out / "truncated_projection.json", trunc_rows)

    C.write_json(out / "main_gaussian_results.json", results)
    # save query metrics
    np.savez_compressed(out / "cache" / "main_query_metrics.npz",
                        **{f"{k}__regret": v["regret_q"] for k, v in query_store.items()},
                        **{f"{k}__rougeL": v["rougeL_q"] for k, v in query_store.items()},
                        **{f"{k}__fid": v["fidelity_q"] for k, v in query_store.items()},
                        **{f"{k}__sem": v["semfid_q"] for k, v in query_store.items()})
    return results, cals, query_store


def slice_data(data, util, nq):
    view = {
        "cand": data["cand"][:nq],
        "rouge": data["rouge"][:nq],
        "same_text": data["same_text"][:nq],
        "disagree": data["disagree"][:nq],
        "worlds": {
            "means": data["worlds"]["means"][:nq],
            "picks": data["worlds"]["picks"][:nq],
            "masks": data["worlds"]["masks"],
        },
        "cands": data["cands"][:nq],
    }
    util_v = {
        "inner": util["inner"][:nq],
        "cosine": util["cosine"][:nq],
        "picks_inner": util["picks_inner"][:nq],
        "picks_cosine": util["picks_cosine"][:nq],
    }
    return view, util_v


def build_utilities(util_v, data_view, kind, alpha=0.5):
    inner = util_v["inner"]
    picks = util_v["picks_inner"]
    cand = data_view["cand"]
    nq, nw, nk = inner.shape
    U = np.zeros_like(inner)
    for q in range(nq):
        if kind == "teacher_alignment":
            U[q] = inner[q]
        elif kind == "decision_fidelity":
            for s in range(nw):
                U[q, s, picks[q, s]] = 1.0
        elif kind == "semantic_fidelity":
            for s in range(nw):
                U[q, s] = cand[q] @ cand[q, picks[q, s]]
        elif kind == "combined":
            ta = inner[q]
            # normalize teacher alignment per world to [0,1]
            lo = ta.min(axis=1, keepdims=True)
            hi = ta.max(axis=1, keepdims=True)
            ta_n = np.where(hi - lo > 1e-12, (ta - lo) / (hi - lo), 0.0)
            sem = np.zeros_like(ta)
            for s in range(nw):
                sem[s] = cand[q] @ cand[q, picks[q, s]]
            U[q] = alpha * ta_n + (1.0 - alpha) * sem
        else:
            raise ValueError(kind)
    return U


def phase_discrete(out, data, util, cfg, smoke=False):
    nq = 10 if smoke else 100
    view, util_v = slice_data(data, util, nq)
    B = C.mi_budget_for_bound(cfg["main_membership_bound"])
    b = B / C.SESSION_LENGTH
    wsets = C.winner_sets(util_v["picks_inner"])
    results = {}
    channels = {}
    variants = [
        ("utility_optimized_discrete_teacher_alignment", "teacher_alignment", None),
        ("utility_optimized_discrete_semantic_fidelity", "semantic_fidelity", None),
        ("utility_optimized_discrete_decision_fidelity", "decision_fidelity", None),
        ("utility_optimized_discrete_combined", "combined", None),
        ("utility_optimized_discrete_teacher_winner_only", "teacher_alignment", "winners"),
    ]
    for name, kind, restrict in variants:
        U = build_utilities(util_v, view, kind, cfg["discrete"]["combined_alpha"])
        q_all = np.zeros((nq, C.N_WORLDS, C.N_CANDIDATES))
        infos = []
        mixed = 0
        t0 = time.time()
        for q in range(nq):
            allowed = wsets[q] if restrict == "winners" else None
            sol = D.optimize_channel(U[q], b, allowed=allowed, n_iter=cfg["discrete"]["ba_iters"])
            if not sol["feasible"]:
                raise RuntimeError(f"infeasible discrete channel {name} query {q} mi={sol['mi']} b={b}")
            q_all[q] = sol["q"]
            infos.append(sol["mi"])
            mixed += int(sol["mixed_with_zero_mi"])
        metrics = D.exact_channel_metrics(
            q_all, util_v["picks_inner"], util_v["inner"], view["cand"], view["rouge"],
            view["same_text"], wsets)
        rec = {
            "method": name,
            "n": "exact",
            "rouge1": rouge_scale(metrics["rouge1"].mean()),
            "rouge2": rouge_scale(metrics["rouge2"].mean()),
            "rougeL": rouge_scale(metrics["rougeL"].mean()),
            "decision_fidelity": float(metrics["decision_fidelity"].mean()),
            "decision_fidelity_text": float(metrics["decision_fidelity_text"].mean()),
            "semantic_fidelity": float(metrics["semantic_fidelity"].mean()),
            "semantic_regret": float(metrics["semantic_regret"].mean()),
            "nonwinner_rate": float(metrics["nonwinner_rate"].mean()),
            "expected_utility": float(metrics["expected_utility"].mean()),
            "max_mi": float(np.max(infos)),
            "mean_mi": float(np.mean(infos)),
            "budget": b,
            "all_feasible": bool(np.max(infos) <= b + 1e-8),
            "n_mixed": mixed,
            "runtime_seconds": time.time() - t0,
            "certified_pac": True,
            "static": True,
            "utility": kind,
            "action_set": "winners" if restrict else "all",
        }
        results[name] = rec
        channels[name] = q_all
        C.write_json(out / "cache" / f"metrics_{name}.json", {k: np.asarray(v).tolist() for k, v in metrics.items()})
        C.log(f"{name} ROUGE-L={rec['rougeL']:.4f} regret={rec['semantic_regret']:.6f} nonwin={rec['nonwinner_rate']:.4f}")

    # B=0 reference: max expected utility channel
    U = build_utilities(util_v, view, "teacher_alignment")
    q_all = np.zeros((nq, C.N_WORLDS, C.N_CANDIDATES))
    for q in range(nq):
        q_all[q] = D.zero_mi_utility_channel(U[q])
    metrics = D.exact_channel_metrics(q_all, util_v["picks_inner"], util_v["inner"], view["cand"],
                                      view["rouge"], view["same_text"], wsets)
    results["zero_budget_max_expected_utility"] = {
        "method": "zero_budget_max_expected_utility",
        "rougeL": rouge_scale(metrics["rougeL"].mean()),
        "rouge1": rouge_scale(metrics["rouge1"].mean()),
        "rouge2": rouge_scale(metrics["rouge2"].mean()),
        "decision_fidelity": float(metrics["decision_fidelity"].mean()),
        "semantic_fidelity": float(metrics["semantic_fidelity"].mean()),
        "semantic_regret": float(metrics["semantic_regret"].mean()),
        "max_mi": 0.0,
        "certified_pac": True,
        "static": True,
    }

    # never-winning analysis on main discrete method
    main_name = "utility_optimized_discrete_teacher_alignment"
    q_all = channels[main_name]
    never_rows = []
    for q in range(nq):
        winners = set(int(x) for x in wsets[q])
        marg = q_all[q].mean(axis=0)
        non = [j for j in range(C.N_CANDIDATES) if j not in winners]
        # compromise: candidate maximizing min-world or mean utility among nonwinners
        mean_u = util_v["inner"][q].mean(axis=0)
        best_non = int(max(non, key=lambda j: mean_u[j])) if non else None
        never_rows.append({
            "query": q,
            "n_winners": len(winners),
            "nonwinner_mass": float(marg[non].sum()) if non else 0.0,
            "best_nonwinner": best_non,
            "best_nonwinner_mean_utility": None if best_non is None else float(mean_u[best_non]),
            "best_winner_mean_utility": float(mean_u[list(winners)].max()),
            "best_nonwinner_mass": None if best_non is None else float(marg[best_non]),
        })
    C.write_json(out / "never_winning_analysis.json", {
        "main": results[main_name],
        "winner_only": results["utility_optimized_discrete_teacher_winner_only"],
        "per_query": never_rows,
        "hypothesis": "A candidate that never wins in any individual world may still be optimal under a tight privacy constraint because it provides a good compromise across multiple worlds.",
    })
    save_npz(out / "cache" / "discrete_channels_main.npz", q=channels[main_name])
    C.write_json(out / "main_discrete_results.json", results)
    return results, channels


def phase_sweep_and_allocation(out, data, util, cfg, smoke=False):
    if smoke:
        C.write_json(out / "privacy_sweep.json", {"skipped_in_smoke": True})
        return {}
    nq = 100
    view, util_v = slice_data(data, util, nq)
    n_sess = cfg["sessions"]["sweep_gaussian"]
    bounds = list(cfg["membership_bounds"])
    sweep = {"0.0": {}, }
    # B=0 gaussian: release nothing private; use max expected utility / public? Spec: independent B=0 reference.
    # For Gaussian, do not divide by zero. Use the zero-MI max-expected-utility candidate.
    # Discrete already has zero budget result.

    methods_static = [
        ("mean_embedding_pac_static", "mean"),
        ("decision_aware_margin_pac_static", "mean"),
        ("exact_candidate_projection_pac_static", "proj"),
        ("select_first_onehot_pac_static", "onehot"),
    ]
    for bound in bounds:
        B = C.mi_budget_for_bound(bound)
        b = B / C.SESSION_LENGTH
        C.log(f"sweep bound={bound} B={B:.8f}")
        cals, _, _ = build_query_calibrations(view, util_v, b, cfg, nq=nq)
        key = f"{bound:.2f}"
        sweep[key] = {"B": B, "b": b, "methods": {}}
        mapping = {
            "mean_embedding_pac_static": ("mean_static", "mean"),
            "decision_aware_margin_pac_static": ("da_margin", "mean"),
            "exact_candidate_projection_pac_static": ("proj_exact", "proj"),
            "select_first_onehot_pac_static": ("onehot_static", "onehot"),
        }
        for name, (cal_name, kind) in mapping.items():
            picks, worlds_idx, extra = simulate_static_gaussian(
                view, util_v, cals[cal_name], kind, n_sess, cfg["seeds"]["sessions"] + int(bound * 1000), nq=nq)
            ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
            rec = fix_rouge_fields(summarize_eval(ev, name, True, True, extra))
            sweep[key]["methods"][name] = rec
        # discrete exact
        U = build_utilities(util_v, view, "teacher_alignment")
        wsets = C.winner_sets(util_v["picks_inner"])
        q_all = np.zeros((nq, C.N_WORLDS, C.N_CANDIDATES))
        max_mi = 0.0
        for q in range(nq):
            sol = D.optimize_channel(U[q], b, n_iter=cfg["discrete"]["ba_iters"])
            if not sol["feasible"]:
                raise RuntimeError("sweep discrete infeasible")
            q_all[q] = sol["q"]
            max_mi = max(max_mi, sol["mi"])
        metrics = D.exact_channel_metrics(q_all, util_v["picks_inner"], util_v["inner"], view["cand"],
                                          view["rouge"], view["same_text"], wsets)
        sweep[key]["methods"]["utility_optimized_discrete_teacher_alignment"] = {
            "rougeL": rouge_scale(metrics["rougeL"].mean()),
            "decision_fidelity": float(metrics["decision_fidelity"].mean()),
            "semantic_regret": float(metrics["semantic_regret"].mean()),
            "semantic_fidelity": float(metrics["semantic_fidelity"].mean()),
            "max_mi": max_mi,
            "B": B,
        }
        # reuse Round 28 dynamic curves when available
        curve_path = C.R28_OUT / "cache" / f"curve_{bound:.3f}.npz"
        if curve_path.exists():
            z = np.load(curve_path, allow_pickle=True)
            results = z["results"]
            worlds_idx = np.array([int(r["world"]) for r in results])
            for src, name in (("pac_mean", "mean_embedding_pac_dynamic"), ("pac_select", "select_first_onehot_pac_dynamic")):
                picks = np.stack([np.asarray(r["picks"][src], dtype=np.int16) for r in results])
                ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
                sweep[key]["methods"][name] = fix_rouge_fields(summarize_eval(ev, name, True, False))
                sweep[key]["methods"][name]["source"] = str(curve_path.name)
        C.write_json(out / "privacy_sweep.json", sweep)

    # budget allocation on discrete teacher alignment, offline
    B = C.mi_budget_for_bound(0.60)
    U = build_utilities(util_v, view, "teacher_alignment")
    wsets = C.winner_sets(util_v["picks_inner"])
    # zero-cost: identical utility rows across worlds
    zero_cost = []
    for q in range(nq):
        zero_cost.append(bool(np.max(np.abs(U[q] - U[q, :1])) <= 1e-12))
    zero_cost = np.array(zero_cost)
    # F1 uniform already main
    # F2
    b_f2 = np.zeros(nq)
    n_var = int((~zero_cost).sum())
    if n_var:
        b_f2[~zero_cost] = B / n_var
    # F3 uncertainty weights
    stab = C.read_json(out / "ranking_stability.json")
    weights = np.array([
        (s["winner_entropy"] + 1e-6) * s["n_winners"] * (s["candidate_rougeL_std"] + 1e-6)
        for s in stab
    ], dtype=np.float64)
    weights[zero_cost] = 0.0
    if weights.sum() <= 0:
        weights[:] = 1.0
    b_f3 = B * weights / weights.sum()
    # F4 utility-aware curves
    grid = np.linspace(0.0, max(B / max(n_var, 1) * 2, B / nq * 4), 9)
    curves = np.zeros((nq, len(grid)))
    for q in range(nq):
        for g, bg in enumerate(grid):
            sol = D.optimize_channel(U[q], float(bg), n_iter=120)
            # expected regret under teacher alignment
            regret = 0.0
            for s in range(C.N_WORLDS):
                u = util_v["inner"][q, s]
                regret += (1.0 / C.N_WORLDS) * float(sol["q"][s] @ (u.max() - u))
            curves[q, g] = regret
    b_f4, _ = D.allocate_utility_aware(curves, B, grid)
    # evaluate allocations exactly
    alloc_results = {}
    for label, budgets in (
        ("uniform", np.full(nq, B / nq)),
        ("zero_cost_reallocation", b_f2),
        ("uncertainty_allocation", b_f3),
        ("utility_aware_allocation", b_f4),
    ):
        q_all = np.zeros((nq, C.N_WORLDS, C.N_CANDIDATES))
        mi_sum = 0.0
        for q in range(nq):
            sol = D.optimize_channel(U[q], float(budgets[q]), n_iter=cfg["discrete"]["ba_iters"])
            if not sol["feasible"]:
                raise RuntimeError(f"allocation {label} infeasible q={q}")
            q_all[q] = sol["q"]
            mi_sum += sol["mi"]
        metrics = D.exact_channel_metrics(q_all, util_v["picks_inner"], util_v["inner"], view["cand"],
                                          view["rouge"], view["same_text"], wsets)
        alloc_results[label] = {
            "rougeL": rouge_scale(metrics["rougeL"].mean()),
            "semantic_regret": float(metrics["semantic_regret"].mean()),
            "decision_fidelity": float(metrics["decision_fidelity"].mean()),
            "semantic_fidelity": float(metrics["semantic_fidelity"].mean()),
            "mi_sum": mi_sum,
            "B": B,
            "feasible_session": bool(mi_sum <= B + 1e-6),
            "budgets": budgets.tolist(),
            "offline": True,
            "n_zero_cost": int(zero_cost.sum()),
        }
        C.log(f"alloc {label} regret={alloc_results[label]['semantic_regret']:.6f} ROUGE-L={alloc_results[label]['rougeL']:.4f}")
    C.write_json(out / "budget_allocation.json", alloc_results)
    C.write_json(out / "privacy_sweep.json", sweep)
    return sweep


def phase_posterior_adaptive_discrete(out, data, util, cfg, smoke=False):
    """P4 extra: posterior-adaptive discrete selection. Does not affect main static results."""
    if smoke:
        return {"skipped_in_smoke": True}
    nq = 100
    view, util_v = slice_data(data, util, nq)
    B = C.mi_budget_for_bound(0.60)
    # Use remaining budget uniformly over remaining queries, conditioned on posterior.
    n_sess = 100
    rng = np.random.default_rng(cfg["seeds"]["discrete_sample"])
    worlds_idx = rng.integers(0, C.N_WORLDS, size=n_sess)
    picks = np.zeros((n_sess, nq), dtype=np.int16)
    mi_ok = True
    U = util_v["inner"]
    t0 = time.time()
    for i in range(n_sess):
        prior = np.full(C.N_WORLDS, 1.0 / C.N_WORLDS)
        spent = 0.0
        w = int(worlds_idx[i])
        for q in range(nq):
            remain_q = nq - q
            b_t = max((B - spent) / remain_q, 0.0)
            sol = D.optimize_channel(U[q], b_t, prior=prior, n_iter=80)
            if sol["mi"] > b_t + 1e-7:
                mi_ok = False
            j = int(rng.choice(C.N_CANDIDATES, p=sol["q"][w]))
            picks[i, q] = j
            # posterior update from released candidate
            like = sol["q"][:, j]
            post = prior * like
            z = post.sum()
            prior = post / z if z > 0 else prior
            spent += sol["mi"]
        if spent > B + 1e-5:
            mi_ok = False
    ev = eval_picks_against_worlds(picks, worlds_idx, view, util_v)
    rec = fix_rouge_fields(summarize_eval(ev, "utility_optimized_discrete_posterior_adaptive", True, False))
    rec["sessions"] = n_sess
    rec["conditional_mi_feasible"] = mi_ok
    rec["runtime_seconds"] = time.time() - t0
    rec["note"] = "Extra dynamic experiment; main M5 remains the static channel."
    C.write_json(out / "posterior_adaptive_discrete.json", rec)
    return rec


def run(smoke=False):
    cfg = C.load_config()
    if smoke:
        cfg = dict(cfg)
        cfg["out"] = "outputs/samsum/round29_smoke"
    out = C.out_dir(cfg)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "stages").mkdir(parents=True, exist_ok=True)
    status_write(out, current_phase="start", completed_tasks=[], total_tasks=10,
                 failed_tasks=[], upload_status="pending", smoke=smoke)
    failed = []
    try:
        C.log("load caches")
        data = C.load_main_cache()
        data["same_text"] = C.text_agreement_matrix(data["cands"])
        util = C.utility_tensors(data["worlds"], data["cand"])
        data["disagree"] = np.any(util["picks_inner"] != util["picks_inner"][:, :1], axis=1)
        C.write_json(out / "utility_meta.json", {
            "inner_shape": list(util["inner"].shape),
            "cosine_shape": list(util["cosine"].shape),
            "inner_cosine_ranking_agreement": util["ranking_agreement"],
            "disagreeing_queries": int(data["disagree"].sum()),
            "ranking_convention": "inner_product",
        })
        if not is_done(out, "diagnostics") or smoke:
            status_write(out, current_phase="diagnostics")
            phase_diagnostics(out, data, util, cfg, smoke=smoke)
            if not smoke:
                mark_done(out, "diagnostics")
        if not is_done(out, "math_checks") or smoke:
            status_write(out, current_phase="math_checks")
            checks = phase_math_checks(out, data, util, cfg)
            if not checks.get("passed"):
                C.log("math checks reported issues; see math_checks.json")
            if not smoke:
                mark_done(out, "math_checks")
        if not is_done(out, "main") or smoke:
            status_write(out, current_phase="main")
            phase_main(out, data, util, cfg, smoke=smoke)
            if not smoke:
                mark_done(out, "main")
        if not is_done(out, "discrete") or smoke:
            status_write(out, current_phase="discrete")
            phase_discrete(out, data, util, cfg, smoke=smoke)
            if not smoke:
                mark_done(out, "discrete")
        if not smoke and not is_done(out, "sweep_allocation"):
            status_write(out, current_phase="sweep_allocation")
            phase_sweep_and_allocation(out, data, util, cfg, smoke=False)
            mark_done(out, "sweep_allocation")
        if not smoke and not is_done(out, "posterior_adaptive"):
            status_write(out, current_phase="posterior_adaptive")
            try:
                phase_posterior_adaptive_discrete(out, data, util, cfg, smoke=False)
                mark_done(out, "posterior_adaptive")
            except Exception as e:
                failed.append({"task": "posterior_adaptive", "error": str(e)})
                C.log(f"posterior adaptive failed: {e}")
        status_write(out, current_phase="pipeline_done", failed_tasks=failed,
                     estimated_remaining_time=0)
        C.write_json(out / "runtime_pipeline.json", {
            "seconds": time.time() - START,
            "peak_cpu_memory_gb": peak_cpu_gb(),
            "smoke": smoke,
            "failed": failed,
        })
        C.log("pipeline finished")
        return 0
    except Exception:
        status_write(out, current_phase="failed", error=traceback.format_exc(), failed_tasks=failed + ["pipeline"])
        traceback.print_exc()
        return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.out:
        # allow override by writing env-like: mutate config load via env
        os.environ["ROUND29_OUT"] = args.out
    raise SystemExit(run(smoke=args.smoke))


if __name__ == "__main__":
    main()
