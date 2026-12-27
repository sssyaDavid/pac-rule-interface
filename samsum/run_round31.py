#!/usr/bin/env python3
"""Round 31 pipeline."""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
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

import round29_core as C29
import round30_budget as B30
import round31_bayesian as BY
import round31_core as C
import round31_crossquery as XQ
import round31_semantic as SEM
import round31_voi as VOI

START = time.time()
G = {}


def peak_cpu_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def progress(out, **kwargs):
    prev = C.read_json(out / "progress.json", {}) or {}
    prev.update(kwargs)
    prev["elapsed_time"] = time.time() - START
    prev["peak_cpu_memory_gb"] = peak_cpu_gb()
    prev["git_commit"] = C.git_commit()
    C.write_json(out / "progress.json", prev)
    C.write_json(out / "status.json", prev)


def mark(out, name):
    (out / "stages").mkdir(parents=True, exist_ok=True)
    (out / "stages" / f"{name}.done").write_text(time.strftime("%F %T") + "\n")


def stage_done(out, name):
    return (out / "stages" / f"{name}.done").exists()


def audit(out):
    missing = []
    r27 = REPO / "outputs" / "samsum" / "round27"
    for i in range(100):
        if not (r27 / "arrays" / f"{i:04d}.npz").exists() or not (r27 / "text_cache" / f"{i:04d}.json").exists():
            missing.append(i)
    rec = {"passed": not missing, "missing_slots": missing, "llm_generation": False}
    C.write_json(out / "cache_audit.json", rec)
    if missing:
        raise FileNotFoundError(f"missing Round 27 slots {missing[:8]}")


def query_features(data):
    rows = []
    for q in range(100):
        st = C.winner_stats(data["picks"][q])
        st["query"] = q
        winners = np.flatnonzero(np.bincount(data["picks"][q], minlength=100))
        if len(winners) >= 2:
            gram = data["kernel"][q][np.ix_(winners, winners)]
            st["winner_semantic_distance"] = float(1.0 - gram[np.triu_indices(len(winners), 1)].mean())
        else:
            st["winner_semantic_distance"] = 0.0
        rows.append(st)
    return rows


def build_allocations(data, B, features, voi_at_ref, svoi_at_ref, cross_at_ref, voi_values, cfg):
    picks = data["picks"]
    active = np.array([f["winner_count"] > 1 for f in features])
    alloc = {}
    alloc["P0"] = np.full(100, B / 100.0)
    alloc["P1"] = B30.schedule(picks, B, "P1")["budgets"]
    alloc["P2"] = B30.schedule(picks, B, "P2", alpha=1.0)["budgets"]
    eps = cfg["margin_epsilon"]
    margin_w = np.array([1.0 / (f["margin"] + eps) if f["winner_count"] > 1 else 0.0 for f in features])
    alloc["P3"], _ = VOI.allocate_proportional(margin_w, B, active)
    alloc["P4"], fb4 = VOI.allocate_proportional(np.maximum(np.asarray(voi_at_ref), 0.0), B, active)
    units, obj = VOI.dp_allocate(voi_values, cfg["voi_grid_steps"])
    greedy = VOI.greedy_allocate(voi_values, cfg["voi_grid_steps"])
    greedy_obj = float(sum(voi_values[q, greedy[q]] for q in range(len(greedy))))
    step = B / cfg["voi_grid_steps"]
    alloc["P5"] = units * step
    if alloc["P5"].sum() > B:
        alloc["P5"] *= B / alloc["P5"].sum()
    alloc["P6"], fb6 = VOI.allocate_proportional(np.maximum(np.asarray(cross_at_ref), 0.0), B, active)
    alloc["P7"], fb7 = VOI.allocate_proportional(np.maximum(np.asarray(svoi_at_ref), 0.0), B, active)
    meta = {
        "P4_fallback": fb4,
        "P6_fallback": fb6,
        "P7_fallback": fb7,
        "P5_objective": obj,
        "P5_greedy_objective": greedy_obj,
        "P5_units": units.tolist(),
        "P5_greedy_units": greedy.tolist(),
        "sums": {k: float(v.sum()) for k, v in alloc.items()},
        "approximation": "P5 sums single-query VOI at the initial prior; this is not a globally optimal dynamic session policy.",
        "negative_mc_weights_clipped_to_zero": True,
    }
    for k, v in alloc.items():
        if v.sum() > B + 1e-9:
            raise RuntimeError(f"{k} exceeds B")
        if np.any(v < -1e-15):
            raise RuntimeError(f"{k} negative budget")
    return alloc, meta


def _init(payload):
    G.clear()
    G.update(payload)


def _eval_task(task):
    seed, session, world, budgets, query_ids, run_mean = task
    data = G["data"]
    rng = np.random.default_rng([seed, session, 7])
    decoded, charged, diag = BY.simulate_session(data, world, budgets, rng, query_ids)
    metrics = {}
    for name, pk in decoded.items():
        metrics[name] = C.query_metrics(pk, world, data, query_ids)
    if run_mean:
        rng_m = np.random.default_rng([seed, session, 9])
        mean_picks = BY.simulate_mean(data, world, float(np.mean(budgets)), rng_m, query_ids)
        metrics["mean_pac"] = C.query_metrics(mean_picks, world, data, query_ids)
    return {
        "metrics": metrics,
        "diag": diag,
        "charged": charged,
        "world": int(world),
        "seed": int(seed),
        "query_ids": np.asarray(query_ids),
    }


def run_eval(data, tasks, workers):
    payload = {"data": data}
    if workers <= 1 or len(tasks) < 4:
        _init(payload)
        return [_eval_task(t) for t in tasks]
    ctx = mp.get_context("fork")
    with ctx.Pool(workers, initializer=_init, initargs=(payload,)) as pool:
        return pool.map(_eval_task, tasks, chunksize=2)


def aggregate(results, n_queries_total=100):
    methods = list(results[0]["metrics"].keys())
    metric_names = list(results[0]["metrics"][methods[0]].keys())
    sums = {m: {k: np.zeros(n_queries_total) for k in metric_names} for m in methods}
    counts = np.zeros(n_queries_total)
    sess = {m: {k: [] for k in ("rougeL", "fidelity", "regret")} for m in methods}
    seeds = []
    diag_sum = {k: 0.0 for k in results[0]["diag"]}
    diag_n = 0
    for rec in results:
        qids = rec["query_ids"]
        counts[qids] += 1
        seeds.append(rec["seed"])
        for m in methods:
            for k in metric_names:
                sums[m][k][qids] += rec["metrics"][m][k]
            for k in sess[m]:
                sess[m][k].append(float(np.mean(rec["metrics"][m][k])))
        for k in diag_sum:
            diag_sum[k] += float(np.mean(rec["diag"][k]))
        diag_n += 1
    summary = {}
    query = {}
    session = {"seed": np.asarray(seeds, dtype=np.int32)}
    for m in methods:
        query[m] = {}
        summary[m] = {"n_sessions": len(results)}
        for k in metric_names:
            qmean = np.divide(sums[m][k], np.maximum(counts, 1))
            query[m][k] = qmean
            scale = 100.0 if k.startswith("rouge") else 1.0
            summary[m][k] = float(np.mean([np.mean(rec["metrics"][m][k]) for rec in results]) * scale)
        summary[m]["session_fidelity"] = sess[m]["fidelity"]
        summary[m]["session_rougeL"] = sess[m]["rougeL"]
        session[f"{m}__fidelity"] = np.asarray(sess[m]["fidelity"], dtype=np.float64)
        session[f"{m}__rougeL"] = np.asarray(sess[m]["rougeL"], dtype=np.float64)
        session[f"{m}__regret"] = np.asarray(sess[m]["regret"], dtype=np.float64)
    diag = {k: diag_sum[k] / max(diag_n, 1) for k in diag_sum}
    net = diag["wrong_to_correct"] - diag["correct_to_wrong"]
    fid_gap = diag["full_fid"] - diag["history_fid"]
    diag["net_gain"] = net
    diag["fidelity_gap_full_minus_history"] = fid_gap
    diag["net_gain_matches_fidelity_gap"] = abs(net - fid_gap) < 1e-9
    return summary, query, diag, session


def make_main_tasks(seeds, sessions_per_seed, budgets, query_ids, run_mean):
    tasks = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        worlds = rng.integers(0, C.N_WORLDS, size=sessions_per_seed)
        for s in range(sessions_per_seed):
            tasks.append((seed, s, int(worlds[s]), budgets, query_ids, run_mean))
    return tasks


def _voi_curve_task(task):
    q, grid, n_mc, seed = task
    data = G["data"]
    rng = np.random.default_rng([seed, q, 11])
    vals = np.zeros(len(grid))
    change = np.zeros(len(grid))
    for gi, b in enumerate(grid):
        rec = VOI.estimate_query_voi(data, q, float(b), n_mc, rng)
        vals[gi] = rec["voi"]
        change[gi] = rec["change_prob"]
    return q, vals, change


def _ref_task(task):
    q, b_ref, n_mc, seed = task
    data = G["data"]
    rng = np.random.default_rng([seed, q, 13])
    voi = VOI.estimate_query_voi(data, q, b_ref, n_mc, rng)
    svoi = SEM.estimate_svoi(data, q, b_ref, max(16, n_mc // 2), rng)
    future = list(range(q, 100))
    cross = XQ.estimate_cross_voi(data, q, b_ref, max(12, n_mc // 3), rng, future)
    ana = VOI.two_winner_analytic_voi(data["picks"][q], b_ref)
    check = None
    if ana is not None:
        mc = VOI.estimate_query_voi(data, q, b_ref, max(n_mc, 64), rng)
        check = {"query": q, "analytic": ana["voi"], "mc": mc["voi"], "abs_diff": abs(ana["voi"] - mc["voi"])}
    return q, voi, svoi, cross, check


def precompute_voi(data, B, cfg, out, n_mc, workers):
    cache = out / "cache" / "voi_grid.npz"
    ref_path = out / "voi_reference.json"
    if cache.exists() and ref_path.exists() and stage_done(out, "voi"):
        z = np.load(cache)
        ref = C.read_json(ref_path)
        C.log("resume VOI cache")
        return z["grid"], z["values"], ref["voi"], ref["svoi"], ref["cross_voi"]

    steps = cfg["voi_grid_steps"]
    grid = np.linspace(0.0, B, steps + 1)
    t0 = time.time()
    tasks = [(q, grid, n_mc, cfg["voi_seed"]) for q in range(100)]
    values = np.zeros((100, steps + 1))
    changes = np.zeros((100, steps + 1))
    payload = {"data": data}
    if workers <= 1:
        _init(payload)
        rows = [_voi_curve_task(t) for t in tasks]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init, initargs=(payload,)) as pool:
            rows = pool.map(_voi_curve_task, tasks, chunksize=1)
    for q, vals, ch in rows:
        values[q] = vals
        changes[q] = ch
        if q % 20 == 0:
            C.log(f"VOI query {q}/100")
    np.savez_compressed(cache, grid=grid, values=values, changes=changes)

    b_ref = B / 100.0
    ref_tasks = [(q, b_ref, n_mc, cfg["voi_seed"]) for q in range(100)]
    if workers <= 1:
        _init(payload)
        ref_rows = [_ref_task(t) for t in ref_tasks]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init, initargs=(payload,)) as pool:
            ref_rows = pool.map(_ref_task, ref_tasks, chunksize=1)
    voi_ref = [None] * 100
    svoi_ref = [None] * 100
    cross_ref = [None] * 100
    analytic = []
    details = [None] * 100
    for q, voi, svoi, cross, check in ref_rows:
        voi_ref[q] = voi["voi"]
        svoi_ref[q] = svoi["svoi"]
        cross_ref[q] = cross["cross_voi"]
        details[q] = {
            "query": q,
            "voi": voi,
            "svoi": svoi,
            "cross": cross,
        }
        if check is not None:
            analytic.append(check)
    C.write_json(ref_path, {
        "b_ref": b_ref,
        "voi": voi_ref,
        "svoi": svoi_ref,
        "cross_voi": cross_ref,
        "direct_voi": [d["cross"]["direct_voi"] for d in details],
        "indirect_voi": [d["cross"]["indirect_voi"] for d in details],
        "change_prob": [d["voi"]["change_prob"] for d in details],
        "two_winner_checks": analytic,
        "mean_voi_curve": values.mean(axis=0).tolist(),
        "grid": grid.tolist(),
        "runtime_seconds": time.time() - t0,
        "n_mc": n_mc,
        "note": "VOI uses prior-predictive worlds and independent simulation noise. The hidden evaluation world is not used.",
    })
    C.log(f"VOI precompute finished in {time.time()-t0:.1f}s")
    return grid, values, voi_ref, svoi_ref, cross_ref


def deterministic_baselines(data):
    centroid = C29.public_centroid_picks(data["cand"])
    b0 = {k: [] for k in ("rouge1", "rouge2", "rougeL", "fidelity", "text_fidelity", "semantic_fidelity", "regret")}
    b1 = {k: [] for k in b0}
    prior_sem = {k: [] for k in b0}
    modal = np.array([C.winner_stats(data["picks"][q])["modal"] for q in range(100)])
    import round30_semantic as S30
    sem_prior = np.array([S30.prior_semantic_mbr(data["picks"][q], data["kernel"][q]) for q in range(100)])
    for w in range(C.N_WORLDS):
        m0 = C.query_metrics(centroid, w, data)
        m1 = C.query_metrics(data["picks"][:, w], w, data)
        ms = C.query_metrics(sem_prior, w, data)
        for store, met in ((b0, m0), (b1, m1), (prior_sem, ms)):
            for k in store:
                scale = 100.0 if k.startswith("rouge") else 1.0
                store[k].append(float(np.mean(met[k]) * scale))
    def avg(store):
        return {k: float(np.mean(v)) for k, v in store.items()} | {"n_worlds": C.N_WORLDS}
    exact_modal = float(np.mean([np.mean(modal == data["picks"][:, w]) for w in range(C.N_WORLDS)]))
    return {
        "B0_public_centroid": avg(b0),
        "B1_nonprivate_esa": avg(b1),
        "exact_prior_semantic": avg(prior_sem),
        "exact_prior_modal_fidelity": exact_modal,
    }


def session_length_experiment(data, B, cfg, voi_values, workers, out):
    path = out / "session_length.json"
    if path.exists() and stage_done(out, "session_length"):
        C.log("resume session length")
        return C.read_json(path)
    results = {}
    perms = cfg["session_length_permutations"]
    draws = cfg["session_length_world_draws"]
    for T in cfg["session_lengths"]:
        C.log(f"session length T={T}")
        all_results_uniform = []
        all_results_p5 = []
        n_sessions = 0
        for pi, pseed in enumerate(perms):
            order = np.random.default_rng(pseed).permutation(100)
            groups = [order[i:i + T] for i in range(0, 100, T)]
            for gi, qids in enumerate(groups):
                qids = np.asarray(qids, dtype=int)
                sub_values = voi_values[qids]
                units, _ = VOI.dp_allocate(sub_values, cfg["voi_grid_steps"])
                b_p5 = units * (B / cfg["voi_grid_steps"])
                b_uni = np.full(len(qids), B / len(qids))
                for d in range(draws):
                    world = int(np.random.default_rng([pseed, T, gi, d]).integers(0, C.N_WORLDS))
                    all_results_uniform.append((31000 + pi, n_sessions, world, b_uni, qids, False))
                    all_results_p5.append((32000 + pi, n_sessions, world, b_p5, qids, False))
                    n_sessions += 1
        uni = run_eval(data, all_results_uniform, workers)
        p5 = run_eval(data, all_results_p5, workers)
        sum_u, _, diag_u, _ = aggregate(uni)
        sum_p, _, diag_p, _ = aggregate(p5)
        results[str(T)] = {
            "n_sessions": n_sessions,
            "query_evaluations": int(sum(len(t[4]) for t in all_results_uniform)),
            "T": T,
            "uniform": {
                "noisy_argmax": {k: v for k, v in sum_u["noisy_argmax"].items() if not str(k).startswith("session_")},
                "full_map": {k: v for k, v in sum_u["full_map"].items() if not str(k).startswith("session_")},
                "history_map": {k: v for k, v in sum_u["history_map"].items() if not str(k).startswith("session_")},
                "prior_modal": {k: v for k, v in sum_u["prior_modal"].items() if not str(k).startswith("session_")},
                "semantic_mbr": {k: v for k, v in sum_u["semantic_mbr"].items() if not str(k).startswith("session_")},
                "prior_semantic": {k: v for k, v in sum_u["prior_semantic"].items() if not str(k).startswith("session_")},
            },
            "p5_full_map": {k: v for k, v in sum_p["full_map"].items() if not str(k).startswith("session_")},
            "diag_uniform": diag_u,
            "note": "Each session resets both the privacy budget and the true world. Query coverage uses permutations and non-overlapping groups.",
        }
        C.write_json(path, results)
    return results


def budget_sweep(data, B, cfg, workers, out, smoke=False):
    path = out / "budget_sweep.json"
    if path.exists() and stage_done(out, "budget_sweep"):
        return C.read_json(path)
    scales = [0.25, 0.5, 1.0, 2.0, 4.0]
    seeds = [cfg["seeds"][0]]
    sps = 20 if smoke else 200
    qids = np.arange(10 if smoke else 100)
    rows = []
    for scale in scales:
        budgets = np.full(len(qids), (scale * B) / len(qids))
        tasks = make_main_tasks(seeds, sps, budgets, qids, False)
        results = run_eval(data, tasks, workers)
        summary, _, diag, _ = aggregate(results)
        rows.append({
            "scale": scale,
            "budget": scale * B,
            "membership_note": "Only scale=1.0 is the pre-registered 60% session budget. Other scales are sensitivity checks.",
            "full_map_fidelity": summary["full_map"]["fidelity"],
            "history_map_fidelity": summary["history_map"]["fidelity"],
            "prior_modal_fidelity": summary["prior_modal"]["fidelity"],
            "noisy_fidelity": summary["noisy_argmax"]["fidelity"],
            "gain_full_minus_history": summary["full_map"]["fidelity"] - summary["history_map"]["fidelity"],
            "gain_full_minus_prior": summary["full_map"]["fidelity"] - summary["prior_modal"]["fidelity"],
            "bound_sqrt_b_over_2": math.sqrt((scale * B) / (2.0 * len(qids))),
            "n_sessions": len(results),
        })
        C.log(f"budget sweep scale={scale} gain={rows[-1]['gain_full_minus_history']:.6f}")
    C.write_json(path, rows)
    return rows


def strip_sessions(summary):
    out = {}
    for k, v in summary.items():
        if isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in v.items() if not str(kk).startswith("session_")}
        else:
            out[k] = v
    return out


def assemble_table(main, baselines):
    p0 = main["P0"]
    table = {
        "B0_public_centroid": baselines["B0_public_centroid"],
        "B1_nonprivate_esa": baselines["B1_nonprivate_esa"],
        "B2_mean_pac": strip_sessions({"x": p0.get("mean_pac")})["x"] if p0.get("mean_pac") else None,
        "B3_prior_modal_matched": strip_sessions({"x": p0["prior_modal"]})["x"],
        "B4_prior_semantic_matched": strip_sessions({"x": p0["prior_semantic"]})["x"],
        "M0_original_onehot": strip_sessions({"x": p0["noisy_argmax"]})["x"],
        "M1_bayesian_map": strip_sessions({"x": p0["full_map"]})["x"],
        "history_map": strip_sessions({"x": p0["history_map"]})["x"],
        "M2_entropy_bayesian": strip_sessions({"x": main["P2"]["full_map"]})["x"],
        "M3_margin_bayesian": strip_sessions({"x": main["P3"]["full_map"]})["x"],
        "M4_voi_weighted_bayesian": strip_sessions({"x": main["P4"]["full_map"]})["x"],
        "M5_voi_optimized_bayesian": strip_sessions({"x": main["P5"]["full_map"]})["x"],
        "M6_cross_query_voi": strip_sessions({"x": main["P6"]["full_map"]})["x"],
        "M7_semantic_voi": strip_sessions({"x": main["P7"]["semantic_mbr"]})["x"],
        "M8_bayesian_semantic": strip_sessions({"x": p0["semantic_mbr"]})["x"],
        "exact_prior_modal_fidelity": baselines["exact_prior_modal_fidelity"],
        "exact_prior_semantic": baselines["exact_prior_semantic"],
        "P0_diag": p0.get("_diag"),
        "runtime": {k: main[k].get("_runtime") for k in main},
    }
    return table


def run(mode="full"):
    cfg = C.load_config()
    smoke = mode == "smoke"
    if smoke:
        cfg = dict(cfg)
        cfg["out"] = "outputs/samsum/round31_smoke"
        cfg["voi_grid_steps"] = 20
    out = C.out_dir(cfg)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "stages").mkdir(parents=True, exist_ok=True)
    progress(out, current_phase="start", mode=mode, failed_tasks=[], upload_status="pending")
    try:
        audit(out)
        data = C.load_experiment()
        B = C.mi_budget_for_bound(0.60)
        if abs(B - cfg["main_budget_nats"]) > 1e-12:
            raise RuntimeError("budget mismatch")
        features = query_features(data)
        C.write_json(out / "query_features.json", features)
        n_mc = 8 if smoke else cfg["voi_mc"]
        workers = 1 if smoke else cfg["workers"]
        progress(out, current_phase="voi")
        grid, values, voi_ref, svoi_ref, cross_ref = precompute_voi(data, B, cfg, out, n_mc, workers)
        alloc, meta = build_allocations(data, B, features, voi_ref, svoi_ref, cross_ref, values, cfg)
        C.write_json(out / "allocations.json", {"meta": meta, "budgets": {k: v.tolist() for k, v in alloc.items()}})
        mark(out, "voi")

        if smoke:
            seeds, sps = [cfg["seeds"][0]], 20
            qids = np.arange(10)
        else:
            seeds, sps = cfg["seeds"], cfg["sessions_per_seed"]
            qids = np.arange(100)

        progress(out, current_phase="main")
        main = {}
        for key in ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7"):
            summary_path = out / "cache" / f"summary_{key}.json"
            query_path = out / "cache" / f"query_{key}.npz"
            session_path = out / "cache" / f"session_{key}.npz"
            if summary_path.exists() and query_path.exists() and session_path.exists() and not smoke:
                C.log(f"resume {key}")
                main[key] = C.read_json(summary_path)
                continue
            budgets = alloc[key][: len(qids)] if smoke else alloc[key]
            if smoke:
                budgets = np.asarray(budgets, dtype=float)
                if budgets.sum() > 0:
                    budgets = budgets * (B / budgets.sum())
            tasks = make_main_tasks(seeds, sps, budgets, qids, run_mean=(key == "P0" and not smoke))
            t0 = time.time()
            results = run_eval(data, tasks, workers)
            summary, query, diag, session = aggregate(results, n_queries_total=100)
            summary["_runtime"] = time.time() - t0
            summary["_diag"] = diag
            main[key] = summary
            np.savez_compressed(query_path, **{f"{m}__{k}": query[m][k] for m in query for k in query[m]})
            np.savez_compressed(session_path, **session)
            C.write_json(summary_path, summary)
            C.log(f"{key} done in {summary['_runtime']:.1f}s fid_map={summary['full_map']['fidelity']:.4f}")
            progress(out, current_phase=f"main_{key}", last_method=key)

        baselines = deterministic_baselines(data)
        C.write_json(out / "baselines.json", baselines)
        C.write_json(out / "exact_prior.json", {
            "modal_fidelity": baselines["exact_prior_modal_fidelity"],
            "semantic": baselines["exact_prior_semantic"],
        })
        table = assemble_table(main, baselines)
        C.write_json(out / "main_results.json", table)
        mark(out, "main")

        if not smoke:
            progress(out, current_phase="session_length")
            session_length_experiment(data, B, cfg, values, workers, out)
            mark(out, "session_length")
            progress(out, current_phase="budget_sweep")
            budget_sweep(data, B, cfg, workers, out, smoke=False)
            mark(out, "budget_sweep")

        progress(out, current_phase="pipeline_done", runtime_seconds=time.time() - START)
        C.write_json(out / "runtime.json", {"seconds": time.time() - START, "peak_cpu_memory_gb": peak_cpu_gb(), "mode": mode})
        C.log(f"Round 31 {mode} finished")
        return 0
    except Exception:
        progress(out, current_phase="failed", error=traceback.format_exc())
        traceback.print_exc()
        return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], default="full")
    args = p.parse_args()
    raise SystemExit(run(args.mode))


if __name__ == "__main__":
    main()
