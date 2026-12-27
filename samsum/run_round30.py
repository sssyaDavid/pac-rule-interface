#!/usr/bin/env python3
"""Round 30 pipeline: Bayesian, adaptive-budget, and semantic One-hot PAC."""
from __future__ import annotations

import argparse
import json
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
import round30_bayesian as B
import round30_budget as BUD
import round30_core as C

START = time.time()
G = {}


def peak_cpu_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def progress(out: Path, **kwargs):
    prev = C.read_json(out / "progress.json", {}) or {}
    prev.update(kwargs)
    prev["elapsed_time"] = time.time() - START
    prev["peak_cpu_memory_gb"] = peak_cpu_gb()
    prev["git_commit"] = C.git_commit()
    C.write_json(out / "progress.json", prev)
    C.write_json(out / "status.json", prev)


def mark(out: Path, name: str):
    (out / "stages").mkdir(parents=True, exist_ok=True)
    (out / "stages" / f"{name}.done").write_text(time.strftime("%F %T") + "\n")


def done(out: Path, name: str) -> bool:
    return (out / "stages" / f"{name}.done").exists()


def audit_cache(out: Path):
    missing = []
    r27 = REPO / "outputs" / "samsum" / "round27"
    for i in range(100):
        if not (r27 / "arrays" / f"{i:04d}.npz").exists():
            missing.append(f"arrays/{i:04d}.npz")
        if not (r27 / "text_cache" / f"{i:04d}.json").exists():
            missing.append(f"text_cache/{i:04d}.json")
    r29 = C.R29_OUT / "phase_a_baselines.json"
    rec = {
        "passed": not missing and r29.exists(),
        "missing": missing,
        "round29_baselines_present": r29.exists(),
        "llm_generation": False,
        "note": "Round 30 reuses Round 27 caches and Round 29 baseline summaries.",
    }
    C.write_json(out / "cache_audit.json", rec)
    if not rec["passed"]:
        raise FileNotFoundError(f"cache audit failed: {missing[:8]}")
    return rec


def reproduce_baselines(out: Path, data):
    util = data["util"]
    nq = data["cand"].shape[0]
    # deterministic / cached Round 29 numbers
    r29 = C.read_json(C.R29_OUT / "phase_a_baselines.json", {})
    r29g = C.read_json(C.R29_OUT / "main_gaussian_results.json", {})
    r29d = C.read_json(C.R29_OUT / "main_discrete_results.json", {})
    esa = r29.get("nonprivate_esa", {})
    modal = r29.get("modal_winner", {})
    checks = {
        "nonprivate_esa_rougeL": esa.get("rougeL"),
        "mean_pac_rougeL": (r29g.get("mean_embedding_pac_dynamic") or {}).get("rougeL"),
        "onehot_pac_rougeL": (r29g.get("select_first_onehot_pac_dynamic") or {}).get("rougeL"),
        "onehot_pac_fidelity": (r29g.get("select_first_onehot_pac_dynamic") or {}).get("decision_fidelity"),
        "modal_rougeL": modal.get("rougeL"),
        "modal_fidelity": modal.get("decision_fidelity"),
        "targets": {
            "nonprivate_esa": 29.75,
            "mean_pac": 27.30,
            "onehot_pac": 29.62,
            "onehot_fidelity": 0.6433,
            "modal_rougeL": 29.69,
            "modal_fidelity": 0.8705,
        },
    }
    ok = (
        abs(checks["nonprivate_esa_rougeL"] - 29.75) < 0.05
        and abs(checks["mean_pac_rougeL"] - 27.30) < 0.08
        and abs(checks["onehot_pac_rougeL"] - 29.62) < 0.08
        and abs(checks["onehot_pac_fidelity"] - 0.6433) < 0.02
        and abs(checks["modal_rougeL"] - 29.69) < 0.05
        and abs(checks["modal_fidelity"] - 0.8705) < 0.02
    )
    checks["passed"] = bool(ok)
    checks["round29_discrete_rougeL"] = (r29d.get("utility_optimized_discrete_teacher_alignment") or {}).get("rougeL")
    C.write_json(out / "reproduction_check.json", checks)
    if not ok:
        raise RuntimeError(f"Round 29 reproduction check failed: {checks}")
    # store baseline query metrics for later comparisons
    cand = data["cand"]
    picks = data["picks"]
    worlds = np.arange(C.N_WORLDS)
    # ESA averaged over worlds
    esa_fid = []
    modal_picks = C29.modal_winner_picks(picks)
    maxeu = C29.max_expected_utility_picks(data["inner"])
    centroid = C29.public_centroid_picks(cand)
    return {
        "modal_picks": modal_picks,
        "maxeu_picks": maxeu,
        "centroid_picks": centroid,
        "checks": checks,
    }


def _init_worker(payload):
    G.clear()
    G.update(payload)


def _run_session(task):
    seed, session, world, schedule_name, budgets, nq, hybrid, mean_too = task
    data = G["data"]
    rng = np.random.default_rng([seed, session, {"P0": 1, "P1": 2, "P2": 3}[schedule_name]])
    decoded, charged, trace, diag = B.simulate_onehot_session(
        data, world, budgets, rng, nq, hybrid, collect_diag=True)
    mean_picks = None
    if mean_too:
        rng_m = np.random.default_rng([seed, session, 9])
        mean_picks = B.simulate_mean_session(data, world, float(budgets.mean() if schedule_name != "P0" else budgets[0]), rng_m, nq)
        # Mean PAC uses uniform per-query budget B/T for the baseline comparison.
        if schedule_name != "P0":
            mean_picks = None
    metrics = {}
    for name, pk in decoded.items():
        metrics[name] = C.query_metrics_for_picks(pk, world, data, nq=nq)
    if mean_picks is not None:
        metrics["mean_pac"] = C.query_metrics_for_picks(mean_picks, world, data, nq=nq)
    return {
        "seed": seed,
        "session": session,
        "world": int(world),
        "schedule": schedule_name,
        "metrics": metrics,
        "charged": charged,
        "trace": trace,
        "diag": diag,
        "budget_sum": float(np.sum(budgets)),
    }


def accumulate(results, nq):
    methods = list(results[0]["metrics"].keys())
    metric_names = list(results[0]["metrics"][methods[0]].keys())
    sums = {m: {k: np.zeros(nq) for k in metric_names} for m in methods}
    sess = {m: {k: [] for k in metric_names} for m in methods}
    diag_sum = {k: np.zeros(nq) for k in results[0]["diag"]}
    charged_sum = np.zeros(nq)
    trace_sum = np.zeros(nq)
    budget_sums = []
    for rec in results:
        budget_sums.append(rec["budget_sum"])
        charged_sum += rec["charged"][:nq]
        trace_sum += rec["trace"][:nq]
        for k in diag_sum:
            diag_sum[k] += rec["diag"][k][:nq]
        for m in methods:
            for k in metric_names:
                vals = rec["metrics"][m][k]
                sums[m][k] += vals
                sess[m][k].append(float(np.mean(vals)))
    n = len(results)
    summary = {}
    query = {}
    for m in methods:
        summary[m] = {}
        query[m] = {}
        for k in metric_names:
            qmean = sums[m][k] / n
            query[m][k] = qmean
            scale = 100.0 if k.startswith("rouge") else 1.0
            summary[m][k] = float(qmean.mean() * scale)
        summary[m]["n_sessions"] = n
        summary[m]["session_rougeL"] = sess[m]["rougeL"]
        summary[m]["session_fidelity"] = sess[m]["fidelity"]
        summary[m]["session_regret"] = sess[m]["regret"]
    diag = {k: (v / n).tolist() for k, v in diag_sum.items()}
    return summary, query, {
        "charged_mean": (charged_sum / n).tolist(),
        "trace_mean": (trace_sum / n).tolist(),
        "diag_mean": diag,
        "max_budget_sum": float(max(budget_sums)),
        "n_sessions": n,
    }


def run_schedule(data, out, schedule_name, budgets, seeds, sessions_per_seed, nq, workers, hybrid, mean_too, tag):
    tasks = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        worlds = rng.integers(0, C.N_WORLDS, size=sessions_per_seed)
        for s in range(sessions_per_seed):
            tasks.append((seed, s, int(worlds[s]), schedule_name, budgets, nq, hybrid, mean_too))
    C.log(f"{tag} {schedule_name}: {len(tasks)} sessions, nq={nq}")
    t0 = time.time()
    payload = {"data": data}
    if workers <= 1 or len(tasks) < 4:
        _init_worker(payload)
        results = [_run_session(t) for t in tasks]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(payload,)) as pool:
            results = pool.map(_run_session, tasks, chunksize=2)
    summary, query, extra = accumulate(results, nq)
    extra["runtime_seconds"] = time.time() - t0
    extra["seconds_per_session"] = extra["runtime_seconds"] / max(len(tasks), 1)
    C.write_json(out / "cache" / f"summary_{tag}_{schedule_name}.json", summary)
    np.savez_compressed(
        out / "cache" / f"query_{tag}_{schedule_name}.npz",
        **{f"{m}__{k}": query[m][k] for m in query for k in query[m]},
    )
    C.write_json(out / "cache" / f"diag_{tag}_{schedule_name}.json", extra)
    C.log(f"{tag} {schedule_name} done in {extra['runtime_seconds']:.1f}s")
    return summary, query, extra


def deterministic_baselines(data, nq):
    """World-averaged metrics for methods that ignore the true world or use it fully."""
    out = {}
    methods = {
        "public_centroid": np.repeat(C29.public_centroid_picks(data["cand"][:nq])[None, :], C.N_WORLDS, axis=0),
        "modal_winner": np.repeat(C29.modal_winner_picks(data["picks"][:nq])[None, :], C.N_WORLDS, axis=0),
        "max_expected_utility": np.repeat(C29.max_expected_utility_picks(data["inner"][:nq])[None, :], C.N_WORLDS, axis=0),
        "nonprivate_esa": data["picks"][:nq].T,
    }
    # prior semantic MBR
    prior_mbr = np.zeros(nq, dtype=int)
    for q in range(nq):
        import round30_semantic as S
        prior_mbr[q] = S.prior_semantic_mbr(data["picks"][q], data["kernel"][q])
    methods["prior_semantic_mbr"] = np.repeat(prior_mbr[None, :], C.N_WORLDS, axis=0)
    for name, picks_wq in methods.items():
        acc = None
        for w in range(C.N_WORLDS):
            met = C.query_metrics_for_picks(picks_wq[w], w, data, nq=nq)
            if acc is None:
                acc = {k: np.zeros(nq) for k in met}
            for k in met:
                acc[k] += met[k]
        query = {k: acc[k] / C.N_WORLDS for k in acc}
        summary = {k: float(query[k].mean() * (100.0 if k.startswith("rouge") else 1.0)) for k in query}
        summary["n_sessions"] = C.N_WORLDS
        out[name] = {"summary": summary, "query": query}
    return out


def independent_world(data, nq, n_sessions, seed):
    rng = np.random.default_rng(seed)
    actual = rng.integers(0, C.N_WORLDS, size=n_sessions)
    alt = rng.integers(0, C.N_WORLDS, size=n_sessions)
    acc = None
    for i in range(n_sessions):
        pk = data["picks"][:nq, int(alt[i])]
        met = C.query_metrics_for_picks(pk, int(actual[i]), data, nq=nq)
        if acc is None:
            acc = {k: np.zeros(nq) for k in met}
        for k in met:
            acc[k] += met[k]
    query = {k: acc[k] / n_sessions for k in acc}
    summary = {k: float(query[k].mean() * (100.0 if k.startswith("rouge") else 1.0)) for k in query}
    summary["n_sessions"] = n_sessions
    summary["conditional_mi"] = 0.0
    return {"summary": summary, "query": query}


def run(mode="full"):
    cfg = C.load_config()
    smoke = mode == "smoke"
    pilot = mode == "pilot"
    if smoke:
        cfg = dict(cfg)
        cfg["out"] = "outputs/samsum/round30_smoke"
    elif pilot:
        cfg = dict(cfg)
        cfg["out"] = "outputs/samsum/round30_pilot"
    out = C.out_dir(cfg)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    (out / "stages").mkdir(parents=True, exist_ok=True)
    progress(out, current_phase="start", failed_tasks=[], upload_status="pending", mode=mode)
    try:
        audit_cache(out)
        data = C.load_experiment()
        nq = 10 if smoke else 100
        # slice data views used by workers: keep full arrays but pass nq
        progress(out, current_phase="reproduction")
        base = reproduce_baselines(out, data)
        mark(out, "audit")

        Btot = C.mi_budget_for_bound(cfg["main_membership_bound"])
        if abs(Btot - cfg["main_budget_nats"]) > 1e-12:
            raise RuntimeError(f"budget mismatch {Btot}")
        picks = data["picks"][:nq]
        schedules = {
            "P0": BUD.schedule(picks, Btot, "P0"),
            "P1": BUD.schedule(picks, Btot, "P1"),
            "P2": BUD.schedule(picks, Btot, "P2", alpha=cfg["entropy_alpha_main"]),
        }
        C.write_json(out / "budget_schedules.json", {
            k: {kk: vv for kk, vv in rec.items() if kk != "budgets"} | {"budgets": rec["budgets"].tolist()}
            for k, rec in schedules.items()
        })
        for rec in schedules.values():
            if not rec["feasible"]:
                raise RuntimeError("budget schedule exceeds B")

        if smoke:
            seeds, sps, workers = [cfg["seeds"][0]], 20, 1
        elif pilot:
            seeds, sps, workers = [cfg["seeds"][0]], 100, min(cfg["workers"], 16)
        else:
            seeds, sps, workers = cfg["seeds"], cfg["sessions_per_seed"], cfg["workers"]

        hybrid = cfg["hybrid_lambda_sensitivity"]
        progress(out, current_phase="main_sim")
        main = {}
        for name in ("P0", "P1", "P2"):
            summary, query, extra = run_schedule(
                data, out, name, schedules[name]["budgets"][:nq] if nq < 100 else schedules[name]["budgets"],
                seeds, sps, nq, workers, hybrid, mean_too=(name == "P0"), tag="main")
            main[name] = {"summary": summary, "extra": extra}
        # deterministic baselines
        det = deterministic_baselines(data, nq)
        indep = independent_world(data, nq, 20 if smoke else 2000, cfg["seeds"][0] + 17)
        C.write_json(out / "baselines.json", {
            "deterministic": {k: v["summary"] for k, v in det.items()},
            "independent_world": indep["summary"],
            "round29_reproduction": base["checks"],
        })
        np.savez_compressed(
            out / "cache" / "baseline_query.npz",
            **{f"{m}__{k}": det[m]["query"][k] for m in det for k in det[m]["query"]},
            **{f"independent_world__{k}": indep["query"][k] for k in indep["query"]},
        )

        # assemble main method table
        table = assemble_main(main, det, indep)
        C.write_json(out / "main_results.json", table)
        mark(out, "main")

        if not smoke:
            progress(out, current_phase="entropy_sensitivity")
            sens = {}
            for alpha in cfg["entropy_alpha_sensitivity"]:
                if abs(alpha - 1.0) < 1e-12:
                    sens[str(alpha)] = {"reused_main_P2": True}
                    continue
                sch = BUD.schedule(picks, Btot, "P2", alpha=alpha)
                summary, query, extra = run_schedule(
                    data, out, "P2", sch["budgets"], seeds[:1], 100 if not pilot else 40,
                    nq, workers, hybrid, False, tag=f"alpha{alpha}")
                sens[str(alpha)] = {"summary": {k: summary[k] for k in ("noisy_argmax", "full_map", "semantic_mbr")},
                                    "extra": {k: extra[k] for k in extra if k != "diag_mean"}}
            C.write_json(out / "entropy_sensitivity.json", sens)
            mark(out, "sensitivity")

        if mode == "full":
            progress(out, current_phase="sweep")
            sweep = {}
            sweep_seeds = cfg["seeds"][:1]
            sweep_sps = cfg["sweep_sessions"]
            for bound in cfg["membership_bounds_sweep"]:
                Bb = C.mi_budget_for_bound(bound)
                key = f"{bound:.2f}"
                sweep[key] = {"B": Bb, "schedules": {}}
                for name in ("P0", "P2"):
                    sch = BUD.schedule(data["picks"], Bb, name, alpha=1.0)
                    summary, query, extra = run_schedule(
                        data, out, name, sch["budgets"], sweep_seeds, sweep_sps, 100,
                        workers, [1.0], False, tag=f"sweep{key}")
                    sweep[key]["schedules"][name] = {
                        "noisy_argmax": summary["noisy_argmax"],
                        "full_map": summary["full_map"],
                        "semantic_mbr": summary["semantic_mbr"],
                        "expected_esa": summary["expected_esa"],
                        "runtime_seconds": extra["runtime_seconds"],
                    }
                C.write_json(out / "privacy_sweep.json", sweep)
            # zero-information reference already in baselines
            mark(out, "sweep")

        progress(out, current_phase="pipeline_done", peak_cpu_memory_gb=peak_cpu_gb(),
                 runtime_seconds=time.time() - START)
        C.write_json(out / "runtime.json", {
            "seconds": time.time() - START,
            "peak_cpu_memory_gb": peak_cpu_gb(),
            "mode": mode,
        })
        C.log(f"Round 30 {mode} finished")
        return 0
    except Exception:
        progress(out, current_phase="failed", error=traceback.format_exc())
        traceback.print_exc()
        return 1


def assemble_main(main, det, indep):
    p0 = main["P0"]["summary"]
    p1 = main["P1"]["summary"]
    p2 = main["P2"]["summary"]
    table = {
        "B0_public_centroid": det["public_centroid"]["summary"],
        "B1_nonprivate_esa": det["nonprivate_esa"]["summary"],
        "B2_mean_pac": p0.get("mean_pac"),
        "B3_M0_original_onehot": p0["noisy_argmax"],
        "B4_modal_winner": det["modal_winner"]["summary"],
        "B5_max_expected_utility": det["max_expected_utility"]["summary"],
        "B6_independent_world": indep["summary"],
        "A2_prior_modal": p0["prior_modal"],
        "A3_history_map": p0["history_map"],
        "A4_M1_full_map": p0["full_map"],
        "M2a_active_noisy": p1["noisy_argmax"],
        "M2b_entropy_noisy": p2["noisy_argmax"],
        "M3a_active_map": p1["full_map"],
        "M3b_entropy_map": p2["full_map"],
        "M4_semantic_mbr": p0["semantic_mbr"],
        "M5_entropy_semantic_mbr": p2["semantic_mbr"],
        "M6_entropy_expected_esa": p2["expected_esa"],
        "prior_semantic_mbr": det["prior_semantic_mbr"]["summary"],
        "semantic_mbr_winners_uniform": p0["semantic_mbr_winners"],
        "text_map_uniform": p0["text_map"],
    }
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        key = f"hybrid_{lam:.2f}"
        if key in p0:
            table[key] = p0[key]
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "pilot", "full"], default="full")
    args = p.parse_args()
    raise SystemExit(run(args.mode))


if __name__ == "__main__":
    main()
