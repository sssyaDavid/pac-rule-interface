"""Round 28 orchestrator: cache audit, simulations, analysis, report. No LLM generation."""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / ".deps"))

import round27_core as C27  # noqa: E402
import round28_core as C  # noqa: E402
import round28_analysis as A  # noqa: E402
import round28_dp as D  # noqa: E402
import round28_pac as P  # noqa: E402
import round28_validate as V  # noqa: E402
import round28_zero_mi as Z  # noqa: E402


def workers_default():
    return max(1, min(24, (os.cpu_count() or 4) - 2))


def cache_audit(cfg, out):
    r27 = C.REPO / cfg["source_round27"]
    plan, arrays, hashes, refs, cands = C.load_round27_arrays(r27)
    worlds = C.build_worlds(arrays)
    nq = len(plan["query_indices"])
    norms = {
        "cand": [float(np.linalg.norm(arrays["cand_emb"], axis=-1).min()),
                 float(np.linalg.norm(arrays["cand_emb"], axis=-1).max())],
        "pac": [float(np.linalg.norm(arrays["pac_emb"], axis=-1).min()),
                float(np.linalg.norm(arrays["pac_emb"], axis=-1).max())],
        "dp": [float(np.linalg.norm(arrays["dp_emb"], axis=-1).min()),
               float(np.linalg.norm(arrays["dp_emb"], axis=-1).max())],
    }
    C27.check_masks(worlds["masks"], C.N_TEACHERS)
    groups = np.asarray(plan["pac_group_train_ids"])
    disjoint = len(set(groups.ravel().tolist())) == groups.size
    audit = {
        "passed": True,
        "n_queries": nq,
        "query_indices": plan["query_indices"],
        "candidate_hashes_sha256": C.sha256_json(hashes),
        "embedding_dims": {k: list(arrays[k].shape) for k in ("cand_emb", "pac_emb", "dp_emb")},
        "embedding_norm_minmax": norms,
        "world_masks_ok": True,
        "pac_groups_disjoint": disjoint,
        "disagreeing_queries": int(worlds["disagree"].sum()),
        "rouge_primary": cfg["rouge_primary"],
        "seeds_round27": plan.get("seeds"),
        "forbid_llm_generation": True,
        "missing": [],
        "reference_hashes_sha256": C.sha256_json(refs),
        "candidate_order_sha256": C.sha256_json(cands),
        "teacher_group_shape": list(groups.shape),
        "world_mask_shape": list(worlds["masks"].shape),
        "world_mask_row_sums": [int(worlds["masks"][0].sum()), int(worlds["masks"][-1].sum())],
        "rouge_implementation": "cached rouge_score from Round 27; primary is non-stemmed",
        "privacy_budgets": cfg["pac_reference_budgets_nats"],
        "detail": "Round 27 cache loaded; no new candidates or teachers generated",
    }
    if nq != cfg["queries"] and not cfg.get("smoke"):
        audit["passed"] = False
        audit["detail"] = f"expected {cfg['queries']} queries, found {nq}"
    C.write_json(out / "cache_audit.json", C.json_safe(audit))
    C.write_json(out / "experiment_manifest.json", C.json_safe({
        "round": 28, "git_commit": C.git_commit(), "config": cfg,
        "source_round27": str(r27), "created": time.strftime("%F %T"),
        "nature": cfg["nature"],
    }))
    return plan, arrays, worlds, audit


def reproduce_round27(cfg, out, arrays, worlds):
    summary_path = C.REPO / cfg["source_round27"] / "summary.csv"
    stored = {}
    with open(summary_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["variant"] == "plain":
                stored[row["method"]] = float(row["rougeL"])
    public = C.public_centroid_picks(arrays["cand_emb"])
    public_rl = float(100 * arrays["cand_rouge_plain"][np.arange(len(public)), public, 2].mean())
    nonpriv = []
    for w in range(C.N_WORLDS):
        picks = worlds["picks"][:, w]
        nonpriv.append(100 * arrays["cand_rouge_plain"][np.arange(len(picks)), picks, 2].mean())
    nonpriv_rl = float(np.mean(nonpriv))
    rows = []
    checks = []

    def add(method, recomputed, stored_key, tol, deterministic):
        ref = stored.get(stored_key)
        diff = None if ref is None else recomputed - ref
        ok = ref is not None and abs(diff) <= tol
        rows.append([method, recomputed, ref, diff, tol, ok, deterministic])
        checks.append(ok)

    add("public_centroid", public_rl, "public_centroid", 0.02, True)
    add("nonprivate_esa_pac", nonpriv_rl, "nonprivate_esa_pac", 0.05, True)
    # Stochastic Round 27 methods: compare stored summary to itself after reloading picks
    r27 = C.REPO / cfg["source_round27"]
    dp = np.load(r27 / "arrays" / "dp_picks.npz")
    pac = np.load(r27 / "arrays" / "pac_picks.npz")
    rouge = arrays["cand_rouge_plain"]
    dp_rl = float(100 * np.mean([rouge[np.arange(rouge.shape[0]), dp["eps1"][r], 2].mean() for r in range(len(dp["eps1"]))]))
    add("dp_esa_eps1", dp_rl, "dp_esa_eps1", 0.02, False)
    pac_picks = pac["main_picks"][:, 0, 0, :]  # mia060, select
    pac_rl = float(100 * np.mean([rouge[np.arange(rouge.shape[0]), pac_picks[s], 2].mean() for s in range(len(pac_picks))]))
    add("pac_select_mia060", pac_rl, "pac_select_mia060", 0.02, False)
    mean_picks = pac["main_picks"][:, 0, 1, :]
    mean_rl = float(100 * np.mean([rouge[np.arange(rouge.shape[0]), mean_picks[s], 2].mean() for s in range(len(mean_picks))]))
    add("pac_mean_mia060", mean_rl, "pac_mean_mia060", 0.05, False)
    gauss_picks = pac["main_picks"][:, 0, 2, :]
    gauss_rl = float(100 * np.mean([rouge[np.arange(rouge.shape[0]), gauss_picks[s], 2].mean() for s in range(len(gauss_picks))]))
    add("gauss_matched_mia060", gauss_rl, "gauss_matched_mia060", 0.05, False)

    # Re-run Round 27 main PAC/Gaussian sessions with the original seeds.
    rerun = rerun_round27_main(arrays, worlds, cfg)
    tol_s = 1.0 if cfg.get("smoke") else 0.15
    tol_m = 1.5 if cfg.get("smoke") else 0.25
    add("pac_select_mia060_rerun", rerun["pac_select"], "pac_select_mia060", tol_s, False)
    add("pac_mean_mia060_rerun", rerun["pac_mean"], "pac_mean_mia060", tol_m, False)
    add("gauss_matched_mia060_rerun", rerun["gauss"], "gauss_matched_mia060", tol_m, False)
    checks.append(bool(rerun.get("session0_picks_match_stored")))
    rows.append(["session0_picks_match_stored", rerun.get("session0_picks_match_stored"), True, None, None,
                 bool(rerun.get("session0_picks_match_stored")), True])
    C.write_json(out / "round27_rerun.json", C.json_safe(rerun))

    with open(out / "round27_reproduction.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "recomputed_rougeL", "stored_rougeL", "diff", "tol", "ok", "deterministic"])
        w.writerows(rows)
    passed = all(checks)
    md = ["# Round 27 reproduction audit", "",
          f"Passed: {passed}", "",
          "Deterministic methods were recomputed from cached embeddings.",
          "Stored Round 27 picks were rescored from the ROUGE cache.",
          "Round 27 main PAC/Gaussian sessions were also re-simulated with the original seeds.",
          "This is a cache-level reproduction, not a new LLM generation.", ""]
    for r in rows:
        if isinstance(r[1], float):
            md.append(f"- {r[0]}: recomputed {r[1]:.4f}, stored {r[2]}, diff {r[3]}, ok={r[5]}")
        else:
            md.append(f"- {r[0]}: {r[1]}, ok={r[5]}")
    (out / "round27_reproduction_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "rows": rows,
        "narrative": ("确定性基线与 Round 27 缓存一致；随机方法同时核对了已保存 picks 的 ROUGE，"
                      "并用 Round 27 原种子重跑了主会话。"
                      + ("全部落在预设容差内。" if passed else "存在超出容差的项目，见 reproduction csv。")),
        "pac_select_picks": pac_picks,
        "pac_worlds": pac["main_worlds"],
    }


def rerun_round27_main(arrays, worlds, cfg):
    """Re-simulate Round 27 main PAC/Gaussian with the original seeds."""
    import round27_eval as E27
    nses = 8 if cfg.get("smoke") else 200
    settings = {"main": {
        "masks": worlds["masks"], "means": worlds["means"], "picks": worlds["picks"],
        "onehot": worlds["onehot"], "disagree": worlds["disagree"],
    }}
    budgets = {"mia060": cfg["pac_reference_budgets_nats"]["mia060"]}
    sigma, bound = C27.matched_gaussian_sigma(worlds["masks"], arrays["cand_emb"].shape[0], 0.60, C.N_TEACHERS, 1.0)
    E27.G.update(settings=settings, cand=arrays["cand_emb"], budgets=budgets,
                 sigmas={"main": {"mia060": sigma}})
    rouge = arrays["cand_rouge_plain"]
    acc = {"select": [], "mean": [], "gauss": []}
    pick_match = None
    stored = np.load(C.REPO / cfg["source_round27"] / "arrays" / "pac_picks.npz")
    for s in range(nses):
        res = E27.run_session(("main", s))
        picks = res["picks"][0]  # [3, Q]
        for mi, name in enumerate(("select", "mean", "gauss")):
            acc[name].append(100 * rouge[np.arange(rouge.shape[0]), picks[mi], 2].mean())
        if s == 0:
            pick_match = bool(np.array_equal(picks, stored["main_picks"][0, 0]))
    return {
        "sessions": nses,
        "pac_select": float(np.mean(acc["select"])),
        "pac_mean": float(np.mean(acc["mean"])),
        "gauss": float(np.mean(acc["gauss"])),
        "session0_picks_match_stored": pick_match,
        "sigma": float(sigma),
        "bound": float(bound),
        "note": "Re-run uses Round 27 seeds. Smoke uses 8 sessions; full run uses 200.",
    }


def robustness_check(worlds, arrays, cfg, workers, out):
    nses = 4 if cfg.get("smoke") else 200
    rows = []
    for seed in cfg["seeds"]["robustness"]:
        sim, _ = P.simulate_methods(
            worlds, ("pac_select", "pac_mean", "g7_select_iso_mi"),
            cfg["main_membership_bound"], nses, int(seed), workers,
            cache_path=out / "cache" / f"robust_{seed}.npz")
        rec = {"seed": seed, "sessions": nses}
        for m in ("pac_select", "pac_mean", "g7_select_iso_mi"):
            _, scores, fid, _ = P.pack_method_scores(sim, m, arrays["cand_rouge_plain"])
            rec[m] = float(100 * scores[:, :, 2].mean())
            rec[m + "_fidelity"] = float(fid.mean())
        rows.append(rec)
    return {"rows": rows}


def write_summary(out, bank, cfg):
    rows = []
    for name, rec in sorted(bank.items()):
        stats = C.summarise_scores(rec["plain"], cfg["seeds"]["bootstrap"], repeats_boot=int(cfg["bootstrap_resamples"]))
        rows.append([name, stats["n_repeats"], *[round(float(x), 4) for x in stats["mean"]],
                     round(float(stats["query_ci95_low"][2]), 4), round(float(stats["query_ci95_high"][2]), 4)])
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_repeats", "rouge1", "rouge2", "rougeL", "query_ci95_low_L", "query_ci95_high_L"])
        w.writerows(rows)
    return rows


def run(args):
    cfg = C.load_config(args.config)
    if args.smoke:
        cfg = dict(cfg)
        cfg["smoke"] = True
        cfg["main_sessions"] = 8
        cfg["curve_sessions"] = 4
        cfg["dp_repeats"] = 8
        cfg["zero_mi_repeats"] = 8
        cfg["bootstrap_resamples"] = 200
        cfg["out"] = args.out or "outputs/samsum/round28_smoke"
    out = C.REPO / (args.out or cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "stages").mkdir(exist_ok=True)
    (out / "cache").mkdir(exist_ok=True)
    t0 = time.time()
    completed = []
    C.write_status(out, experiment_status="RUNNING", stage="start", completed_stages=completed,
                   git_commit=C.git_commit(), smoke=bool(cfg.get("smoke")))
    workers = args.workers or workers_default()

    try:
        if not C.stage_done(out, "cache_audit"):
            C.write_status(out, stage="cache_audit")
            plan, arrays, worlds, audit = cache_audit(cfg, out)
            C.mark_stage(out, "cache_audit")
        else:
            plan, arrays, hashes, refs, cands = C.load_round27_arrays(C.REPO / cfg["source_round27"])
            worlds = C.build_worlds(arrays)
        completed.append("cache_audit")

        if not C.stage_done(out, "reproduction"):
            C.write_status(out, stage="reproduction", completed_stages=completed)
            repro = reproduce_round27(cfg, out, arrays, worlds)
            C.write_json(out / "cache" / "repro_meta.json", {"passed": repro["passed"], "status": repro["status"],
                                                             "narrative": repro["narrative"]})
            C.save_npz(out / "cache" / "r27_pac_select_mia060.npz", picks=repro["pac_select_picks"],
                       worlds=repro["pac_worlds"])
            C.mark_stage(out, "reproduction")
        else:
            meta = C.read_json(out / "cache" / "repro_meta.json")
            z = np.load(out / "cache" / "r27_pac_select_mia060.npz")
            repro = {"passed": meta["passed"], "status": meta["status"], "narrative": meta["narrative"],
                     "pac_select_picks": z["picks"], "pac_worlds": z["worlds"]}
        completed.append("reproduction")

        if not C.stage_done(out, "zero_mi"):
            C.write_status(out, stage="zero_mi", completed_stages=completed)
            zero = Z.run_zero_mi(worlds, arrays, cfg, repro["pac_select_picks"], repro["pac_worlds"])
            # persist compact scored means
            C.write_json(out / "zero_mi_diagnostics.json", C.json_safe(zero["diagnostics"]))
            C.write_json(out / "zero_mi_theorem.json", C.json_safe(zero["theorem"]))
            np.savez_compressed(out / "cache" / "support.npz",
                                support_size=zero["support"]["support_size"],
                                entropy=zero["support"]["entropy"],
                                maxp=zero["support"]["maxp"],
                                margin=zero["support"]["margin"],
                                mode=zero["support"]["mode"],
                                probs=zero["support"]["probs"])
            # save picks for later scoring
            payload = {}
            for name, rec in zero["methods"].items():
                payload[name] = np.asarray(rec["picks"])
            np.savez_compressed(out / "cache" / "zero_mi_picks.npz", **payload)
            C.mark_stage(out, "zero_mi")
        completed.append("zero_mi")

        if not C.stage_done(out, "dp"):
            C.write_status(out, stage="dp", completed_stages=completed)
            dp_methods, dp_acct = D.run_all_dp(arrays, worlds, cfg, C.REPO / cfg["source_round27"])
            C.write_json(out / "privacy_accounting.json", C.json_safe({"dp": dp_acct}))
            payload = {}
            for name, rec in dp_methods.items():
                payload[name] = np.asarray(rec["picks"])
            np.savez_compressed(out / "cache" / "dp_picks.npz", **payload)
            C.mark_stage(out, "dp")
        completed.append("dp")

        if not C.stage_done(out, "main_sim"):
            C.write_status(out, stage="main_sim", completed_stages=completed)
            results, cal = P.simulate_methods(
                worlds, P.MAIN_METHODS, cfg["main_membership_bound"],
                int(cfg["main_sessions"]), cfg["seeds"]["pac_sessions"], workers,
                cache_path=out / "cache" / "main_sim.npz")
            C.write_json(out / "main_calibration.json", C.json_safe(cal))
            C.mark_stage(out, "main_sim")
        else:
            z = np.load(out / "cache" / "main_sim.npz", allow_pickle=True)
            results, cal = z["results"].tolist(), z["cal"].item()
        completed.append("main_sim")

        curves = {}
        if not C.stage_done(out, "curves"):
            C.write_status(out, stage="curves", completed_stages=completed)
            bounds = [b for b in cfg["membership_bounds"] if b > 0.5]
            curve_rows = {m: [] for m in P.CURVE_METHODS}
            fid_rows = []
            for bound in bounds:
                nses = int(cfg["main_sessions"] if abs(bound - 0.60) < 1e-12 else cfg["curve_sessions"])
                if abs(bound - 0.60) < 1e-12:
                    sim, _ = results, cal
                else:
                    sim, _ = P.simulate_methods(
                        worlds, P.CURVE_METHODS, bound, nses, cfg["seeds"]["curve"], workers,
                        cache_path=out / "cache" / f"curve_{bound:.3f}.npz")
                mi = C.mi_budget_for_bound(bound)
                for m in P.CURVE_METHODS:
                    picks, scores, fid, att = P.pack_method_scores(sim, m, arrays["cand_rouge_plain"])
                    mode = C.support_and_probs(worlds["picks"])["mode"]
                    curve_rows[m].append({"bound": bound, "mi": mi, "rougeL": float(100 * scores[:, :, 2].mean()),
                                          "fidelity": float(fid.mean()), "attack": float(att.mean()),
                                          "mode_agreement": float((picks == mode[None, :]).mean()),
                                          "sessions": nses})
                fid_rows.append({"bound": bound, "fidelity": curve_rows["pac_select"][-1]["fidelity"]})
            curves = {m: curve_rows[m] for m in curve_rows}
            curves["pac_select_fidelity"] = fid_rows
            # Round 27 reference MI budgets, mapped back to membership bounds.
            ref_rows = []
            for name, mi in cfg["pac_reference_budgets_nats"].items():
                bound = float(C.invert_mi_to_bound(mi))
                nearest = min(curve_rows["pac_select"], key=lambda r: abs(r["bound"] - bound))
                ref_rows.append({"name": name, "mi": mi, "bound": bound,
                                 "nearest_curve_bound": nearest["bound"],
                                 "pac_select_rougeL": nearest["rougeL"]})
            curves["round27_reference_budgets"] = ref_rows
            C.write_json(out / "privacy_utility_curves.json", C.json_safe(curves))
            C.mark_stage(out, "curves")
        else:
            curves = C.read_json(out / "privacy_utility_curves.json", {})
        completed.append("curves")

        # Rebuild banks from caches
        C.write_status(out, stage="analysis", completed_stages=completed)
        zero_picks = np.load(out / "cache" / "zero_mi_picks.npz")
        support_z = np.load(out / "cache" / "support.npz")
        support = C.support_and_probs(worlds["picks"])
        zero = {"scored": {}, "diagnostics": C.read_json(out / "zero_mi_diagnostics.json"),
                "theorem": C.read_json(out / "zero_mi_theorem.json"), "support": support}
        for name in zero_picks.files:
            picks = zero_picks[name]
            zero["scored"][name] = {
                "picks": picks,
                "plain": C.picks_to_rouge(picks, arrays["cand_rouge_plain"]) if picks.ndim == 1
                else np.stack([C.picks_to_rouge(picks[r], arrays["cand_rouge_plain"]) for r in range(len(picks))]),
                "stem": C.picks_to_rouge(picks, arrays["cand_rouge_stem"]) if picks.ndim == 1
                else np.stack([C.picks_to_rouge(picks[r], arrays["cand_rouge_stem"]) for r in range(len(picks))]),
            }
        dp_picks = np.load(out / "cache" / "dp_picks.npz")
        dp_methods = {}
        for name in dp_picks.files:
            picks = dp_picks[name]
            dp_methods[name] = {
                "picks": picks,
                "plain": C.picks_to_rouge(picks, arrays["cand_rouge_plain"]) if picks.ndim == 1
                else np.stack([C.picks_to_rouge(picks[r], arrays["cand_rouge_plain"]) for r in range(len(picks))]),
                "stem": C.picks_to_rouge(picks, arrays["cand_rouge_stem"]) if picks.ndim == 1
                else np.stack([C.picks_to_rouge(picks[r], arrays["cand_rouge_stem"]) for r in range(len(picks))]),
            }
        bank = A.collect_method_bank(zero, dp_methods, (results, cal), arrays, worlds)
        diagnostics = A.phase6_diagnostics(worlds, arrays, bank, support)
        fidelity = A.phase7_fidelity(worlds, arrays, bank, support)
        if "b8_pac_marginal" in bank and "pac_select_mia060" in bank:
            b8 = A._mean_rougeL(bank["b8_pac_marginal"]["plain"])
            pac = A._mean_rougeL(bank["pac_select_mia060"]["plain"])
            zero["theorem"]["numerical_check"] = {
                "pac_rougeL": pac, "b8_marginal_rougeL": b8, "abs_diff": abs(pac - b8),
                "note": "B8 samples from the empirical PAC output marginal and should match PAC expected ROUGE within Monte Carlo error.",
            }
            C.write_json(out / "zero_mi_theorem.json", C.json_safe(zero["theorem"]))
        comps = A.run_statistics(bank, cfg, fidelity)
        robust = robustness_check(worlds, arrays, cfg, workers, out)
        C.write_json(out / "robustness.json", C.json_safe(robust))
        gates = A.decide_gates(repro, comps, bank, fidelity, diagnostics)
        # G8 from fidelity curve
        fid_curve = curves.get("pac_select_fidelity") or []
        if len(fid_curve) >= 2:
            if fid_curve[-1]["fidelity"] > fid_curve[0]["fidelity"] + 0.01:
                gates["G8"] = "PASS"
            elif fid_curve[-1]["fidelity"] < fid_curve[0]["fidelity"] - 0.01:
                gates["G8"] = "FAIL"
            else:
                gates["G8"] = "INCONCLUSIVE"
        C.write_json(out / "phase6_diagnostics.json", C.json_safe({k: v for k, v in diagnostics.items() if k != "per_query"} | {"n_per_query": len(diagnostics["per_query"])}))
        # keep per-query diagnostics as csv
        with open(out / "phase6_per_query.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(diagnostics["per_query"][0].keys()))
            w.writeheader()
            w.writerows(diagnostics["per_query"])
        C.write_json(out / "phase7_fidelity.json", C.json_safe(fidelity))
        C.write_json(out / "statistical_results.json", C.json_safe(comps))
        C.write_json(out / "gates.json", C.json_safe(gates))
        write_summary(out, bank, cfg)
        A.write_tables(out, bank, comps, diagnostics, fidelity, C.read_json(out / "privacy_accounting.json"), cfg)
        A.write_figures(out, bank, diagnostics, fidelity, curves)
        report_path = (out / "smoke_report.md") if cfg.get("smoke") else (C.REPO / cfg["report"])
        A.write_report(report_path, bank, comps, diagnostics, fidelity, gates,
                       zero["theorem"], repro, cfg)
        readme = C.REPO / "实验总结" / "README.md"
        text = readme.read_text(encoding="utf-8")
        row = "| 28 | Select-first 的效用究竟来自候选选择、支撑集合、协方差校准还是零信息基线 | Round 27 的 100 条 SAMSum Query；机制诊断，不是新的独立确认测试 | [28-Select-first机制贡献与零信息基线验证](28-Select-first机制贡献与零信息基线验证.md) |"
        if (not cfg.get("smoke")) and "| 28 |" not in text:
            # Insert after the Round 27 table row.
            lines = text.splitlines()
            out_lines = []
            inserted = False
            for line in lines:
                out_lines.append(line)
                if (not inserted) and line.startswith("| 27 |"):
                    out_lines.append(row)
                    inserted = True
            if not inserted:
                out_lines.append(row)
            note = ("\n第 28 轮在 Round 27 已经查看过的 100 条 Query 上拆解 Select-first PAC："
                    "零信息基线、正式 DP 对照、有限世界高斯和协方差消融。数字以 `outputs/samsum/round28/` 为准。")
            readme.write_text("\n".join(out_lines) + note + "\n", encoding="utf-8")
        C.mark_stage(out, "analysis")
        completed.append("analysis")

        val = V.validate(out, cfg)
        remaining = [] if val["passed"] else val["failed"]
        C.write_json(out / "remaining_tasks.json", {"remaining": remaining})
        runtime = {"total_seconds": time.time() - t0, "workers": workers, "smoke": bool(cfg.get("smoke")),
                   "llm_generation": False, "end_time": time.strftime("%F %T")}
        C.write_json(out / "runtime_summary.json", runtime)
        status = "SUCCESS" if val["passed"] else "COMPLETE_VALIDATION_WARNING"
        C.write_status(out, experiment_status=status, validation_status="PASSED" if val["passed"] else "FAILED",
                       stage="done", completed_stages=completed, runtime_seconds=runtime["total_seconds"])
        C.log(f"Round 28 finished: {status}")
        return 0 if val["passed"] else 2
    except Exception as e:
        C.write_status(out, experiment_status="FAILED", stage="failed", error=f"{type(e).__name__}: {e}",
                       traceback=traceback.format_exc())
        C.write_json(out / "remaining_tasks.json", {"remaining": ["pipeline_failed"], "error": str(e)})
        C.log(traceback.format_exc())
        raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(C.CONFIG_PATH))
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
