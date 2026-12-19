"""Round 26 analysis: statistics, figures, Chinese report and integrity checks.

    python samsum/analyze_round26.py stats
    python samsum/analyze_round26.py figures
    python samsum/analyze_round26.py report
    python samsum/analyze_round26.py validate

All numbers in tables and in the report are read from the simulation cells.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import round26_core as core  # noqa: E402
from run_round26 import (  # noqa: E402
    cell_done, cell_specs, load_config, now_iso, out_dir, read_json, spec_digest, write_json,
)

M = {name: i for i, name in enumerate(core.METHODS)}
P = {name: i for i, name in enumerate(core.PRIVATE_METHODS)}
RL = 2  # ROUGE-L index
R17_MAP = {
    "public_centroid": "public_centroid",
    "nonprivate_world_esa": "nonprivate_world_esa",
    "consensus_then_public": "consensus_then_public",
    "dp_mean_r17": "gaussian_dp_esa",
    "pac_mean": "pac_mean_embedding",
    "pac_select": "pac_select_first",
}
REPORT_NAME = "26-PAC与DP直接效用对比.md"
REPORT_DIR = Path(os.environ.get("ROUND26_REPORT_DIR", ROOT / "实验总结"))


# --------------------------------------------------------------------------
# Bootstrap helpers
# --------------------------------------------------------------------------

def ci(samples) -> list[float]:
    return [float(x) for x in np.quantile(samples, [0.025, 0.975])]


def boot_mean(values: np.ndarray, B: int, rng) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n < 2:
        return [float("nan"), float("nan")]
    out = np.empty(B)
    for start in range(0, B, 2000):
        b = min(2000, B - start)
        idx = rng.integers(0, n, size=(b, n))
        out[start:start + b] = values[idx].mean(axis=1)
    return ci(out)


def boot_twoway(D: np.ndarray, B: int, rng) -> list[float]:
    """Crossed bootstrap over sessions (rows) and queries (columns)."""
    S, L = D.shape
    if S < 2 or L < 2:
        return [float("nan"), float("nan")]
    out = np.empty(B)
    for start in range(0, B, 500):
        b = min(500, B - start)
        ws = np.stack([np.bincount(rng.integers(0, S, S), minlength=S) for _ in range(b)]).astype(np.float64)
        wq = np.stack([np.bincount(rng.integers(0, L, L), minlength=L) for _ in range(b)]).astype(np.float64)
        out[start:start + b] = np.einsum("bl,bl->b", ws @ D, wq) / (S * L)
    return ci(out)


def boot_hier(groups: list[np.ndarray], B: int, rng) -> list[float]:
    """Resample groups (session orders), then sessions within each group."""
    G = len(groups)
    if G < 2:
        return boot_mean(groups[0], B, rng) if groups else [float("nan")] * 2
    out = np.zeros(B)
    picks = rng.integers(0, G, size=(B, G))
    means = np.zeros((B, G))
    for g, values in enumerate(groups):
        n = len(values)
        bm = np.empty(B)
        for start in range(0, B, 2000):
            b = min(2000, B - start)
            bm[start:start + b] = values[rng.integers(0, n, size=(b, n))].mean(axis=1)
        means[:, g] = bm
    out = np.take_along_axis(means, picks, axis=1).mean(axis=1)
    return ci(out)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_stage(cfg, stage: str):
    out = out_dir(cfg)
    choice = read_json(out / "cache_choice.json") or {}
    sha = choice.get("sha256", "")
    cells, missing = [], []
    for spec in cell_specs(cfg, stage):
        path = out / "cells" / f"{spec['name']}.npz"
        if cell_done(path, spec_digest(spec, sha)):
            arrays, meta = core.load_cell(path)
            cells.append((spec, arrays, meta))
        else:
            missing.append(spec["name"])
    return cells, missing


def diff_sessions(arrays, left, right, subset=0, metric=RL):
    s = arrays["session_scores"]
    return s[:, M[left], subset, metric] - s[:, M[right], subset, metric]


def diff_queries(arrays, left, right, metric=RL, disputed_only=False):
    q = arrays["query_means"][:, M[left], metric] - arrays["query_means"][:, M[right], metric]
    return q[arrays["disputed"].astype(bool)] if disputed_only else q


def attack_summary(arrays) -> dict:
    conf = arrays["attack_conf"].astype(np.float64)  # [S, P, T]
    S = conf.shape[0]
    per_teacher = conf.mean(axis=0)
    se = conf.std(axis=0, ddof=1) / math.sqrt(S) if S > 1 else np.zeros_like(per_teacher)
    out = {}
    for name, i in P.items():
        worst = int(per_teacher[i].argmax())
        out[name] = {
            "mean": float(per_teacher[i].mean()),
            "worst_teacher": float(per_teacher[i, worst]),
            "worst_teacher_se": float(se[i, worst]),
            "per_teacher": per_teacher[i].tolist(),
            "per_teacher_se": se[i].tolist(),
        }
    return out


# --------------------------------------------------------------------------
# Stats
# --------------------------------------------------------------------------

def comparisons(cfg):
    prim = [(a, b, d) for a, b, d in cfg["primary_comparisons"]]
    sec = [(a, b, "secondary") for a, b in cfg["secondary_comparisons"]]
    return prim, sec


def stats(cfg) -> int:
    out = out_dir(cfg)
    B = int(cfg["bootstrap"])
    rng = np.random.default_rng(26)
    summary = {"generated": now_iso(), "design_source": cfg["design_source"], "methods": list(core.METHODS)}
    prim, sec = comparisons(cfg)
    rows_methods, rows_cmp, rows_curve, rows_scaling, rows_session = [], [], [], [], []

    # ---------------- main ----------------
    main_cells, main_missing = load_stage(cfg, "main")
    summary["missing"] = {"main": main_missing}
    main = next((c for c in main_cells if not c[0]["name"].split("/")[-1].startswith("consistency")), None)
    cons = next((c for c in main_cells if c[0]["name"].split("/")[-1].startswith("consistency")), None)
    if main is not None:
        spec, A, meta = main
        S = A["session_scores"].shape[0]
        dis = A["disputed"].astype(bool)
        att = attack_summary(A)
        msum = {"spec": {k: spec[k] for k in ("length", "target", "seed", "sessions")},
                "calibration": meta["calibration"], "disputed_queries": int(dis.sum()),
                "runtime_seconds": meta.get("runtime_seconds"), "methods": {}, "comparisons": {}}
        for name in core.METHODS:
            ss = A["session_scores"][:, M[name]]
            e = {
                "all": dict(zip(core.METRICS, ss[:, 0].mean(axis=0).tolist())),
                "disputed": dict(zip(core.METRICS, ss[:, 1].mean(axis=0).tolist())),
                "rougeL_all_session_ci": boot_mean(ss[:, 0, RL], B, rng),
                "rougeL_all_query_ci": boot_mean(A["query_means"][:, M[name], RL], B, rng),
            }
            if name in P:
                e["attack"] = {k: v for k, v in att[name].items() if not k.startswith("per_teacher")}
            if name == "pac_mean":
                e["charged_queries_mean"] = float(A["charged"][:, 0].mean())
            if name == "pac_select":
                e["charged_queries_mean"] = float(A["charged"][:, 1].mean())
            msum["methods"][name] = e
            rows_methods.append({
                "method": name, "label": core.LABELS[name],
                **{f"{k}_all": round(v, 4) for k, v in e["all"].items()},
                **{f"{k}_disputed": round(v, 4) for k, v in e["disputed"].items()},
                "rougeL_session_ci_low": round(e["rougeL_all_session_ci"][0], 4),
                "rougeL_session_ci_high": round(e["rougeL_all_session_ci"][1], 4),
                "attack_mean": round(e.get("attack", {}).get("mean", float("nan")), 5),
                "attack_worst_teacher": round(e.get("attack", {}).get("worst_teacher", float("nan")), 5),
                "charged_queries": e.get("charged_queries_mean", ""),
            })
        full = A["full_scores"].astype(np.float64)
        for left, right, desc in prim + sec:
            entry = {"description": desc, "primary": desc != "secondary"}
            for subset, cols in (("all", np.ones(len(dis), bool)), ("disputed", dis)):
                per_metric = {}
                for mi, metric in enumerate(core.METRICS):
                    Dm = full[:, cols, M[left], mi] - full[:, cols, M[right], mi]
                    by_s = Dm.mean(axis=1)
                    by_q = Dm.mean(axis=0)
                    do_boot = metric == "rougeL" or desc != "secondary"
                    per_metric[metric] = {
                        "difference_pp": float(Dm.mean()),
                        "session_ci": boot_mean(by_s, B, rng) if do_boot else None,
                        "query_ci": boot_mean(by_q, B, rng) if do_boot else None,
                        "twoway_ci": boot_twoway(Dm, B, rng) if do_boot else None,
                        "session_win_rate": float(np.mean(by_s > 0)),
                    }
                entry[subset] = per_metric
                r = per_metric["rougeL"]
                rows_cmp.append({
                    "comparison": f"{left} - {right}", "role": desc if desc != "secondary" else "secondary",
                    "subset": subset, "metric": "rougeL", "difference_pp": round(r["difference_pp"], 4),
                    "session_ci_low": round(r["session_ci"][0], 4), "session_ci_high": round(r["session_ci"][1], 4),
                    "query_ci_low": round(r["query_ci"][0], 4), "query_ci_high": round(r["query_ci"][1], 4),
                    "twoway_ci_low": round(r["twoway_ci"][0], 4), "twoway_ci_high": round(r["twoway_ci"][1], 4),
                    "session_win_rate": round(r["session_win_rate"], 4),
                })
            msum["comparisons"][f"{left}_minus_{right}"] = entry

        # session-level analysis
        sess = {}
        L = full.shape[1]
        quart = np.array_split(np.arange(L), 4)
        for name in core.METHODS:
            v = A["session_scores"][:, M[name], 0, RL]
            sess[name] = {
                "quantiles": dict(zip(["p05", "p25", "p50", "p75", "p95"],
                                      np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist())),
                "session_sd": float(v.std(ddof=1)),
                "position_quartiles": [float(full[:, qi, M[name], RL].mean()) for qi in quart],
            }
            rows_session.append({"method": name, **{k: round(x, 4) for k, x in sess[name]["quantiles"].items()},
                                 "session_sd": round(sess[name]["session_sd"], 4),
                                 **{f"positions_{qi[0]+1}_{qi[-1]+1}": round(x, 4)
                                    for qi, x in zip(quart, sess[name]["position_quartiles"])}})
        position = {}
        for left, right in (("pac_select", "dp_select_fw_support"), ("pac_select", "dp_mean_r17"),
                            ("pac_mean", "dp_mean_fw_span")):
            Dm = full[:, :, M[left], RL] - full[:, :, M[right], RL]
            first, last = Dm[:, quart[0]].mean(axis=1), Dm[:, quart[-1]].mean(axis=1)
            position[f"{left}_minus_{right}"] = {
                "first_quarter": float(first.mean()), "first_quarter_ci": boot_mean(first, B, rng),
                "last_quarter": float(last.mean()), "last_quarter_ci": boot_mean(last, B, rng),
                "last_minus_first": float((last - first).mean()),
                "last_minus_first_ci": boot_mean(last - first, B, rng),
            }
        traj_pos = [p for p in (1, 2, 4, 8, 16, 32, 64) if p <= L]
        sess_summary = {
            "methods": sess,
            "position_effects": position,
            "attack_trajectory": {name: {str(p): float(A["attack_traj"][p - 1, P[name]]) for p in traj_pos}
                                  for name in core.PRIVATE_METHODS},
            "posterior_entropy_trajectory_nats": {
                name: {str(p): float(A["entropy_traj"][p - 1, P[name]]) for p in traj_pos}
                for name in core.PRIVATE_METHODS},
            "prior_entropy_nats": math.log(128),
        }
        msum["session_level"] = sess_summary
        summary["main"] = msum
    summary["main_present"] = main is not None

    # ---------------- reproduction / consistency ----------------
    rep = read_json(out / "reproduction" / "reproduction.json", {}) or {}
    recorded = read_json(ROOT / cfg["round17_recorded"], {}) or {}
    consistency = {}
    if cons is not None:
        _, C, _ = cons
        S = C["session_scores"].shape[0]
        for new, old in R17_MAP.items():
            v = C["session_scores"][:, M[new], 0, :]
            mean = v.mean(axis=0)
            se = v.std(axis=0, ddof=1) / math.sqrt(S)
            rec = np.array([recorded["results"][old]["all"][m] for m in core.METRICS])
            deterministic = new in ("public_centroid", "consensus_then_public")
            z = np.where(se > 0, (mean - rec) / (np.sqrt(2) * np.maximum(se, 1e-12)), 0.0)
            consistency[new] = {
                "round17_name": old, "new": mean.tolist(), "recorded": rec.tolist(), "se": se.tolist(),
                "z": z.tolist(), "deterministic": deterministic,
                "ok": bool(np.all(np.abs(mean - rec) <= 1e-9)) if deterministic else bool(np.all(np.abs(z) <= 3)),
            }
    summary["reproduction"] = {
        "legacy_rerun": rep.get("legacy_rerun"),
        "rebuild": {k: v for k, v in (rep.get("rebuild") or {}).items() if k != "comparison"},
        "rebuild_arrays": (rep.get("rebuild") or {}).get("comparison"),
        "rebuilt_rerun": rep.get("rebuilt_rerun"),
        "cache_choice": rep.get("cache_choice"),
        "simulator_consistency": consistency,
        "round17_recorded_C3": recorded.get("comparisons", {}).get("pac_select_first_minus_gaussian_dp_esa", {}),
    }

    # ---------------- curve ----------------
    curve_cells, curve_missing = load_stage(cfg, "curve")
    summary["missing"]["curve"] = curve_missing
    by_t = defaultdict(list)
    for spec, A, meta in curve_cells:
        by_t[spec["target"]].append((spec, A, meta))
    curve = {}
    for t in sorted(by_t):
        group = by_t[t]
        ss = np.concatenate([A["session_scores"] for _, A, _ in group])
        qm = np.mean([A["query_means"] for _, A, _ in group], axis=0)
        conf = np.concatenate([A["attack_conf"] for _, A, _ in group]).astype(np.float64)
        pt = conf.mean(axis=0)
        entry = {"seeds": [s["seed"] for s, _, _ in group], "sessions": int(ss.shape[0]),
                 "calibration": group[0][2]["calibration"], "methods": {}, "comparisons": {}}
        for name in core.METHODS:
            e = {"rougeL_all": float(ss[:, M[name], 0, RL].mean()),
                 "rougeL_disputed": float(ss[:, M[name], 1, RL].mean()),
                 "rougeL_session_ci": boot_mean(ss[:, M[name], 0, RL], min(B, 4000), rng)}
            if name in P:
                e["attack_mean"] = float(pt[P[name]].mean())
                e["attack_worst_teacher"] = float(pt[P[name]].max())
            entry["methods"][name] = e
        for left, right, desc in prim + [(a, b, "secondary") for a, b in
                                         (("pac_select", "dp_select_fw_all"), ("pac_mean", "dp_mean_fw"),
                                          ("pac_select", "world_majority_select"),
                                          ("dp_select_fw_support", "world_majority_select"))]:
            d = ss[:, M[left], 0, RL] - ss[:, M[right], 0, RL]
            dq = qm[:, M[left], RL] - qm[:, M[right], RL]
            per_seed = [float((A["session_scores"][:, M[left], 0, RL] - A["session_scores"][:, M[right], 0, RL]).mean())
                        for _, A, _ in group]
            entry["comparisons"][f"{left}_minus_{right}"] = {
                "difference_pp": float(d.mean()), "session_ci": boot_mean(d, B, rng),
                "query_ci": boot_mean(dq, B, rng), "per_seed": per_seed,
            }
            rows_curve.append({"target": t, "comparison": f"{left} - {right}",
                               "difference_pp": round(float(d.mean()), 4),
                               "session_ci_low": round(entry["comparisons"][f"{left}_minus_{right}"]["session_ci"][0], 4),
                               "session_ci_high": round(entry["comparisons"][f"{left}_minus_{right}"]["session_ci"][1], 4),
                               "query_ci_low": round(entry["comparisons"][f"{left}_minus_{right}"]["query_ci"][0], 4),
                               "query_ci_high": round(entry["comparisons"][f"{left}_minus_{right}"]["query_ci"][1], 4),
                               "per_seed": " ".join(f"{x:.3f}" for x in per_seed)})
        curve[f"{t:.3f}"] = entry
    summary["curve"] = curve

    # ---------------- scaling ----------------
    sc_cells, sc_missing = load_stage(cfg, "scaling")
    summary["missing"]["scaling"] = sc_missing
    grid = defaultdict(lambda: defaultdict(list))
    for spec, A, meta in sc_cells:
        grid[(spec["length"], spec["target"])][spec["order"]].append((spec, A, meta))
    scaling = {}
    for (L, t) in sorted(grid):
        orders = grid[(L, t)]
        entry = {"length": L, "target": t, "orders": sorted(orders), "comparisons": {}, "methods": {},
                 "sigma": {}, "disputed_fraction": float(np.mean([
                     A["disputed"].mean() for o in orders for _, A, _ in orders[o]]))}
        cal = [m["calibration"] for o in orders for _, _, m in orders[o]]
        for key in ("dp_mean_r17_sigma", "dp_mean_fw_sigma", "dp_select_fw_sigma", "pac_step_nats"):
            entry["sigma"][key] = float(np.mean([c[key] for c in cal]))
        for name in core.METHODS:
            vals = np.concatenate([A["session_scores"][:, M[name], 0, RL] for o in orders for _, A, _ in orders[o]])
            entry["methods"][name] = {"rougeL_all": float(vals.mean())}
            if name in P:
                conf = np.concatenate([A["attack_conf"][:, P[name]] for o in orders for _, A, _ in orders[o]])
                entry["methods"][name]["attack_mean"] = float(conf.mean())
        for left, right, desc in prim:
            groups = [np.concatenate([A["session_scores"][:, M[left], 0, RL] - A["session_scores"][:, M[right], 0, RL]
                                      for _, A, _ in orders[o]]) for o in sorted(orders)]
            est = float(np.mean([g.mean() for g in groups]))
            c = boot_hier(groups, B, rng)
            entry["comparisons"][f"{left}_minus_{right}"] = {
                "difference_pp": est, "hier_ci": c, "per_order": [float(g.mean()) for g in groups]}
            rows_scaling.append({"length": L, "target": t, "comparison": f"{left} - {right}",
                                 "difference_pp": round(est, 4), "hier_ci_low": round(c[0], 4),
                                 "hier_ci_high": round(c[1], 4),
                                 "per_order": " ".join(f"{x:.3f}" for x in entry["comparisons"][f"{left}_minus_{right}"]["per_order"])})
        scaling[f"L{L}_t{t:.3f}"] = entry
    # trend of C1 with session length at 60%
    trend = {}
    for left, right, _ in prim:
        key = f"{left}_minus_{right}"
        pts = [(e["length"], e["comparisons"][key]["difference_pp"]) for e in scaling.values()
               if abs(e["target"] - 0.6) < 1e-9 and key in e["comparisons"]]
        if len(pts) >= 3:
            rho = spearmanr([p[0] for p in pts], [p[1] for p in pts])
            trend[key] = {"spearman_rho": float(rho.statistic), "points": pts}
    summary["scaling"] = scaling
    summary["scaling_trend_60"] = trend

    # ---------------- integrity and gates ----------------
    summary["integrity"] = integrity_checks(cfg, main_cells, curve_cells, sc_cells, summary)
    summary["gates"] = gates(cfg, summary)
    summary["status"] = overall_status(summary)

    write_json(out / "summary.json", summary)
    _write_csv(out / "method_results.csv", rows_methods)
    _write_csv(out / "comparisons.csv", rows_cmp)
    _write_csv(out / "privacy_utility_curve.csv", rows_curve)
    _write_csv(out / "session_scaling.csv", rows_scaling)
    _write_csv(out / "session_level.csv", rows_session)
    _write_csv(out / "gates.csv", [{"gate": g, **v} for g, v in summary["gates"].items()])
    _write_curve_methods(out / "curve_methods.csv", curve)
    write_table_md(out / "table.md", summary)
    write_json(out / "statistical_results.json", {
        "main_comparisons": summary.get("main", {}).get("comparisons", {}),
        "curve": {t: e["comparisons"] for t, e in curve.items()},
        "scaling": {k: e["comparisons"] for k, e in scaling.items()},
        "scaling_trend_60": trend,
        "bootstrap": B,
        "interval_types": {
            "session_ci": "resample simulated sessions; Monte Carlo uncertainty on the 64 fixed queries",
            "query_ci": "resample queries using session-averaged per-query scores; generalization over queries",
            "twoway_ci": "crossed bootstrap over sessions and queries (primary for gates)",
            "hier_ci": "resample session orders, then sessions within order",
        },
    })
    print(json.dumps({"status": summary["status"], "gates": {g: v["result"] for g, v in summary["gates"].items()}},
                     indent=2))
    return 0


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _write_curve_methods(path, curve):
    rows = []
    for t, e in curve.items():
        for name, v in e["methods"].items():
            rows.append({"target": t, "method": name, "rougeL_all": round(v["rougeL_all"], 4),
                         "rougeL_disputed": round(v["rougeL_disputed"], 4),
                         "attack_mean": round(v.get("attack_mean", float("nan")), 5),
                         "attack_worst_teacher": round(v.get("attack_worst_teacher", float("nan")), 5),
                         "sigma_mean_r17": round(e["calibration"]["dp_mean_r17_sigma"], 5),
                         "sigma_mean_fw": round(e["calibration"]["dp_mean_fw_sigma"], 5),
                         "sigma_select_fw": round(e["calibration"]["dp_select_fw_sigma"], 5),
                         "pac_session_mi_nats": round(e["calibration"]["pac_session_mi_nats"], 6)})
    _write_csv(path, rows)


def integrity_checks(cfg, main_cells, curve_cells, sc_cells, summary) -> dict:
    problems, warnings = [], []
    all_cells = main_cells + curve_cells + sc_cells
    for spec, A, meta in all_cells:
        for key in ("session_scores", "query_means", "attack_conf"):
            arr = A[key]
            if key == "session_scores":
                arr = arr[:, :, 0]
            if not np.isfinite(arr).all():
                problems.append(f"{spec['name']}: non-finite {key}")
        if np.any(A["query_means"] < 0) or np.any(A["query_means"] > 100):
            problems.append(f"{spec['name']}: ROUGE outside [0, 100]")
        cal = meta["calibration"]
        for key in ("dp_mean_r17_bound", "dp_mean_fw_bound", "dp_select_fw_bound"):
            if cal[key] > spec["target"] + 1e-9:
                problems.append(f"{spec['name']}: {key}={cal[key]:.6f} exceeds target")
            elif cal[key] < spec["target"] - 1e-6:
                warnings.append(f"{spec['name']}: {key}={cal[key]:.6f} below target (sigma at search floor)")
    # attack bound: each teacher's empirical Bayes success <= target + z * SE (Bonferroni)
    tests = sum(len(core.PRIVATE_METHODS) * A["attack_conf"].shape[2] for _, A, _ in all_cells)
    zcrit = float(norm.isf(0.01 / max(tests, 1)))
    worst_excess = -np.inf
    violations = []
    for spec, A, meta in all_cells:
        conf = A["attack_conf"].astype(np.float64)
        S = conf.shape[0]
        mean = conf.mean(axis=0)
        se = conf.std(axis=0, ddof=1) / math.sqrt(S) if S > 1 else np.zeros_like(mean)
        zs = (mean - spec["target"]) / np.maximum(se, 1e-12)
        worst_excess = max(worst_excess, float(zs.max()))
        bad = np.argwhere(zs > zcrit)
        for pi, ti in bad:
            violations.append(f"{spec['name']}: {core.PRIVATE_METHODS[pi]} teacher {ti} "
                              f"success {mean[pi, ti]:.4f} > target {spec['target']} (z={zs[pi, ti]:.1f})")
    problems.extend(violations[:20])
    # deterministic methods identical across cells with the natural order
    ref = None
    for spec, A, meta in main_cells + curve_cells:
        vals = A["query_means"][:, [M["public_centroid"], M["consensus_then_public"], M["world_majority_select"]], :]
        if ref is None:
            ref = vals
        elif not np.allclose(vals, ref, atol=1e-9):
            problems.append(f"{spec['name']}: deterministic methods differ from main cell")
    missing = {k: len(v) for k, v in summary["missing"].items()}
    rep = summary.get("reproduction", {})
    return {
        "problems": problems,
        "warnings": warnings[:50],
        "warning_count": len(warnings),
        "attack_bound_tests": tests,
        "attack_bound_z_critical": zcrit,
        "attack_bound_max_z": worst_excess,
        "missing_cells": missing,
        "cells_loaded": len(all_cells),
        "reproduction_available": bool(rep.get("legacy_rerun")),
    }


def _res(passed, inconclusive=False):
    return "INCONCLUSIVE" if inconclusive else ("PASS" if passed else "FAIL")


def gates(cfg, s) -> dict:
    g = {}
    rep = s.get("reproduction", {})
    lr = (rep.get("legacy_rerun") or {}).get("comparison", {})
    rb = rep.get("rebuild") or {}
    cons = rep.get("simulator_consistency") or {}
    have = bool(lr) and bool(rb) and bool(cons)
    g1 = have and lr.get("exact") and rb.get("all_shapes_equal") and rb.get("max_abs_diff", 1) <= 1e-6 \
        and all(v["ok"] for v in cons.values())
    g["G1"] = {"result": _res(bool(g1), not have),
               "evidence": (f"legacy rerun max|diff|={lr.get('max_abs_diff')}, rebuilt max|diff|={rb.get('max_abs_diff')}, "
                            f"simulator consistency ok={sum(v['ok'] for v in cons.values())}/{len(cons)}") if have else "missing"}
    main = s.get("main")
    if main:
        def cmp(key, subset="all"):
            return main["comparisons"][key][subset]["rougeL"]
        c1 = cmp("pac_select_minus_dp_select_fw_support")
        c2 = cmp("pac_mean_minus_dp_mean_fw_span")
        c5 = cmp("pac_select_minus_public_centroid")
        g["G2"] = {"result": _res(c1["twoway_ci"][0] > 0),
                   "evidence": f"C1 {c1['difference_pp']:+.2f} pp, two-way CI [{c1['twoway_ci'][0]:+.2f}, {c1['twoway_ci'][1]:+.2f}]"}
        g["G3"] = {"result": _res(c2["twoway_ci"][0] > 0),
                   "evidence": f"C2 {c2['difference_pp']:+.2f} pp, two-way CI [{c2['twoway_ci'][0]:+.2f}, {c2['twoway_ci'][1]:+.2f}]"}
        g["G5"] = {"result": _res(c5["twoway_ci"][0] > 0),
                   "evidence": f"C5 {c5['difference_pp']:+.2f} pp, two-way CI [{c5['twoway_ci'][0]:+.2f}, {c5['twoway_ci'][1]:+.2f}]"}
    else:
        for k in ("G2", "G3", "G5"):
            g[k] = {"result": "INCONCLUSIVE", "evidence": "main cell missing"}
    curve = s.get("curve", {})
    key = "pac_select_minus_dp_select_fw_support"
    need = [f"{t:.3f}" for t in cfg["curve"]["targets"] if 0.55 - 1e-9 <= t <= 0.80 + 1e-9]
    if all(k in curve for k in need):
        pos = all(curve[k]["comparisons"][key]["difference_pp"] > 0 for k in need)
        lows = all(curve[f"{t:.3f}"]["comparisons"][key]["session_ci"][0] > 0 for t in (0.55, 0.6, 0.65))
        g["G4"] = {"result": _res(pos and lows),
                   "evidence": "; ".join(f"{k}: {curve[k]['comparisons'][key]['difference_pp']:+.2f}" for k in need)}
    else:
        g["G4"] = {"result": "INCONCLUSIVE", "evidence": "curve incomplete"}
    sc = s.get("scaling", {})
    pts = {e["length"]: e["comparisons"].get(key) for e in sc.values() if abs(e["target"] - 0.6) < 1e-9}
    needL = [L for L in cfg["scaling"]["lengths"] if L >= 8]
    if all(L in pts and pts[L] for L in needL):
        ok = all(pts[L]["difference_pp"] > 0 for L in needL) and all(
            pts[L]["hier_ci"][0] > 0 for L in needL if L >= 16)
        g["G6"] = {"result": _res(ok), "evidence": "; ".join(
            f"L={L}: {pts[L]['difference_pp']:+.2f} [{pts[L]['hier_ci'][0]:+.2f}, {pts[L]['hier_ci'][1]:+.2f}]" for L in needL)}
    else:
        g["G6"] = {"result": "INCONCLUSIVE", "evidence": "scaling incomplete"}
    integ = s["integrity"]
    complete = all(v == 0 for v in integ["missing_cells"].values())
    g["G7"] = {"result": _res(not integ["problems"] and complete, inconclusive=not complete and not integ["problems"]),
               "evidence": f"{len(integ['problems'])} problems, missing={integ['missing_cells']}, "
                           f"max attack z={integ['attack_bound_max_z']:.2f} (critical {integ['attack_bound_z_critical']:.2f})"}
    order = ["G1", "G2", "G3", "G4", "G5", "G6", "G7"]
    for k in order:
        g[k]["definition"] = cfg["gates"][k]
    return {k: g[k] for k in order}


def overall_status(s) -> str:
    integ = s["integrity"]
    if integ["problems"] or not s.get("main_present"):
        return "FAILED"
    if any(v > 0 for v in integ["missing_cells"].values()) or not integ["reproduction_available"]:
        return "PARTIAL"
    return "SUCCESS"


# --------------------------------------------------------------------------
# Markdown table
# --------------------------------------------------------------------------

def fmt_ci(c, digits=2):
    if not c or c[0] is None or (isinstance(c[0], float) and math.isnan(c[0])):
        return "NA"
    return f"[{c[0]:+.{digits}f}, {c[1]:+.{digits}f}]"


def write_table_md(path: Path, s: dict) -> None:
    lines = [f"# Round 26 tables (status: {s['status']})", ""]
    main = s.get("main")
    if main:
        cal = main["calibration"]
        lines += [f"Main cell: L={main['spec']['length']}, target={main['spec']['target']}, "
                  f"sessions={main['spec']['sessions']}, disputed={main['disputed_queries']}.", "",
                  f"sigma: r17 {cal['dp_mean_r17_sigma']:.4f}, mean-fw {cal['dp_mean_fw_sigma']:.4f}, "
                  f"select-fw {cal['dp_select_fw_sigma']:.4f}; PAC session MI {cal['pac_session_mi_nats']:.5f} nat.", "",
                  "| Method | ROUGE-L all | ROUGE-L disputed | Attack mean | Attack worst teacher |",
                  "|---|---:|---:|---:|---:|"]
        for name, e in main["methods"].items():
            a = e.get("attack")
            lines.append(f"| {name} | {e['all']['rougeL']:.2f} | {e['disputed']['rougeL']:.2f} | "
                         f"{(a['mean']*100 if a else float('nan')):.1f}% | {(a['worst_teacher']*100 if a else float('nan')):.1f}% |")
        lines += ["", "| Comparison | Subset | Diff (pp) | Session CI | Query CI | Two-way CI |", "|---|---|---:|---|---|---|"]
        for key, e in main["comparisons"].items():
            for subset in ("all", "disputed"):
                r = e[subset]["rougeL"]
                lines.append(f"| {key} | {subset} | {r['difference_pp']:+.2f} | {fmt_ci(r['session_ci'])} | "
                             f"{fmt_ci(r['query_ci'])} | {fmt_ci(r['twoway_ci'])} |")
    lines += ["", "| Gate | Result | Evidence |", "|---|---|---|"]
    for k, v in s["gates"].items():
        lines.append(f"| {k} | {v['result']} | {v['evidence']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

COLORS = {
    "public_centroid": "#7f7f7f", "nonprivate_world_esa": "#000000", "consensus_then_public": "#bcbd22",
    "world_majority_select": "#8c564b", "support_random_select": "#c49c94",
    "dp_mean_r17": "#d62728", "dp_mean_fw": "#ff9896", "dp_mean_fw_span": "#e377c2",
    "dp_select_fw_all": "#9edae5", "dp_select_fw_support": "#17becf",
    "pac_mean": "#ff7f0e", "pac_select": "#1f77b4",
}
EN = {
    "public_centroid": "Public centroid", "nonprivate_world_esa": "Non-private ESA",
    "consensus_then_public": "Consensus, public fallback", "world_majority_select": "World-majority select (world-independent)",
    "support_random_select": "Random support select (world-independent)", "dp_mean_r17": "Gaussian mean (R17 calibration)",
    "dp_mean_fw": "Gaussian mean (finite-world)", "dp_mean_fw_span": "Gaussian mean (finite-world, span)",
    "dp_select_fw_all": "Gaussian select (finite-world, all coords)",
    "dp_select_fw_support": "Gaussian select (finite-world, support)",
    "pac_mean": "PAC mean embedding", "pac_select": "PAC select-first",
}


def figures(cfg) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    out = out_dir(cfg)
    s = read_json(out / "summary.json")
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / f"{name}.png", dpi=200)
        fig.savefig(fig_dir / f"{name}.pdf")
        plt.close(fig)

    main = s.get("main")
    if main:
        names = list(core.METHODS)
        vals = [main["methods"][n]["all"]["rougeL"] for n in names]
        cis = [main["methods"][n]["rougeL_all_query_ci"] for n in names]
        fig, ax = plt.subplots(figsize=(8.5, 5))
        y = np.arange(len(names))
        ax.barh(y, vals, color=[COLORS[n] for n in names])
        ax.errorbar(vals, y, xerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
                    fmt="none", ecolor="black", capsize=3, lw=1)
        ax.set_yticks(y, [EN[n] for n in names])
        ax.invert_yaxis()
        ax.set_xlabel("ROUGE-L (x100), 64 development queries")
        ax.set_xlim(min(c[0] for c in cis) - 1, max(c[1] for c in cis) + 1)
        ax.set_title(f"Session-level membership bound {main['spec']['target']:.0%}, L=64\n(error bars: 95% query bootstrap)")
        save(fig, "main_methods")

        fig, ax = plt.subplots(figsize=(6.5, 4))
        traj = main["session_level"]["attack_trajectory"]
        for n in core.PRIVATE_METHODS:
            xs = [int(k) for k in traj[n]]
            ax.plot(xs, [traj[n][str(x)] * 100 for x in xs], marker="o", color=COLORS[n], label=EN[n])
        ax.axhline(main["spec"]["target"] * 100, color="black", ls="--", lw=1, label="Theoretical bound")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Queries answered in the session")
        ax.set_ylabel("Mean Bayes membership success (%)")
        ax.set_title("Membership inference accumulates over the session")
        ax.legend(fontsize=7)
        save(fig, "attack_trajectory")

        fig, ax = plt.subplots(figsize=(7, 4))
        sl = main["session_level"]["methods"]
        sel = ["public_centroid", "world_majority_select", "dp_mean_r17", "dp_mean_fw_span", "dp_select_fw_support",
               "pac_mean", "pac_select"]
        for i, n in enumerate(sel):
            q = sl[n]["quantiles"]
            ax.plot([q["p05"], q["p95"]], [i, i], color=COLORS[n], lw=1)
            ax.plot([q["p25"], q["p75"]], [i, i], color=COLORS[n], lw=6)
            ax.plot(q["p50"], i, "o", color="white", mec=COLORS[n])
        ax.set_yticks(range(len(sel)), [EN[n] for n in sel])
        ax.set_xlabel("Per-session mean ROUGE-L (x100)")
        ax.set_title("Session-level utility distribution (5/25/50/75/95%)")
        save(fig, "session_distribution")

        fig, ax = plt.subplots(figsize=(6.5, 4))
        for n in sel + ["nonprivate_world_esa"]:
            ax.plot(range(1, 5), sl[n]["position_quartiles"], marker="o", color=COLORS[n], label=EN[n])
        ax.set_xticks(range(1, 5), ["Q1-16", "Q17-32", "Q33-48", "Q49-64"])
        ax.set_xlabel("Query position in session")
        ax.set_ylabel("ROUGE-L (x100)")
        ax.set_title("Utility by position (fixed query order)")
        ax.legend(fontsize=7)
        save(fig, "position_quartiles")

    curve = s.get("curve", {})
    if curve:
        ts = sorted(float(t) for t in curve)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        for n in core.METHODS:
            v = [curve[f"{t:.3f}"]["methods"][n]["rougeL_all"] for t in ts]
            lo = [curve[f"{t:.3f}"]["methods"][n]["rougeL_session_ci"][0] for t in ts]
            hi = [curve[f"{t:.3f}"]["methods"][n]["rougeL_session_ci"][1] for t in ts]
            ls = "--" if n in core.WORLD_INDEPENDENT or n == "nonprivate_world_esa" else "-"
            ax.plot(ts, v, ls, marker="o" if ls == "-" else None, ms=3, color=COLORS[n], label=EN[n])
            ax.fill_between(ts, lo, hi, color=COLORS[n], alpha=0.15)
        ax.set_xlabel("Session-level membership-success upper bound")
        ax.set_ylabel("ROUGE-L (x100)")
        ax.set_title("Privacy-utility curve (L=64, matched bounds)")
        ax.legend(fontsize=7, ncol=2)
        save(fig, "privacy_utility_curve")

        fig, ax = plt.subplots(figsize=(7, 4))
        for key, color, label in (("pac_select_minus_dp_select_fw_support", "#1f77b4", "C1 PAC select - Gaussian select (support)"),
                                  ("pac_mean_minus_dp_mean_fw_span", "#ff7f0e", "C2 PAC mean - Gaussian mean (span)"),
                                  ("pac_select_minus_dp_mean_r17", "#d62728", "C3 PAC select - Gaussian mean (R17)")):
            v = [curve[f"{t:.3f}"]["comparisons"][key]["difference_pp"] for t in ts]
            lo = [curve[f"{t:.3f}"]["comparisons"][key]["query_ci"][0] for t in ts]
            hi = [curve[f"{t:.3f}"]["comparisons"][key]["query_ci"][1] for t in ts]
            ax.plot(ts, v, marker="o", ms=3, color=color, label=label)
            ax.fill_between(ts, lo, hi, color=color, alpha=0.15)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Session-level membership-success upper bound")
        ax.set_ylabel("ROUGE-L difference (pp)")
        ax.set_title("Direct comparisons along the curve (bands: query bootstrap)")
        ax.legend(fontsize=7)
        save(fig, "curve_differences")

        fig, ax = plt.subplots(figsize=(6.5, 4))
        for key, label, color in (("dp_mean_r17_sigma", "Gaussian mean, R17 calibration", "#d62728"),
                                  ("dp_mean_fw_sigma", "Gaussian mean, finite-world", "#e377c2"),
                                  ("dp_select_fw_sigma", "Gaussian select, finite-world", "#17becf")):
            ax.plot(ts, [curve[f"{t:.3f}"]["calibration"][key] for t in ts], marker="o", ms=3, color=color, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("Session-level membership-success upper bound")
        ax.set_ylabel("Calibrated noise sigma")
        ax.set_title("Gaussian noise needed for the same bound")
        ax.legend(fontsize=8)
        save(fig, "sigma_calibration")

    sc = s.get("scaling", {})
    if sc:
        targets = sorted({e["target"] for e in sc.values()})
        fig, axes = plt.subplots(1, len(targets), figsize=(4.2 * len(targets), 3.8), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, t in zip(axes, targets):
            pts = sorted((e for e in sc.values() if abs(e["target"] - t) < 1e-9), key=lambda e: e["length"])
            Ls = [e["length"] for e in pts]
            for key, color, label in (("pac_select_minus_dp_select_fw_support", "#1f77b4", "C1"),
                                      ("pac_mean_minus_dp_mean_fw_span", "#ff7f0e", "C2"),
                                      ("pac_select_minus_dp_mean_r17", "#d62728", "C3"),
                                      ("pac_select_minus_public_centroid", "#2ca02c", "C5")):
                v = [e["comparisons"][key]["difference_pp"] for e in pts]
                lo = [e["comparisons"][key]["hier_ci"][0] for e in pts]
                hi = [e["comparisons"][key]["hier_ci"][1] for e in pts]
                ax.plot(Ls, v, marker="o", ms=3, color=color, label=label)
                ax.fill_between(Ls, lo, hi, color=color, alpha=0.15)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Session length L (queries)")
            ax.set_title(f"Bound {t:.0%}")
        axes[0].set_ylabel("ROUGE-L difference (pp)")
        axes[-1].legend(fontsize=8)
        fig.suptitle("Session scaling (bands: hierarchical bootstrap over orders and sessions)")
        save(fig, "session_scaling")
    print(f"figures written to {fig_dir}")
    return 0


# --------------------------------------------------------------------------
# Chinese report
# --------------------------------------------------------------------------

def pct(x):
    return f"{x * 100:.1f}%"


def pp(r, key="twoway_ci"):
    return f"{r['difference_pp']:+.2f} 个百分点，区间 {fmt_ci(r[key])}"


def report(cfg) -> int:
    out = out_dir(cfg)
    s = read_json(out / "summary.json")
    env = read_json(out / "environment.json", {}) or {}
    progress = read_json(out / "progress.json", {}) or {}
    status = s["status"]
    tag = {"SUCCESS": "", "PARTIAL": "（PARTIAL：部分配置未完成）", "FAILED": "（FAILED：结果未通过完整性检查）"}[status]
    L = []
    L.append(f"# 第 26 轮：同一有限世界校准下，PAC 与高斯基线的直接效用对比{tag}")
    L.append("")
    main = s.get("main")
    rep = s["reproduction"]
    L.append(
        "脚本 `samsum/run_round26.py`、`samsum/round26_core.py` 和 `samsum/analyze_round26.py`，配置 "
        "`samsum/config_round26.json`，结果在 `outputs/samsum/round26/`。数据仍是第 16 轮开发集缓存：SAMSum 测试集第 0–63 条，"
        "MiniLM 编码，32 个私有 teacher、32 个公开替换 teacher、100 个公开 few-shot 候选，128 个成对互补的替换世界，"
        "每个世界恰好一半私有。没有加载 Llama，没有打开未见题。这 64 条已用于第 16–17 轮的选择，下面所有结果都按开发集解读。")
    L.append("")
    L.append("**设计来源。** 本轮收到的指令规定了流水线、输出和上传规则，没有给出实验网格。网格在任何第 26 轮模拟之前写入配置文件，"
             "依据第 16、17 轮设置和第 21 轮审计的建议（从带来源记录的第 16 轮逐题缓存重建第 17 轮输入）。")
    L.append("")
    L.append("## 问题")
    L.append("")
    L.append("第 17 轮的 +9.51 个百分点同时改变了两件事：发布对象（先选句发布 one-hot 选择，高斯基线发布平均嵌入）和校准方式"
             "（高斯用与数据无关的敏感度，PAC 用这 128 个世界的实际输出）。本轮把两者拆开：在同一组有限世界、同一整段会话成员推断上界下，"
             "让高斯基线也用实际世界输出校准，并发布与 PAC 相同的对象。主要问题是：PAC 相对这种直接对手还剩多少效用优势，"
             "以及优势如何随上界和会话长度变化。")
    L.append("")
    L.append("## 方法与校准")
    L.append("")
    L.append("每位 teacher 的成员先验为 50%。PAC 按会话互信息预算 log 2 + t log t + (1−t) log(1−t) 记账，只在世界输出有分歧时扣费；"
             "由二元数据处理不等式，贝叶斯成员推断成功率不超过 t。高斯基线用耦合界：把某 teacher 不在的 64 个世界与在的 64 个世界配对，"
             "成功率不超过配对整段会话距离 d 上 Φ(d/2σ) 的平均，取最差 teacher 等于 t 求 σ。配对先按距离最小化，再按当前 σ 下的界重配，"
             "只会让 σ 更小。`*_fw` 基线用的是实际世界输出，和 PAC 掌握同样的世界集合信息，所以它们是有限世界匹配基线，"
             "不是常规最坏情况 (ε, δ)-DP。")
    L.append("")
    if main:
        cal = main["calibration"]
        L.append(f"| 方法 | 发布对象 | 60% 时噪声 |")
        L.append("|---|---|---:|")
        L.append(f"| 高斯·平均嵌入（第17轮校准） | 平均嵌入，384 维全空间 | σ={cal['dp_mean_r17_sigma']:.3f} |")
        L.append(f"| 高斯·平均嵌入（有限世界） | 平均嵌入，384 维全空间 | σ={cal['dp_mean_fw_sigma']:.3f} |")
        L.append(f"| 高斯·平均嵌入（有限世界，子空间） | 只在世界差张成的子空间加噪 | σ={cal['dp_mean_fw_sigma']:.3f} |")
        L.append(f"| 高斯·先选句（有限世界，全坐标） | one-hot，100 个候选全加噪 | σ={cal['dp_select_fw_sigma']:.3f} |")
        L.append(f"| 高斯·先选句（有限世界，支撑） | 只在某个世界会选的候选上加噪，共识题直接发布 | σ={cal['dp_select_fw_sigma']:.3f} |")
        L.append(f"| 平均嵌入 PAC / 先选句 PAC | 平均嵌入 / one-hot | 会话预算 {cal['pac_session_mi_nats']:.4f} nat |")
        L.append("")
        L.append("预先登记的主要比较：C1 先选句 PAC − 高斯·先选句（支撑）；C2 平均嵌入 PAC − 高斯·平均嵌入（子空间）；"
                 "C3 先选句 PAC − 高斯·平均嵌入（第17轮校准），即第 17 轮的主结论；C4 先选句 PAC − 共识后公开回退（分歧题）；"
                 f"C5 先选句 PAC − 公开质心。关卡用会话×题目交叉 bootstrap 区间（{cfg['bootstrap']:,} 次），它同时计入模拟波动和题目抽样；"
                 "只重采会话的区间仍单独列出，但它只描述这 64 条固定题上的模拟波动。")
        L.append("")

    L.append("## 第 17 轮复现")
    L.append("")
    lr = (rep.get("legacy_rerun") or {}).get("comparison")
    rb = rep.get("rebuild") or {}
    rr = (rep.get("rebuilt_rerun") or {}).get("comparison")
    if lr:
        L.append(f"用原脚本 `compare_replacement_esa.py`、原参数（200 次会话、种子 73、60%）在旧 NPZ 上重跑，"
                 f"{lr['numeric_fields']} 个数值字段与记录{'完全一致' if lr['exact'] else '不一致'}，最大绝对差 {lr['max_abs_diff']:.3g}"
                 f"{'' if lr['exact'] else '（' + str(lr['worst_field']) + '）'}。")
    if rb:
        L.append(f"从第 16 轮 64 份逐题文本和 MiniLM 缓存重建的数组与旧 NPZ 的最大绝对差为 {rb.get('max_abs_diff', float('nan')):.3g}，"
                 f"重建时重新计算了全部 ROUGE，并在 `round16_manifest.json` 里记下每题文本和源文件的 SHA-256。"
                 f"后续实验使用{'重建缓存' if (rep.get('cache_choice') or {}).get('source') == 'round16_rebuilt' else '旧 NPZ'}。")
    if rr:
        L.append(f"原脚本在重建缓存上重跑，与记录{'完全一致' if rr['exact'] else '最大差 ' + format(rr['max_abs_diff'], '.3g')}。")
    cons = rep.get("simulator_consistency") or {}
    if cons:
        bad = [k for k, v in cons.items() if not v["ok"]]
        zs = [abs(v["z"][RL]) for v in cons.values() if not v["deterministic"]]
        L.append(f"新模拟器换了随机数流，同参数下六个共有方法{'都在 3 个蒙特卡洛标准误以内' if not bad else '有不一致：' + '、'.join(bad)}"
                 f"（ROUGE-L 最大 |z|={max(zs) if zs else 0:.2f}，公开质心和共识回退逐位相同）。")
    L.append("")

    if main:
        mm = main["methods"]
        L.append(f"## 主结果：整段 64 题、上界 {main['spec']['target']:.0%}")
        L.append("")
        L.append(f"{main['spec']['sessions']} 次会话，种子 {main['spec']['seed']}，{main['disputed_queries']} 条分歧题。"
                 "攻击者看到内部发布向量，是知道全部 128 个世界输出的贝叶斯攻击者；表中成功率是各 teacher 在会话上的平均。")
        L.append("")
        L.append("| 方法 | ROUGE-L 全部 | ROUGE-L 分歧 | 平均攻击 | 最差 teacher |")
        L.append("|---|---:|---:|---:|---:|")
        for name in core.METHODS:
            e = mm[name]
            a = e.get("attack")
            L.append(f"| {core.LABELS[name]} | {e['all']['rougeL']:.2f} | {e['disputed']['rougeL']:.2f} | "
                     f"{pct(a['mean']) if a else '—'} | {pct(a['worst_teacher']) if a else '—'} |")
        L.append("")
        c = main["comparisons"]
        c1 = c["pac_select_minus_dp_select_fw_support"]["all"]["rougeL"]
        c2 = c["pac_mean_minus_dp_mean_fw_span"]["all"]["rougeL"]
        c3 = c["pac_select_minus_dp_mean_r17"]["all"]["rougeL"]
        c4 = c["pac_select_minus_consensus_then_public"]["disputed"]["rougeL"]
        c5 = c["pac_select_minus_public_centroid"]["all"]["rougeL"]
        L.append(f"C1：先选句 PAC 减同对象的有限世界高斯，{pp(c1)}；只重采会话的区间 {fmt_ci(c1['session_ci'])}，"
                 f"只重采题目 {fmt_ci(c1['query_ci'])}。逐会话比较，PAC 更高的会话占 {pct(c1['session_win_rate'])}。")
        L.append("")
        L.append(f"C2：平均嵌入 PAC 减子空间高斯，{pp(c2)}。")
        L.append("")
        L.append(f"C3：先选句 PAC 减第 17 轮校准的平均嵌入高斯，{pp(c3)}，会话区间 {fmt_ci(c3['session_ci'])}。"
                 f"第 17 轮记录为 +9.51 [+9.29, +9.75]（会话区间）。")
        sec = {k: v["all"]["rougeL"] for k, v in c.items()}
        decomp = []
        for key, text in (("dp_mean_fw_minus_dp_mean_r17", "同为平均嵌入、只把校准换成有限世界"),
                          ("dp_select_fw_support_minus_dp_mean_r17", "高斯从第17轮平均嵌入换成有限世界先选句（支撑）")):
            if key in sec:
                decomp.append(f"{text}，高斯自身变化 {sec[key]['difference_pp']:+.2f} 个百分点，区间 {fmt_ci(sec[key]['twoway_ci'])}")
        if decomp:
            L.append("拆开看：" + "；".join(decomp) + "。")
        L.append("")
        L.append(f"C4：分歧题上先选句 PAC 减共识后公开回退，{pp(c4)}。C5：先选句 PAC 减公开质心，{pp(c5)}。")
        L.append("")
        wm = c.get("pac_select_minus_world_majority_select", {}).get("all", {}).get("rougeL")
        wd = c.get("dp_select_fw_support_minus_world_majority_select", {}).get("all", {}).get("rougeL")
        wn = c.get("world_majority_select_minus_nonprivate_world_esa", {}).get("all", {}).get("rougeL")
        if wm and wd and wn:
            L.append("**与世界无关的对照（试跑后补充，探索性）。** 缩小规模的试跑显示，先选句类方法可以高于无噪声 ESA，"
                     "说明效用可能主要来自全部世界会选中的候选集合，而这个集合与成员身份无关。为此在正式运行前加入两个对照："
                     "世界众数选句（选被最多世界选中的候选）和支撑内随机选句。两者只依赖全部 128 个世界，不依赖实际世界，"
                     "在这一有限先验下成员推断成功率恰为 50%，不需要任何隐私预算。预登记关卡没有因此改变。")
            L.append("")
            L.append(f"世界众数选句 ROUGE-L {mm['world_majority_select']['all']['rougeL']:.2f}，支撑内随机 "
                     f"{mm['support_random_select']['all']['rougeL']:.2f}，无噪声 ESA {mm['nonprivate_world_esa']['all']['rougeL']:.2f}。"
                     f"先选句 PAC 减世界众数 {pp(wm)}；同对象高斯减世界众数 {pp(wd)}；世界众数减无噪声 ESA {pp(wn)}。")
            L.append("")
        sl = main["session_level"]
        L.append("## 会话级效用")
        L.append("")
        L.append("| 方法 | 会话均值 5% | 25% | 中位 | 75% | 95% | 第1–16题 | 第49–64题 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name in ("public_centroid", "nonprivate_world_esa", "world_majority_select", "dp_mean_r17", "dp_mean_fw_span",
                     "dp_select_fw_support", "pac_mean", "pac_select"):
            q = sl["methods"][name]["quantiles"]
            pq = sl["methods"][name]["position_quartiles"]
            L.append(f"| {core.LABELS[name]} | {q['p05']:.2f} | {q['p25']:.2f} | {q['p50']:.2f} | {q['p75']:.2f} | "
                     f"{q['p95']:.2f} | {pq[0]:.2f} | {pq[-1]:.2f} |")
        L.append("")
        pe = sl["position_effects"]
        k1 = pe["pac_select_minus_dp_select_fw_support"]
        L.append(f"题目顺序固定，所以位置效应混有题目难度；比较同一位置上两种方法的差更有意义。C1 在前 16 题为 "
                 f"{k1['first_quarter']:+.2f} {fmt_ci(k1['first_quarter_ci'])}，后 16 题为 {k1['last_quarter']:+.2f} "
                 f"{fmt_ci(k1['last_quarter_ci'])}，后减前 {k1['last_minus_first']:+.2f} {fmt_ci(k1['last_minus_first_ci'])}（会话区间）。")
        at = sl["attack_trajectory"]
        L.append(f"成员攻击随会话累积：先选句 PAC 的平均成功率在第 1、16、64 题后分别为 "
                 f"{pct(at['pac_select']['1'])}、{pct(at['pac_select']['16'])}、{pct(at['pac_select']['64'])}；"
                 f"同对象高斯为 {pct(at['dp_select_fw_support']['1'])}、{pct(at['dp_select_fw_support']['16'])}、"
                 f"{pct(at['dp_select_fw_support']['64'])}。")
        L.append("")

    curve = s.get("curve", {})
    if curve:
        L.append("## 隐私–效用曲线")
        L.append("")
        L.append(f"整段 64 题，上界从 {min(float(t) for t in curve):.1%} 到 {max(float(t) for t in curve):.0%}，"
                 f"每档 {len(cfg['curve']['seeds'])} 个种子×{cfg['curve']['sessions']} 次会话。区间为合并会话 bootstrap / 题目 bootstrap。")
        L.append("")
        L.append("| 上界 | 先选句 PAC | 高斯先选句（支撑） | 平均嵌入 PAC | 高斯平均（子空间） | 高斯平均（第17轮） | C1 | C1 题目区间 | C3 |")
        L.append("|---:|---:|---:|---:|---:|---:|---:|---|---:|")
        for t in sorted(curve, key=float):
            e = curve[t]
            m_ = e["methods"]
            cc = e["comparisons"]
            L.append(f"| {float(t):.1%} | {m_['pac_select']['rougeL_all']:.2f} | {m_['dp_select_fw_support']['rougeL_all']:.2f} | "
                     f"{m_['pac_mean']['rougeL_all']:.2f} | {m_['dp_mean_fw_span']['rougeL_all']:.2f} | "
                     f"{m_['dp_mean_r17']['rougeL_all']:.2f} | "
                     f"{cc['pac_select_minus_dp_select_fw_support']['difference_pp']:+.2f} | "
                     f"{fmt_ci(cc['pac_select_minus_dp_select_fw_support']['query_ci'])} | "
                     f"{cc['pac_select_minus_dp_mean_r17']['difference_pp']:+.2f} |")
        L.append("")
        if s["missing"].get("curve"):
            L.append(f"未完成的曲线格：{len(s['missing']['curve'])} 个，见 `remaining_tasks.json`。")
            L.append("")

    sc = s.get("scaling", {})
    if sc:
        L.append("## 会话长度")
        L.append("")
        L.append(f"会话长度 L 取 {cfg['scaling']['lengths']}，每个 L 用 {len(cfg['scaling']['order_seeds'])} 种随机题序的前 L 题，"
                 f"每种题序 {len(cfg['scaling']['sim_seeds'])} 个种子×{cfg['scaling']['sessions']} 次会话，"
                 "每个 L 都按该长度重新校准到同一整段会话上界。区间先重采题序、再在题序内重采会话。")
        L.append("")
        L.append("| L | 上界 | C1 | C1 区间 | C2 | C3 | C5 | 分歧题比例 |")
        L.append("|---:|---:|---:|---|---:|---:|---:|---:|")
        for e in sorted(sc.values(), key=lambda e: (e["target"], e["length"])):
            cc = e["comparisons"]
            L.append(f"| {e['length']} | {e['target']:.0%} | {cc['pac_select_minus_dp_select_fw_support']['difference_pp']:+.2f} | "
                     f"{fmt_ci(cc['pac_select_minus_dp_select_fw_support']['hier_ci'])} | "
                     f"{cc['pac_mean_minus_dp_mean_fw_span']['difference_pp']:+.2f} | "
                     f"{cc['pac_select_minus_dp_mean_r17']['difference_pp']:+.2f} | "
                     f"{cc['pac_select_minus_public_centroid']['difference_pp']:+.2f} | {e['disputed_fraction']:.2f} |")
        tr = s.get("scaling_trend_60", {})
        if tr:
            L.append("")
            L.append("60% 下各比较随 L 的 Spearman 相关：" + "；".join(
                f"{k.replace('_minus_', ' − ')} ρ={v['spearman_rho']:+.2f}" for k, v in tr.items()) + f"（{len(next(iter(tr.values()))['points'])} 个点，仅作描述）。")
        L.append("")

    L.append("## 预先登记的关卡")
    L.append("")
    L.append("| 关卡 | 结果 | 依据 |")
    L.append("|---|---|---|")
    for k, v in s["gates"].items():
        L.append(f"| {k} | {v['result']} | {v['evidence']} |")
    L.append("")
    L.append("关卡定义见 `samsum/config_round26.json`。")
    L.append("")

    L.append("## 结论")
    L.append("")
    g = s["gates"]
    if main:
        verdict = {
            "PASS": "在同一有限世界、同一发布对象下，PAC 仍保留可分辨的效用优势",
            "FAIL": "在同一有限世界、同一发布对象下，PAC 相对高斯基线没有达到预先登记的优势标准",
            "INCONCLUSIVE": "直接对比尚无定论",
        }
        L.append(f"先选句：{verdict[g['G2']['result']]}（C1 {pp(c1)}）。平均嵌入：{verdict[g['G3']['result']]}（C2 {pp(c2)}）。"
                 f"第 17 轮的 C3 本轮为 {c3['difference_pp']:+.2f} 个百分点；它与 C1 的差距说明，第 17 轮的大部分差距来自"
                 f"{'发布对象和校准方式，而不是 PAC 本身' if abs(c1['difference_pp']) < 0.5 * abs(c3['difference_pp']) else 'PAC 机制本身，发布对象和校准方式只占一部分'}。")
        L.append("")
        if g["G5"]["result"] == "PASS":
            L.append(f"相对公开质心（C5），先选句 PAC {pp(c5)}，关卡 G5 通过。但这 64 条开发题已用于第 16–17 轮的选择，"
                     "第 16 轮无噪声 ESA 相对公开 few-shot 质心的跨题区间 [−0.79, +3.75] 跨过 0，这一收益需要独立题集确认。")
        else:
            L.append(f"相对公开质心（C5），先选句 PAC {pp(c5)}，关卡 G5 未通过，私有 teacher 带来的可部署收益仍未得到确认。")
        wm = c.get("pac_select_minus_world_majority_select", {}).get("all", {}).get("rougeL")
        if wm:
            if wm["twoway_ci"][0] <= 0:
                L.append(f"更关键的是，与世界无关的世界众数选句不花任何隐私预算，先选句 PAC 相对它为 {pp(wm)}，"
                         "没有显示出超过它的证据。这个设置里，先选句的效用主要来自世界集合共同支持的候选，"
                         "而不是对实际成员组合的依赖；PAC 与高斯谁更省噪声，不能说明成员隐私机制有实际价值。")
            else:
                L.append(f"与世界无关的世界众数选句不花隐私预算，先选句 PAC 相对它为 {pp(wm)}，说明 PAC 发布仍携带了"
                         "依赖实际成员组合的有用信息。")
        L.append("")
    L.append("## 局限")
    L.append("")
    L.append("- 64 条题目来自开发集，已参与第 16–17 轮的编码器、候选数和 teacher 数选择；本轮没有新的独立题集。")
    L.append("- 有限世界高斯基线和 PAC 都只对这 128 个世界的先验成立，不是对任意相邻数据集的 DP 保证；论文中应使用“有限世界匹配高斯基线”这一名称。")
    L.append("- 攻击者看到内部发布向量，比只看到所选摘要更强；成功率是这个强攻击者的贝叶斯成功率，理论上界仍是校准目标。")
    L.append("- 耦合界只是成员推断成功率的上界，不一定紧；更紧的界会让高斯基线噪声更小，C1、C2 可能缩小。")
    L.append("- 只用了 MiniLM 和 100 个公开候选；会话长度实验的小 L 由随机题序的前 L 题组成，题目难度和 L 混在一起，靠多个题序缓解。")
    L.append("")
    L.append("## 复现与运行")
    L.append("")
    L.append("执行 `bash samsum/run_round26.sh`（nohup 后台运行全流程），断点续跑用 `bash samsum/resume_round26.sh`，"
             "查看进度用 `bash samsum/monitor_round26.sh`。逐格模拟结果在 `outputs/samsum/round26/cells/`，作为检查点不上传；"
             "汇总表、图和统计在 `outputs/samsum/round26/`。")
    stages = progress.get("stages", {})
    rt = sum(v.get("runtime_seconds", 0) or 0 for v in stages.values())
    L.append(f"模拟阶段累计墙钟 {rt / 60:.1f} 分钟，CPU {env.get('cpu_count', '?')} 核、{cfg['workers']} 个工作进程，"
             f"未使用 GPU。状态：{status}。")
    L.append("")
    report_path = REPORT_DIR / REPORT_NAME
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    update_readme(s, cfg)
    print(f"report written to {report_path}")
    return 0


def update_readme(s, cfg) -> None:
    path = REPORT_DIR / "README.md"
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    row = ("| 26 | 同一有限世界、同一发布对象下，PAC 相对校准到同一会话上界的高斯基线还有多少效用优势 | "
           "第 16 轮开发集 MiniLM 缓存（重建并校验）；上界曲线与会话长度 | "
           f"[26-PAC与DP直接效用对比]({REPORT_NAME}) |")
    lines = [l for l in lines if not l.startswith("| 26 |")]
    idx = max(i for i, l in enumerate(lines) if l.startswith("| 25 |"))
    lines.insert(idx + 1, row)
    # paragraph
    lines = [l for l in lines if not l.startswith("第 26 轮")]
    while lines and lines[-1].strip() == "":
        lines.pop()
    main = s.get("main")
    if main:
        c = main["comparisons"]
        c1 = c["pac_select_minus_dp_select_fw_support"]["all"]["rougeL"]
        c3 = c["pac_select_minus_dp_mean_r17"]["all"]["rougeL"]
        c5 = c["pac_select_minus_public_centroid"]["all"]["rougeL"]
        flag = "" if s["status"] == "SUCCESS" else f"（{s['status']}）"
        para = (f"第 26 轮{flag}回到第 16 轮开发缓存，让高斯基线也用这 128 个世界的实际输出校准到同一整段会话 60% 上界，"
                f"并发布与先选句 PAC 相同的 one-hot 选择。先选句 PAC 减这一同对象高斯为 {c1['difference_pp']:+.2f} 个百分点，"
                f"交叉区间 {fmt_ci(c1['twoway_ci'])}；同一模拟里第 17 轮口径的差为 {c3['difference_pp']:+.2f}。"
                f"相对公开质心为 {c5['difference_pp']:+.2f}，区间 {fmt_ci(c5['twoway_ci'])}。")
        lines += ["", para]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate(cfg) -> int:
    out = out_dir(cfg)
    s = read_json(out / "summary.json")
    problems = list(s["integrity"]["problems"]) if s else ["summary.json missing"]
    required = ["summary.json", "table.md", "method_results.csv", "comparisons.csv", "privacy_utility_curve.csv",
                "session_scaling.csv", "session_level.csv", "gates.csv", "statistical_results.json",
                "round16_manifest.json", "reproduction/reproduction.json", "environment.json", "config.json"]
    missing_files = [f for f in required if not (out / f).is_file()]
    figs = ["main_methods", "attack_trajectory", "session_distribution", "position_quartiles",
            "privacy_utility_curve", "curve_differences", "sigma_calibration", "session_scaling"]
    missing_figs = [f"{f}.{ext}" for f in figs for ext in ("png", "pdf") if not (out / "figures" / f"{f}.{ext}").is_file()]
    report_path = REPORT_DIR / REPORT_NAME
    report_ok = report_path.is_file()
    consistency = []
    if report_ok and s and s.get("main"):
        text = report_path.read_text(encoding="utf-8")
        c1 = s["main"]["comparisons"]["pac_select_minus_dp_select_fw_support"]["all"]["rougeL"]
        needle = f"{c1['difference_pp']:+.2f}"
        if needle not in text:
            consistency.append(f"report does not contain C1 value {needle}")
        if s["status"] != "SUCCESS" and s["status"] not in text:
            consistency.append("report does not state the non-success status")
    status = s["status"] if s else "FAILED"
    if missing_files or consistency or not report_ok:
        status = "FAILED" if status == "FAILED" or consistency or not report_ok else "PARTIAL"
    if missing_figs and status == "SUCCESS":
        status = "PARTIAL"
    result = {
        "status": status,
        "summary_status": s["status"] if s else None,
        "problems": problems,
        "missing_files": missing_files,
        "missing_figures": missing_figs,
        "report_present": report_ok,
        "report_consistency": consistency,
        "gates": {k: v["result"] for k, v in (s or {}).get("gates", {}).items()},
        "missing_cells": (s or {}).get("integrity", {}).get("missing_cells"),
        "time": now_iso(),
    }
    write_json(out / "integrity.json", result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if status != "FAILED" else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["stats", "figures", "report", "validate"])
    args = parser.parse_args()
    cfg = load_config()
    write_json(out_dir(cfg) / "config.json", cfg)
    return {"stats": stats, "figures": figures, "report": report, "validate": validate}[args.command](cfg)


if __name__ == "__main__":
    sys.exit(main())
