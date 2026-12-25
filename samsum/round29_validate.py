#!/usr/bin/env python3
"""Final Round 29 validation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import round29_core as C


def main():
    cfg = C.load_config()
    out = C.out_dir(cfg)
    errors = []
    required = [
        "cache_audit.json",
        "experiment_audit.md",
        "preregistration.json",
        "phase_a_baselines.json",
        "main_gaussian_results.json",
        "main_discrete_results.json",
        "math_checks.json",
        "statistical_results.json",
        "tables/table1_main_utility.csv",
        "figures/fig1_budget_vs_rougeL.pdf",
    ]
    for rel in required:
        if not (out / rel).exists():
            errors.append(f"missing {rel}")
    report = REPO / "实验总结" / "29-面向决策效用的PAC隐私聚合优化.md"
    if not report.exists():
        errors.append("missing Chinese report")
    audit = C.read_json(out / "cache_audit.json", {})
    if not audit.get("passed"):
        errors.append("cache audit failed")
    util = out / "cache" / "utility_tensor.npz"
    if util.exists():
        z = np.load(util)
        if z["inner"].shape != (100, 128, 100):
            errors.append(f"utility tensor shape {z['inner'].shape}")
    else:
        errors.append("missing utility tensor")
    disc = C.read_json(out / "main_discrete_results.json", {})
    for name, rec in disc.items():
        if rec.get("all_feasible") is False:
            errors.append(f"infeasible discrete method {name}")
    feas = C.read_json(out / "privacy_feasibility_main.json", {})
    for name, rec in feas.items():
        if rec.get("all_feasible") is False:
            errors.append(f"infeasible gaussian {name}")
    # reproduction sanity: dynamic M1/M2 should be near Round 28
    gauss = C.read_json(out / "main_gaussian_results.json", {})
    m1 = (gauss.get("mean_embedding_pac_dynamic") or {}).get("rougeL")
    m2 = (gauss.get("select_first_onehot_pac_dynamic") or {}).get("rougeL")
    if m1 is not None and abs(m1 - 27.3042) > 0.15:
        errors.append(f"M1 ROUGE-L {m1} far from Round 28 27.3042")
    if m2 is not None and abs(m2 - 29.616) > 0.15:
        errors.append(f"M2 ROUGE-L {m2} far from Round 28 29.616")
    status = "PASSED" if not errors else "FAILED"
    C.write_json(out / "validation.json", {"status": status, "errors": errors})
    print(status, errors)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
