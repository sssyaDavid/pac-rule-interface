"""Round 28 completeness and integrity checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import round28_core as C


REQUIRED = [
    "cache_audit.json",
    "round27_reproduction.csv",
    "round27_reproduction_audit.md",
    "privacy_accounting.json",
    "summary.csv",
    "statistical_results.json",
    "phase6_diagnostics.json",
    "phase7_fidelity.json",
    "gates.json",
    "validation.json",
]


def validate(out: Path, cfg: dict) -> dict:
    checks = []

    def add(name, ok, detail=""):
        checks.append({"name": name, "passed": bool(ok), "detail": str(detail)})

    r27 = C.REPO / cfg["source_round27"]
    add("round27_arrays_present", (r27 / "arrays" / "0000.npz").exists(), "Round 27 cache")
    add("no_llm_generation_flag", cfg.get("forbid_llm_generation") is True, "generation forbidden")
    for name in REQUIRED:
        if name == "validation.json":
            continue
        add(f"exists_{name}", (out / name).exists(), name)
    add("tables_present", (out / "tables" / "table1_dp_vs_pac.csv").exists(), "tables")
    add("figures_present", (out / "figures" / "fig1_privacy_utility_tradeoff.png").exists(), "figures")
    report = (out / "smoke_report.md") if cfg.get("smoke") else (C.REPO / cfg["report"])
    add("chinese_report", report.exists() and report.stat().st_size > 500, str(report))
    audit = C.read_json(out / "cache_audit.json", {})
    add("cache_audit_passed", bool(audit.get("passed")), audit.get("detail", ""))
    # Sensitivity checks
    acct = C.read_json(out / "privacy_accounting.json", {})
    sens = (acct.get("dp") or {}).get("sensitivity_checks") or {}
    add("score_sensitivity_holds", bool(sens.get("score_bound_holds")), sens.get("score_linf_max_observed"))
    add("onehot_sensitivity_holds", bool(sens.get("onehot_bound_holds")), sens.get("onehot_l2_max_observed"))
    add("mean_sensitivity_holds", bool(sens.get("mean_bound_holds")), sens.get("mean_l2_max_observed"))
    # No raw teacher text in published json
    leaked = []
    for p in out.glob("*.json"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "Dialogue:" in txt and "Summary:" in txt:
            leaked.append(p.name)
    add("no_raw_dialogues_in_json", not leaked, leaked)
    passed = all(c["passed"] for c in checks)
    result = {"passed": passed, "n_checks": len(checks), "n_passed": sum(c["passed"] for c in checks),
              "failed": [c["name"] for c in checks if not c["passed"]], "checks": checks}
    C.write_json(out / "validation.json", C.json_safe(result))
    return result
