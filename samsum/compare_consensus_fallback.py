"""Score consensus-then-public against cached PAC-ESA releases.

Consensus queries keep the clean ESA selection. Disputed queries fall back to
the public centroid. Both branches are independent of the realized world, so
the trace bound and the membership attack on this release are the null values.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "outputs/samsum/esa_llama8b/pac_cached32"
SOURCE = ROOT / "results.json"
OUTPUT = ROOT / "consensus_fallback32.json"
METRICS = ("rouge1", "rouge2", "rougeL")
BASELINE = "consensus_then_public"


def summarize(group, methods_to_report, comparators, seed):
    if not group:
        return {"queries": 0, "methods": {}, "paired_rougeL": {}}

    n = len(group)
    bootstrap = np.random.default_rng(seed).integers(n, size=(10000, n))
    methods = {}
    for name in methods_to_report:
        entries = [row["methods"][name] for row in group]
        methods[name] = {
            metric: float(np.mean([entry[metric] for entry in entries]))
            for metric in METRICS
        }
        methods[name]["mean_teacher0_attack_accuracy"] = float(np.mean([
            entry["teacher0_attack_accuracy"] for entry in entries
        ]))
        bounds = [entry["trace_upper_bound_nats"] for entry in entries]
        methods[name]["max_trace_upper_bound_nats"] = (
            max(bounds) if all(bound is not None for bound in bounds) else None
        )

    paired = {}
    for name in comparators:
        diff = 100 * np.array([
            row["methods"][name]["rougeL"] - row["methods"][BASELINE]["rougeL"]
            for row in group
        ])
        draws = diff[bootstrap].mean(axis=1)
        tolerance = 1e-10
        paired[f"{name}_minus_{BASELINE}"] = {
            "mean_delta_points": float(diff.mean()),
            "paired_bootstrap_95_ci_points": np.quantile(
                draws, [0.025, 0.975]
            ).tolist(),
            "wins": int(np.sum(diff > tolerance)),
            "ties": int(np.sum(np.abs(diff) <= tolerance)),
            "losses": int(np.sum(diff < -tolerance)),
        }
    return {"queries": n, "methods": methods, "paired_rougeL": paired}


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    original_rows = source["rows"]
    if len(original_rows) != 32 or len({row["query"] for row in original_rows}) != 32:
        raise ValueError("Expected the completed PAC-ESA report with 32 distinct queries.")

    pac_names = [
        name for budget in source["budgets"]
        for name in (f"embedding_pac_{budget:g}", f"decode_first_pac_{budget:g}")
    ]
    comparators = ["esa_no_noise", *pac_names]
    methods_to_report = [BASELINE, "public_centroid", *comparators]

    rows = []
    for row in original_rows:
        original = row["methods"]
        consensus = row["consensus"]
        fallback_source = "esa_no_noise" if consensus else "public_centroid"
        fallback = {
            **{metric: original[fallback_source][metric] for metric in METRICS},
            "trace_upper_bound_nats": 0.0,
            "teacher0_attack_accuracy": 0.5,
        }
        rows.append({
            "query": row["query"],
            "consensus": consensus,
            "fallback_source": fallback_source,
            "methods": {**original, BASELINE: fallback},
        })

    groups = {
        "all": rows,
        "consensus": [row for row in rows if row["consensus"]],
        "disputed": [row for row in rows if not row["consensus"]],
    }
    summary = {
        label: summarize(group, methods_to_report, comparators, seed=42 + i)
        for i, (label, group) in enumerate(groups.items())
    }
    report = {
        "source": str(SOURCE),
        "baseline": BASELINE,
        "privacy_scope": "Fixed query, candidate pool, teacher evidence, and finite world prior",
        "delta_direction": "comparison method minus consensus_then_public",
        "summary": summary,
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
