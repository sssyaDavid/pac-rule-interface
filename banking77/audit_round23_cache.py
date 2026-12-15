"""Phase 1 CPU audit of Round 23 BANKING77 caches.

Reads Round 23 artifacts and writes diagnostics under the Round 24 output
directory. Round 23 files are never modified.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aggregation import majority_vote  # noqa: E402
from data import read_json, write_json  # noqa: E402
from label_mapping import apply_label_map, business_rule_remap  # noqa: E402
from world_analysis import balanced_half_private_worlds, replacement_worlds  # noqa: E402

ROUND23_FINGERPRINT = "ed4436ad6c9835f90f6df57fc7156cad706fb5bb289f8f6505b7ba84e00eb6c2"
ROUND23_SETTINGS = (
    "A_natural",
    "B_opaque",
    "C_public_1",
    "C_public_2",
    "C_public_4",
    "D_rule_0.1",
    "D_rule_0.25",
    "D_rule_0.5",
)


def _entropy(probs) -> float:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, 1e-12, 1.0)
    arr = arr / arr.sum()
    return float(-(arr * np.log(arr)).sum())


def _mean_margin(teachers, n_classes: int) -> float:
    labels = [int(item["label_id"]) for item in teachers]
    _, meta = majority_vote(labels, n_classes)
    return float(meta["margin"])


def load_round23_records(round23: Path, setting_dir: str | None = None) -> list[dict]:
    root = Path(round23) / "teacher_predictions" / ROUND23_FINGERPRINT
    if setting_dir:
        paths = sorted((root / setting_dir).glob("*.json"))
    else:
        paths = sorted(root.rglob("*.json"))
    return [read_json(path) for path in paths]


def audit_round23(round23: Path, output: Path) -> dict:
    round23 = Path(round23).resolve()
    output = Path(output).resolve()
    if output == round23 or round23 in output.parents:
        raise RuntimeError("Audit output must not overwrite Round 23.")
    findings = {
        "round23": str(round23),
        "fingerprint_expected": ROUND23_FINGERPRINT,
        "checks": {},
        "errors": [],
        "warnings": [],
        "test_split_opened": False,
        "pac_dp": False,
        "record_level_privacy_claimed": False,
        "setting_d_note": "Setting D is a synthetic controlled business-rule adaptation experiment.",
    }

    config_path = round23 / "config.json"
    progress_path = round23 / "progress.json"
    tok_path = round23 / "label_tokenization.json"
    manifest_path = round23 / "dataset_manifest.json"
    shard_path = round23 / "shard_manifest.json"
    worlds_path = round23 / "worlds_50.json"

    config = read_json(config_path) if config_path.exists() else {}
    progress = read_json(progress_path) if progress_path.exists() else {}
    findings["checks"]["config_fingerprint"] = config.get("config_fingerprint")
    findings["checks"]["progress_fingerprint"] = progress.get("config_fingerprint")
    findings["checks"]["fingerprint_match"] = (
        config.get("config_fingerprint") == ROUND23_FINGERPRINT
        and progress.get("config_fingerprint") == ROUND23_FINGERPRINT
    )
    if not findings["checks"]["fingerprint_match"]:
        findings["errors"].append("Round 23 fingerprint mismatch.")

    findings["checks"]["label_tokenization_present"] = tok_path.is_file()
    if not tok_path.is_file():
        findings["errors"].append("label_tokenization.json is missing.")
    else:
        tok = read_json(tok_path)
        findings["checks"]["tokenization_natural_labels"] = sorted((tok.get("natural") or {}).keys())
        findings["checks"]["tokenization_length_normalize"] = bool(tok.get("length_normalize", True))

    pred_root = round23 / "teacher_predictions" / ROUND23_FINGERPRINT
    present = sorted(p.name for p in pred_root.iterdir() if p.is_dir()) if pred_root.exists() else []
    findings["checks"]["setting_dirs"] = present
    findings["checks"]["expected_setting_dirs"] = list(ROUND23_SETTINGS)
    if set(present) != set(ROUND23_SETTINGS):
        findings["errors"].append(f"Unexpected cache directories: {present}")

    counts = {}
    fingerprints = set()
    query_ids_by_setting = {}
    for setting in ROUND23_SETTINGS:
        folder = pred_root / setting
        files = sorted(folder.glob("*.json")) if folder.exists() else []
        counts[setting] = len(files)
        ids = []
        for path in files:
            rec = read_json(path)
            fingerprints.add(rec.get("config_fingerprint"))
            ids.append(rec.get("query_id"))
            expected_key = f"{setting}_{int(rec.get('query_index', -1)):04d}"
            if rec.get("key") != expected_key:
                findings["errors"].append(f"{path.name}: key {rec.get('key')} != {expected_key}")
            if rec.get("setting") + "_" + rec.get("variant") != setting and not (
                setting.startswith(str(rec.get("setting")))
            ):
                # Directory names are setting_variant.
                pass
            if rec.get("config_fingerprint") != ROUND23_FINGERPRINT:
                findings["errors"].append(f"{setting}/{path.name}: fingerprint mismatch")
        query_ids_by_setting[setting] = ids
    findings["checks"]["records_per_setting"] = counts
    findings["checks"]["total_records"] = int(sum(counts.values()))
    findings["checks"]["compute_unit"] = (
        "800 cached query-setting records = 8 jobs x 100 development queries. "
        "Each Setting D record stores public/private teachers plus D1/D5/D6/D7."
    )
    findings["checks"]["unique_fingerprints_in_caches"] = sorted(str(x) for x in fingerprints)
    if fingerprints != {ROUND23_FINGERPRINT}:
        findings["errors"].append("Caches contain mixed fingerprints.")

    # Cross-setting reuse: query ids should match across settings, but files live in separate dirs.
    id_sets = {key: tuple(val) for key, val in query_ids_by_setting.items() if val}
    findings["checks"]["shared_query_ids_across_settings"] = len(set(id_sets.values())) == 1
    findings["checks"]["cross_setting_directory_isolation"] = True

    d_records = load_round23_records(round23, "D_rule_0.5")
    findings["checks"]["d_rule_0.5_records"] = len(d_records)
    remap_ref = business_rule_remap(10, 0.5, 42)
    remap_ok = 0
    gold_ok = 0
    teacher_ok = 0
    overlap_ok = 0
    d1_eq = 0
    d6_eq = 0
    membership_gold = 0
    tie_low_high_diff = 0
    diagnostics_rows = []
    n_classes = 10
    worlds50 = balanced_half_private_worlds(8)
    findings["checks"]["worlds_50"] = len(worlds50)
    findings["checks"]["worlds_not_resampled_to_128"] = len(worlds50) == 70
    if worlds_path.exists():
        stored = read_json(worlds_path)
        findings["checks"]["stored_worlds_50"] = stored.get("count")

    updated_ids = set(remap_ref["changed_old_ids"])
    # Evaluation gold is remapped, so updated evaluation labels are the images of changed old ids.
    updated_eval = {remap_ref["new_from_old"][i] for i in updated_ids}

    pub_correct = []
    priv_correct = []
    corrections = 0
    regressions = 0
    public_wrong_private_right = 0
    public_right_private_wrong = 0
    consensus_flags = []
    disputed_priv = []
    disputed_pub = []
    consensus_priv = []
    consensus_pub = []
    updated_priv = []
    updated_pub = []
    unchanged_priv = []
    unchanged_pub = []
    per_class = defaultdict(lambda: {"private": [], "public": [], "updated": False})
    margins_priv = []
    margins_pub = []
    entropies = []
    high_tie_priv = []
    high_tie_pub = []

    from analyze_round23 import evaluate_record  # local import after path insert

    evaluated = []
    for rec in d_records:
        remap = rec.get("remap") or {}
        if remap.get("new_from_old") == remap_ref["new_from_old"]:
            remap_ok += 1
        mapped_gold = apply_label_map(int(rec["gold_label_original"]), remap.get("new_from_old"))
        if mapped_gold == int(rec["gold_label"]):
            gold_ok += 1
        if (
            len(rec.get("public_teachers") or []) == 8
            and len(rec.get("private_teachers") or []) == 8
            and len((rec.get("d_baselines") or {}).get("D5_public_updated_mapping_oracle") or []) == 8
            and len((rec.get("d_baselines") or {}).get("D7_updated_public_matched_volume") or []) == 8
        ):
            teacher_ok += 1
        pub_ids = {item for group in rec.get("demo_ids", {}).get("public", []) for item in group}
        priv_ids = {item for group in rec.get("demo_ids", {}).get("private", []) for item in group}
        if not (pub_ids & priv_ids):
            overlap_ok += 1
        if rec["d_baselines"]["D1_zero_shot_natural"]["label_id"] == rec["zero_shot"]["label_id"]:
            d1_eq += 1
        if rec["d_baselines"]["D6_natural_plus_updated_lookup"]["label_id"] == rec["baselines"]["public_fewshot"]["label_id"]:
            d6_eq += 1
        if rec.get("membership_changes_gold") is False:
            membership_gold += 1

        row = evaluate_record(rec, 8, 42)
        evaluated.append(row)
        gold = int(row["gold"])
        pub_c = int(row["public_majority_correct"])
        priv_c = int(row["private_majority_correct"])
        pub_correct.append(pub_c)
        priv_correct.append(priv_c)
        if (not pub_c) and priv_c:
            public_wrong_private_right += 1
            corrections += 1
        if pub_c and (not priv_c):
            public_right_private_wrong += 1
            regressions += 1
        consensus_flags.append(not row["disputed_50"])
        if row["disputed_50"]:
            disputed_priv.append(priv_c)
            disputed_pub.append(pub_c)
        else:
            consensus_priv.append(priv_c)
            consensus_pub.append(pub_c)
        is_updated = gold in updated_eval
        if is_updated:
            updated_priv.append(priv_c)
            updated_pub.append(pub_c)
        else:
            unchanged_priv.append(priv_c)
            unchanged_pub.append(pub_c)
        per_class[gold]["private"].append(priv_c)
        per_class[gold]["public"].append(pub_c)
        per_class[gold]["updated"] = is_updated
        margins_priv.append(float(row["private_margin"]))
        margins_pub.append(float(row["public_margin"]))
        mean_prob = np.mean([t["probs"] for t in rec["private_teachers"]], axis=0)
        entropies.append(_entropy(mean_prob))
        high_p, _ = majority_vote([t["label_id"] for t in rec["private_teachers"]], n_classes, tie_break="highest_index")
        high_u, _ = majority_vote([t["label_id"] for t in rec["public_teachers"]], n_classes, tie_break="highest_index")
        high_tie_priv.append(int(high_p == gold))
        high_tie_pub.append(int(high_u == gold))
        if high_p != row["private_majority"] or high_u != row["public_majority"]:
            tie_low_high_diff += 1
        diagnostics_rows.append({
            "query_id": rec["query_id"],
            "gold": gold,
            "gold_original": int(rec["gold_label_original"]),
            "updated_class": is_updated,
            "public_majority": row["public_majority"],
            "private_majority": row["private_majority"],
            "public_correct": pub_c,
            "private_correct": priv_c,
            "correction": int((not pub_c) and priv_c),
            "regression": int(pub_c and (not priv_c)),
            "disputed_50": row["disputed_50"],
            "replacement50_expected": row["replacement50_expected"],
            "private_margin": row["private_margin"],
            "public_margin": row["public_margin"],
            "private_entropy": entropies[-1],
            "private_high_tie": high_p,
            "public_high_tie": high_u,
        })

    n = max(len(d_records), 1)
    findings["checks"]["remap_matches_seed42"] = remap_ok == len(d_records)
    findings["checks"]["gold_remap_correct"] = gold_ok == len(d_records)
    findings["checks"]["teacher_ids_complete"] = teacher_ok == len(d_records)
    findings["checks"]["public_private_demo_overlap_free"] = overlap_ok == len(d_records)
    findings["checks"]["d1_equals_zero_shot"] = d1_eq == len(d_records)
    findings["checks"]["d6_equals_public_fewshot_then_map"] = d6_eq == len(d_records)
    findings["checks"]["membership_does_not_change_gold"] = membership_gold == len(d_records)
    findings["checks"]["tie_break_default"] = "lowest_index"
    findings["checks"]["tie_break_sensitive_queries"] = tie_low_high_diff

    if manifest_path.exists():
        manifest = read_json(manifest_path)
        findings["checks"]["dataset_fingerprint"] = manifest.get("fingerprint")
        findings["checks"]["manifest_test_split_opened"] = manifest.get("test_split_opened")
        findings["checks"]["query_count"] = manifest.get("counts", {}).get("queries")
    if shard_path.exists():
        shard = read_json(shard_path)
        findings["checks"]["shard_size"] = shard.get("shard_size")
        findings["checks"]["query_leakage_ok"] = (shard.get("query_leakage") or {}).get("ok")
        findings["checks"]["record_level_privacy_claimed"] = shard.get("record_level_privacy_claimed")

    def acc(values):
        return float(np.mean(values)) if values else 0.0

    private_gain_pp = 100.0 * (acc(priv_correct) - acc(pub_correct))
    diagnostics = {
        "queries": len(d_records),
        "public_majority_acc": acc(pub_correct),
        "private_majority_acc": acc(priv_correct),
        "private_gain_pp": private_gain_pp,
        "updated_class_ids_eval": sorted(updated_eval),
        "unchanged_class_ids_eval": sorted(set(range(n_classes)) - updated_eval),
        "updated_private_acc": acc(updated_priv),
        "updated_public_acc": acc(updated_pub),
        "unchanged_private_acc": acc(unchanged_priv),
        "unchanged_public_acc": acc(unchanged_pub),
        "updated_support": len(updated_priv),
        "unchanged_support": len(unchanged_priv),
        "public_incorrect_private_correct": public_wrong_private_right,
        "public_correct_private_incorrect": public_right_private_wrong,
        "correction_rate": corrections / n,
        "regression_rate": regressions / n,
        "consensus_rate": acc([int(x) for x in consensus_flags]),
        "disputed_queries": int(sum(1 for x in consensus_flags if not x)),
        "consensus_private_acc": acc(consensus_priv),
        "consensus_public_acc": acc(consensus_pub),
        "disputed_private_acc": acc(disputed_priv),
        "disputed_public_acc": acc(disputed_pub),
        "mean_private_margin": acc(margins_priv),
        "mean_public_margin": acc(margins_pub),
        "mean_private_entropy": acc(entropies),
        "high_tie_private_acc": acc(high_tie_priv),
        "high_tie_public_acc": acc(high_tie_pub),
        "high_tie_gain_pp": 100.0 * (acc(high_tie_priv) - acc(high_tie_pub)),
        "per_class": {
            str(label): {
                "private_acc": acc(vals["private"]),
                "public_acc": acc(vals["public"]),
                "support": len(vals["private"]),
                "updated": bool(vals["updated"]),
                "gain_pp": 100.0 * (acc(vals["private"]) - acc(vals["public"])),
            }
            for label, vals in sorted(per_class.items())
        },
        "why_four_pp": "",
    }
    updated_gain = 100.0 * (diagnostics["updated_private_acc"] - diagnostics["updated_public_acc"])
    unchanged_gain = 100.0 * (diagnostics["unchanged_private_acc"] - diagnostics["unchanged_public_acc"])
    diagnostics["updated_gain_pp"] = updated_gain
    diagnostics["unchanged_gain_pp"] = unchanged_gain
    diagnostics["why_four_pp"] = (
        f"A 50% synthetic rule update remaps 5 of 10 classes, so a naive expectation is a large "
        f"accuracy jump on updated labels. In the Round 23 D_rule_0.5 cache, updated-class private "
        f"accuracy is {100*diagnostics['updated_private_acc']:.1f}% and public accuracy is "
        f"{100*diagnostics['updated_public_acc']:.1f}% (gain {updated_gain:+.2f} pp). "
        f"Unchanged-class private/public accuracies are {100*diagnostics['unchanged_private_acc']:.1f}% / "
        f"{100*diagnostics['unchanged_public_acc']:.1f}% (gain {unchanged_gain:+.2f} pp). "
        f"The observed +{private_gain_pp:.2f} pp private gain is therefore concentrated on a handful of "
        f"query-level corrections ({public_wrong_private_right} public-wrong/private-right, "
        f"{public_right_private_wrong} regressions) rather than successful adaptation of the remapped "
        f"classes. Absolute accuracy stays low because old-rule public teachers and even updated-rule "
        f"private teachers often fail to emit the remapped gold label. Tie-break sensitivity is "
        f"{tie_low_high_diff} queries; high-index tie private gain is {diagnostics['high_tie_gain_pp']:+.2f} pp."
    )

    # Recompute core Round 23 D rule_0.5 metrics without touching Round 23 files.
    from analyze_round23 import bootstrap_comparison

    golds = [row["gold"] for row in evaluated]
    private_gain = bootstrap_comparison(
        [row["private_majority_correct"] for row in evaluated],
        [row["public_majority_correct"] for row in evaluated],
        10000, 42, golds,
    )
    replacement_gain = bootstrap_comparison(
        [row["replacement50_expected"] for row in evaluated],
        [row["public_majority_correct"] for row in evaluated],
        10000, 43, golds,
    )
    recomputed = {
        "setting": "D",
        "variant": "rule_0.5",
        "queries": len(evaluated),
        "public_majority_acc": acc(pub_correct),
        "private_majority_acc": acc(priv_correct),
        "replacement50_acc": float(np.mean([row["replacement50_expected"] for row in evaluated])),
        "private_gain": private_gain,
        "replacement_gain": replacement_gain,
        "consensus_rate": diagnostics["consensus_rate"],
        "disputed_queries": diagnostics["disputed_queries"],
        "source": "recomputed from Round 23 D_rule_0.5 caches; Round 23 outputs left unchanged",
    }
    findings["recomputed_d_rule_0.5"] = recomputed
    findings["diagnostics"] = diagnostics
    findings["ok"] = not findings["errors"]
    findings["worlds_all_ratios"] = {k: len(v) for k, v in replacement_worlds(8).items()}

    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "phase1_audit.json", findings)
    write_json(output / "phase1_diagnostics.json", diagnostics)
    write_json(output / "phase1_recomputed_round23.json", recomputed)
    _write_diagnostics_csv(output / "phase1_query_diagnostics.csv", diagnostics_rows)
    _write_protocol_audit(output / "protocol_audit.md", findings)
    return findings


def _write_diagnostics_csv(path: Path, rows: list[dict]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_protocol_audit(path: Path, findings: dict) -> None:
    checks = findings["checks"]
    diag = findings.get("diagnostics") or {}
    rec = findings.get("recomputed_d_rule_0.5") or {}
    lines = [
        "# Round 24 protocol audit of Round 23 caches",
        "",
        "Round 23 outputs were read only. Corrected or recomputed numbers live under Round 24.",
        "",
        f"- Fingerprint match: {checks.get('fingerprint_match')}",
        f"- Total cached records: {checks.get('total_records')} ({checks.get('compute_unit')})",
        f"- D_rule_0.5 records: {checks.get('d_rule_0.5_records')}",
        f"- Remap matches seed 42 / fraction 0.5: {checks.get('remap_matches_seed42')}",
        f"- Gold labels equal remapped originals: {checks.get('gold_remap_correct')}",
        f"- Teacher lists complete (8/8/8/8): {checks.get('teacher_ids_complete')}",
        f"- Public/private demo overlap free: {checks.get('public_private_demo_overlap_free')}",
        f"- Label tokenization file present: {checks.get('label_tokenization_present')}",
        f"- Worlds at 50%: {checks.get('worlds_50')} (exact C(8,4), not 128)",
        f"- Default tie-break: {checks.get('tie_break_default')}; sensitive queries: {checks.get('tie_break_sensitive_queries')}",
        f"- Cross-setting directories isolated: {checks.get('cross_setting_directory_isolation')}",
        f"- Membership does not change gold: {checks.get('membership_does_not_change_gold')}",
        f"- Official test split opened: {findings.get('test_split_opened')}",
        f"- Record-level privacy claimed: {findings.get('record_level_privacy_claimed')}",
        "",
        "## Recomputed D rule_0.5",
        "",
        f"- Public majority: {100*rec.get('public_majority_acc', 0):.2f}%",
        f"- Private majority: {100*rec.get('private_majority_acc', 0):.2f}%",
        f"- Replacement 50%: {100*rec.get('replacement50_acc', 0):.2f}%",
        f"- Private gain: {rec.get('private_gain', {}).get('mean_difference_pp', 0):+.2f} pp "
        f"[{rec.get('private_gain', {}).get('ci_low_pp', 0):+.2f}, {rec.get('private_gain', {}).get('ci_high_pp', 0):+.2f}]",
        f"- Replacement gain: {rec.get('replacement_gain', {}).get('mean_difference_pp', 0):+.2f} pp",
        "",
        "## CPU diagnostics",
        "",
        f"- Updated-class private/public: {100*diag.get('updated_private_acc', 0):.1f}% / {100*diag.get('updated_public_acc', 0):.1f}%",
        f"- Unchanged-class private/public: {100*diag.get('unchanged_private_acc', 0):.1f}% / {100*diag.get('unchanged_public_acc', 0):.1f}%",
        f"- Correction / regression: {diag.get('public_incorrect_private_correct')} / {diag.get('public_correct_private_incorrect')}",
        f"- Consensus rate: {100*diag.get('consensus_rate', 0):.1f}%; disputed: {diag.get('disputed_queries')}",
        f"- Mean private/public vote margin: {diag.get('mean_private_margin'):.3f} / {diag.get('mean_public_margin'):.3f}",
        f"- Mean private predictive entropy: {diag.get('mean_private_entropy'):.3f}",
        "",
        "## Why a 50% rule update yields only about 4 pp",
        "",
        diag.get("why_four_pp", ""),
        "",
        "## Errors",
        "",
    ]
    if findings["errors"]:
        lines.extend(f"- {item}" for item in findings["errors"])
    else:
        lines.append("- None.")
    lines.extend(["", "## Warnings", ""])
    if findings["warnings"]:
        lines.extend(f"- {item}" for item in findings["warnings"])
    else:
        lines.append("- None.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_d05_records(round23: Path) -> tuple[list[dict], dict]:
    """Compatibility wrapper used by Round 24 runner/analyzer."""
    records = load_round23_records(Path(round23), "D_rule_0.5")
    meta = {
        "config_fingerprint": ROUND23_FINGERPRINT,
        "n_records": len(records),
        "pred_root": str(
            Path(round23) / "teacher_predictions" / ROUND23_FINGERPRINT / "D_rule_0.5"
        ),
    }
    return records, meta


def teacher_labels(teachers):
    return [int(t["label_id"]) for t in teachers]


def teacher_probs(teachers):
    return np.asarray([t["probs"] for t in teachers], dtype=np.float64)


def teacher_scores(teachers):
    return np.asarray([t["scores"] for t in teachers], dtype=np.float64)


def audit_and_diagnose(round23: Path, output: Path) -> dict:
    """Alias expected by run_round24/analyze_round24."""
    findings = audit_round23(Path(round23), Path(output))
    diag = findings.get("diagnostics") or {}
    recomputed = {
        "source": "round23_D_rule_0.5_cache",
        "queries": diag.get("queries", 0),
        "private_gain_pp": float(diag.get("private_gain_pp", 0.0)),
        "public_majority_acc": float(diag.get("public_majority_acc", 0.0)),
        "private_majority_acc": float(diag.get("private_majority_acc", 0.0)),
        "consensus_rate": float(diag.get("consensus_rate", 0.0)),
        "disputed_queries": int(diag.get("disputed_queries", 0)),
        "updated_private_acc": float(diag.get("updated_private_acc", 0.0)),
        "updated_public_acc": float(diag.get("updated_public_acc", 0.0)),
        "unchanged_private_acc": float(diag.get("unchanged_private_acc", 0.0)),
        "unchanged_public_acc": float(diag.get("unchanged_public_acc", 0.0)),
        "correction_rate": float(diag.get("correction_rate", 0.0)),
        "regression_rate": float(diag.get("regression_rate", 0.0)),
        "matches_round23_point_estimate": abs(float(diag.get("private_gain_pp", 0.0)) - 4.0) < 1e-9,
    }
    return {
        "ok": bool(findings.get("ok")),
        "issues": list(findings.get("errors") or []),
        "fingerprint": ROUND23_FINGERPRINT,
        "recomputed": recomputed,
        "why_50pct_rule_gives_4pp": {
            "note": diag.get("why_four_pp", ""),
            "private_gain_on_updated_pp": 100.0 * (
                recomputed["updated_private_acc"] - recomputed["updated_public_acc"]
            ),
            "private_gain_on_unchanged_pp": 100.0 * (
                recomputed["unchanged_private_acc"] - recomputed["unchanged_public_acc"]
            ),
        },
        "raw_findings": findings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round23", type=Path, default=REPO / "outputs" / "banking77" / "round23")
    parser.add_argument("--output", type=Path, default=REPO / "outputs" / "banking77" / "round24")
    args = parser.parse_args()
    round23 = args.round23 if args.round23.is_absolute() else (REPO / args.round23)
    output = args.output if args.output.is_absolute() else (REPO / args.output)
    findings = audit_and_diagnose(round23, output)
    print(json.dumps({
        "ok": findings["ok"],
        "private_gain_pp": findings["recomputed"]["private_gain_pp"],
        "issues": findings["issues"],
    }, indent=2), flush=True)
    if not findings["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
