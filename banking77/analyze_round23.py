"""Analyze Round 23 caches and write tables/report (CPU only).

Worlds are never treated as independent queries. For each query the script
first averages utility over the enumerated worlds, then bootstraps queries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aggregation import (  # noqa: E402
    consensus_only,
    consensus_or_fallback,
    full_information_vote,
    majority_vote,
    mean_logits,
    mean_probability,
    prior_mean_vote,
    random_prediction,
    single_teacher,
)
from world_analysis import (  # noqa: E402
    disagreement_partition,
    expected_accuracy,
    world_prediction_summary,
    worlds_for_ratio,
)


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def accuracy(values) -> float:
    values = list(values)
    return float(np.mean(values)) if values else 0.0


def macro_f1(golds, preds, n_classes: int) -> float:
    golds = np.asarray(golds, dtype=int)
    preds = np.asarray(preds, dtype=int)
    scores = []
    for label in range(n_classes):
        tp = np.sum((preds == label) & (golds == label))
        fp = np.sum((preds == label) & (golds != label))
        fn = np.sum((preds != label) & (golds == label))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores)) if scores else 0.0


def balanced_accuracy(golds, preds, n_classes: int) -> float:
    golds = np.asarray(golds, dtype=int)
    preds = np.asarray(preds, dtype=int)
    recalls = []
    for label in range(n_classes):
        mask = golds == label
        if not np.any(mask):
            continue
        recalls.append(float(np.mean(preds[mask] == label)))
    return float(np.mean(recalls)) if recalls else 0.0


def bootstrap_comparison(left, right, repeats, seed, golds=None):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    delta = left - right
    rng = np.random.default_rng(seed)
    if golds is None:
        idx = rng.integers(len(delta), size=(repeats, len(delta)))
        means = delta[idx].mean(axis=1)
    else:
        golds = np.asarray(golds)
        classes = sorted(set(int(x) for x in golds))
        buckets = {label: np.flatnonzero(golds == label) for label in classes}
        means = []
        for _ in range(repeats):
            sampled = []
            for label in classes:
                pool = buckets[label]
                sampled.append(rng.choice(pool, size=len(pool), replace=True))
            take = np.concatenate(sampled)
            means.append(float(delta[take].mean()))
        means = np.asarray(means, dtype=np.float64)
    tol = 1e-12
    p_value = min(
        1.0,
        2 * min(
            (np.count_nonzero(means <= 0) + 1) / (repeats + 1),
            (np.count_nonzero(means >= 0) + 1) / (repeats + 1),
        ),
    )
    return {
        "mean_difference_pp": float(100 * delta.mean()),
        "ci_low_pp": float(100 * np.quantile(means, 0.025)),
        "ci_high_pp": float(100 * np.quantile(means, 0.975)),
        "wins": int(np.count_nonzero(delta > tol)),
        "ties": int(np.count_nonzero(np.abs(delta) <= tol)),
        "losses": int(np.count_nonzero(delta < -tol)),
        "queries": int(len(delta)),
        "bootstrap_p_value": float(p_value),
    }


def mcnemar(y_true, a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    y = np.asarray(y_true)
    both = int(((a == y) & (b == y)).sum())
    only_a = int(((a == y) & (b != y)).sum())
    only_b = int(((a != y) & (b == y)).sum())
    neither = int(((a != y) & (b != y)).sum())
    disc = only_a + only_b
    if disc == 0:
        p = 1.0
    else:
        p = 0.0
        for k in range(disc + 1):
            if abs(k - disc / 2) >= abs(only_a - disc / 2):
                p += math.comb(disc, k) * (0.5 ** disc)
        p = min(1.0, p)
    return {
        "only_left_correct": only_a,
        "only_right_correct": only_b,
        "both_correct": both,
        "neither_correct": neither,
        "p_value": float(p),
    }


def gate_status(gain: dict, threshold_pp: float, require_ci: bool = True) -> str:
    if gain["queries"] == 0:
        return "INCONCLUSIVE"
    mean_ok = gain["mean_difference_pp"] >= threshold_pp if threshold_pp > 0 else gain["mean_difference_pp"] > threshold_pp
    if require_ci and gain["ci_low_pp"] <= 0 <= gain["ci_high_pp"]:
        return "INCONCLUSIVE"
    if mean_ok and (not require_ci or gain["ci_low_pp"] > 0):
        return "PASS"
    return "FAIL"


def load_records(output: Path) -> list[dict]:
    root = output / "teacher_predictions"
    paths = sorted(root.rglob("*.json"))
    records = []
    for path in paths:
        records.append(read_json(path))
    return records


def _teacher_labels(teachers):
    return [int(item["label_id"]) for item in teachers]


def _teacher_probs(teachers):
    return np.asarray([item["probs"] for item in teachers], dtype=np.float64)


def _teacher_scores(teachers):
    return np.asarray([item["scores"] for item in teachers], dtype=np.float64)


def evaluate_record(record: dict, teachers: int, seed: int) -> dict:
    gold = int(record["gold_label"])
    n_classes = len(record["zero_shot"]["scores"])
    pub = _teacher_labels(record["public_teachers"])
    priv = _teacher_labels(record["private_teachers"])
    pub_probs = _teacher_probs(record["public_teachers"])
    priv_probs = _teacher_probs(record["private_teachers"])
    pub_scores = _teacher_scores(record["public_teachers"])
    priv_scores = _teacher_scores(record["private_teachers"])
    pub_maj, pub_meta = majority_vote(pub, n_classes)
    priv_maj, priv_meta = majority_vote(priv, n_classes)
    pub_maj_high, _ = majority_vote(pub, n_classes, tie_break="highest_index")
    priv_maj_high, _ = majority_vote(priv, n_classes, tie_break="highest_index")
    pub_mean, _ = mean_probability(pub_probs)
    priv_mean, _ = mean_probability(priv_probs)
    pub_logit, _ = mean_logits(pub_scores)
    priv_logit, _ = mean_logits(priv_scores)
    worlds = world_prediction_summary(priv, pub, n_classes, gold, pub_maj)
    worlds_high = world_prediction_summary(
        priv, pub, n_classes, gold, pub_maj_high, tie_break="highest_index"
    )
    zero = int(record["zero_shot"]["label_id"])
    public_fs = int(record.get("baselines", {}).get("public_fewshot", {}).get("label_id", pub[0]))
    private_fs = int(record.get("baselines", {}).get("private_fewshot", {}).get("label_id", priv[0]))
    invalid = int(bool(record["zero_shot"].get("invalid_generation")))
    gen_total = 1
    for side in ("public_teachers", "private_teachers"):
        for item in record[side]:
            if item.get("generation"):
                gen_total += 1
                invalid += int(bool(item.get("invalid_generation")))
    full_pred, _ = full_information_vote(priv, pub, n_classes)
    prior_pred, _ = prior_mean_vote(worlds["50"]["predictions"], n_classes)
    consensus_pred, agreed = consensus_only(worlds["50"]["predictions"])
    fallback_pred, _ = consensus_or_fallback(worlds["50"]["predictions"], pub_maj)
    rand = random_prediction(n_classes, seed + int(record.get("query_index", 0)))
    partition = disagreement_partition(
        consensus=bool(worlds["50"]["consensus"]),
        public_correct=bool(pub_maj == gold),
        private_correct=bool(priv_maj == gold),
        replacement_correct_prob=float(worlds["50"]["expected_accuracy"]),
    )
    extra = {}
    baselines = record.get("baselines") or {}
    if "natural_lookup_public_fewshot" in baselines:
        extra["natural_lookup"] = int(baselines["natural_lookup_public_fewshot"]["label_id"])
        extra["natural_lookup_correct"] = int(extra["natural_lookup"] == gold)
    if "C1_limited_public" in baselines:
        extra["C1"] = int(baselines["C1_limited_public"]["label_id"])
        extra["C1_correct"] = int(extra["C1"] == gold)
    d_baselines = record.get("d_baselines") or {}
    if d_baselines:
        extra["D1"] = int(d_baselines["D1_zero_shot_natural"]["label_id"])
        extra["D1_mapped"] = int(record["remap"]["new_from_old"][extra["D1"]]) if record.get("remap") else extra["D1"]
        extra["D1_correct"] = int(extra["D1_mapped"] == gold)
        extra["D5"] = majority_vote(_teacher_labels(d_baselines["D5_public_updated_mapping_oracle"]), n_classes)[0]
        extra["D5_correct"] = int(extra["D5"] == gold)
        extra["D6"] = int(d_baselines["D6_natural_plus_updated_lookup"]["mapped_label_id"])
        extra["D6_correct"] = int(extra["D6"] == gold)
        extra["D7"] = majority_vote(_teacher_labels(d_baselines["D7_updated_public_matched_volume"]), n_classes)[0]
        extra["D7_correct"] = int(extra["D7"] == gold)
    return {
        "setting": record["setting"],
        "variant": record["variant"],
        "query_id": record["query_id"],
        "gold": gold,
        "zero_shot": zero,
        "public_fewshot": public_fs,
        "private_fewshot": private_fs,
        "single_public": int(single_teacher(pub, 0)),
        "single_private": int(single_teacher(priv, 0)),
        "public_majority": pub_maj,
        "private_majority": priv_maj,
        "public_majority_high_tie": pub_maj_high,
        "private_majority_high_tie": priv_maj_high,
        "public_mean_prob": pub_mean,
        "private_mean_prob": priv_mean,
        "public_mean_logit": pub_logit,
        "private_mean_logit": priv_logit,
        "full_information": int(full_pred),
        "prior_mean": int(prior_pred),
        "consensus_only": consensus_pred,
        "consensus_fallback": int(fallback_pred),
        "random": rand,
        "zero_correct": int(zero == gold),
        "public_fewshot_correct": int(public_fs == gold),
        "private_fewshot_correct": int(private_fs == gold),
        "single_public_correct": int(single_teacher(pub, 0) == gold),
        "single_private_correct": int(single_teacher(priv, 0) == gold),
        "public_majority_correct": int(pub_maj == gold),
        "private_majority_correct": int(priv_maj == gold),
        "public_mean_correct": int(pub_mean == gold),
        "private_mean_correct": int(priv_mean == gold),
        "public_logit_correct": int(pub_logit == gold),
        "private_logit_correct": int(priv_logit == gold),
        "full_information_correct": int(full_pred == gold),
        "prior_mean_correct": int(prior_pred == gold),
        "consensus_fallback_correct": int(fallback_pred == gold),
        "consensus_only_correct": int(consensus_pred == gold) if consensus_pred is not None else 0,
        "random_correct": int(rand == gold),
        "invalid_count": invalid,
        "generation_count": gen_total,
        "public_support": pub_meta["support"],
        "private_support": priv_meta["support"],
        "public_margin": pub_meta["margin"],
        "private_margin": priv_meta["margin"],
        "ratios": worlds,
        "ratios_high_tie": worlds_high,
        "disputed_50": (not worlds["50"]["consensus"]),
        "replacement50_expected": worlds["50"]["expected_accuracy"],
        "replacement50_expected_high_tie": worlds_high["50"]["expected_accuracy"],
        "partition": partition,
        "n_classes": n_classes,
        **extra,
    }


def run_analysis(output: Path, bootstrap_n: int = 10000, seed: int = 42) -> dict:
    started = time.perf_counter()
    output = Path(output)
    config = read_json(output / "config.json")
    teachers = int(config["teachers"])
    n_classes = int(config["n_classes"])
    records = load_records(output)
    if not records:
        raise FileNotFoundError("No teacher prediction caches found.")
    evaluated = [evaluate_record(record, teachers, seed) for record in records]

    grouped = defaultdict(list)
    for row in evaluated:
        grouped[(row["setting"], row["variant"])].append(row)

    main_rows = []
    disagreement_rows = []
    replacement_rows = []
    statistical = []
    confusion = []
    per_class = []
    setting_summaries = {}

    for (setting, variant), rows in sorted(grouped.items()):
        golds = [r["gold"] for r in rows]
        private_gain = bootstrap_comparison(
            [r["private_majority_correct"] for r in rows],
            [r["public_majority_correct"] for r in rows],
            bootstrap_n, seed, golds,
        )
        replacement_gain = bootstrap_comparison(
            [r["replacement50_expected"] for r in rows],
            [r["public_majority_correct"] for r in rows],
            bootstrap_n, seed + 1, golds,
        )
        disputed = [r for r in rows if r["disputed_50"]]
        if disputed:
            disputed_gain = bootstrap_comparison(
                [r["replacement50_expected"] for r in disputed],
                [r["consensus_fallback_correct"] for r in disputed],
                bootstrap_n, seed + 2, [r["gold"] for r in disputed],
            )
        else:
            disputed_gain = {
                "mean_difference_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0,
                "wins": 0, "ties": 0, "losses": 0, "queries": 0, "bootstrap_p_value": 1.0,
            }
        tie_gain = bootstrap_comparison(
            [r["replacement50_expected_high_tie"] for r in rows],
            [r["public_majority_high_tie"] == r["gold"] for r in rows],
            bootstrap_n, seed + 3, golds,
        )
        consensus_rate = float(np.mean([not r["disputed_50"] for r in rows]))
        g1 = gate_status(private_gain, 3.0)
        g2 = gate_status(replacement_gain, 0.0)
        g3 = "PASS" if (consensus_rate < 0.95 and len(disputed) >= max(5, len(rows) // 20)) else (
            "INCONCLUSIVE" if len(rows) < 30 else "FAIL"
        )
        g4 = gate_status(disputed_gain, 0.0)
        confound_notes = []
        g5 = "PASS"
        if setting == "C" and rows and "C1_correct" in rows[0]:
            c3_c2 = bootstrap_comparison(
                [r["private_majority_correct"] for r in rows],
                [r["public_majority_correct"] for r in rows],
                bootstrap_n, seed + 4, golds,
            )
            extra_public = bootstrap_comparison(
                [r["public_majority_correct"] for r in rows],
                [r["C1_correct"] for r in rows],
                bootstrap_n, seed + 5, golds,
            )
            confound_notes.append({"C3_minus_C2": c3_c2, "C2_minus_C1": extra_public})
            if extra_public["mean_difference_pp"] > 0 and c3_c2["ci_low_pp"] <= 0:
                g5 = "INCONCLUSIVE"
        if setting == "D" and rows and "D7_correct" in rows[0]:
            d3_d7 = bootstrap_comparison(
                [r["private_majority_correct"] for r in rows],
                [r["D7_correct"] for r in rows],
                bootstrap_n, seed + 6, golds,
            )
            confound_notes.append({"D3_minus_D7": d3_d7})
            if d3_d7["ci_low_pp"] <= 0:
                g5 = "INCONCLUSIVE" if d3_d7["ci_high_pp"] >= 0 else "FAIL"
        if (tie_gain["mean_difference_pp"] > 0) != (replacement_gain["mean_difference_pp"] > 0):
            g5 = "FAIL"
            confound_notes.append({"tie_break_changed_sign": True})
        if setting == "B" and rows and "natural_lookup_correct" in rows[0]:
            lookup_gain = bootstrap_comparison(
                [r["private_majority_correct"] for r in rows],
                [r["natural_lookup_correct"] for r in rows],
                bootstrap_n, seed + 7, golds,
            )
            confound_notes.append({"opaque_private_minus_natural_lookup": lookup_gain})

        def acc(field):
            return accuracy(r[field] for r in rows)

        summary = {
            "setting": setting,
            "variant": variant,
            "queries": len(rows),
            "zero_shot_acc": acc("zero_correct"),
            "public_fewshot_acc": acc("public_fewshot_correct"),
            "private_fewshot_acc": acc("private_fewshot_correct"),
            "public_majority_acc": acc("public_majority_correct"),
            "private_majority_acc": acc("private_majority_correct"),
            "public_mean_prob_acc": acc("public_mean_correct"),
            "private_mean_prob_acc": acc("private_mean_correct"),
            "replacement50_acc": float(np.mean([r["replacement50_expected"] for r in rows])),
            "consensus_fallback_acc": acc("consensus_fallback_correct"),
            "full_information_acc": acc("full_information_correct"),
            "macro_f1_private": macro_f1(golds, [r["private_majority"] for r in rows], n_classes),
            "balanced_accuracy_private": balanced_accuracy(golds, [r["private_majority"] for r in rows], n_classes),
            "consensus_rate": consensus_rate,
            "disputed_queries": len(disputed),
            "invalid_rate": float(sum(r["invalid_count"] for r in rows) / max(1, sum(r["generation_count"] for r in rows))),
            "private_gain": private_gain,
            "replacement_gain": replacement_gain,
            "disputed_gain": disputed_gain,
            "tie_break_replacement_gain": tie_gain,
            "gates": {
                "G1_private_utility": g1,
                "G2_replacement_utility": g2,
                "G3_world_disagreement": g3,
                "G4_mechanism_headroom": g4,
                "G5_confounding_control": g5,
            },
            "confound_notes": confound_notes,
            "mcnemar_private_vs_public": mcnemar(
                golds,
                [r["private_majority"] for r in rows],
                [r["public_majority"] for r in rows],
            ),
            "worlds_50": len(worlds_for_ratio(teachers, teachers // 2)),
        }
        setting_summaries[f"{setting}:{variant}"] = summary
        main_rows.append({
            "setting": setting,
            "variant": variant,
            "zero_shot_acc": summary["zero_shot_acc"],
            "public_fewshot_acc": summary["public_fewshot_acc"],
            "public_majority_acc": summary["public_majority_acc"],
            "private_majority_acc": summary["private_majority_acc"],
            "replacement50_acc": summary["replacement50_acc"],
            "private_gain_pp": private_gain["mean_difference_pp"],
            "private_gain_ci": f"[{private_gain['ci_low_pp']:+.2f}, {private_gain['ci_high_pp']:+.2f}]",
            "replacement_gain_pp": replacement_gain["mean_difference_pp"],
            "consensus_rate": consensus_rate,
            "disputed_queries": len(disputed),
            "macro_f1_private": summary["macro_f1_private"],
            "invalid_rate": summary["invalid_rate"],
            "G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5,
        })
        statistical.extend([
            {"setting": setting, "variant": variant, "comparison": "private_vs_public", **private_gain,
             "mcnemar_p": summary["mcnemar_private_vs_public"]["p_value"]},
            {"setting": setting, "variant": variant, "comparison": "replacement50_vs_public", **replacement_gain},
            {"setting": setting, "variant": variant, "comparison": "disputed_replacement_vs_fallback", **disputed_gain},
            {"setting": setting, "variant": variant, "comparison": "replacement50_vs_public_high_tie", **tie_gain},
        ])
        for ratio in ("0", "25", "50", "75", "100"):
            replacement_rows.append({
                "setting": setting,
                "variant": variant,
                "private_ratio": int(ratio),
                "accuracy": float(np.mean([r["ratios"][ratio]["expected_accuracy"] for r in rows])),
                "consensus_rate": float(np.mean([r["ratios"][ratio]["consensus"] for r in rows])),
                "mean_entropy": float(np.mean([r["ratios"][ratio]["entropy"] for r in rows])),
                "mean_margin": float(np.mean([r["ratios"][ratio]["mean_vote_margin"] for r in rows])),
                "worlds": rows[0]["ratios"][ratio]["worlds"],
            })
        by_label = defaultdict(list)
        matrix = np.zeros((n_classes, n_classes), dtype=int)
        for row in rows:
            disagreement_rows.append({
                "setting": setting,
                "variant": variant,
                "query_id": row["query_id"],
                "partition": row["partition"],
                "disputed_50": row["disputed_50"],
                "public_correct": row["public_majority_correct"],
                "private_correct": row["private_majority_correct"],
                "replacement50_expected": row["replacement50_expected"],
                "consensus_fallback_correct": row["consensus_fallback_correct"],
                "entropy_50": row["ratios"]["50"]["entropy"],
                "distinct_50": row["ratios"]["50"]["distinct_predictions"],
                "private_margin": row["private_margin"],
                "public_margin": row["public_margin"],
            })
            by_label[row["gold"]].append(row)
            matrix[row["gold"], row["private_majority"]] += 1
        for label, items in sorted(by_label.items()):
            per_class.append({
                "setting": setting,
                "variant": variant,
                "label": label,
                "private_majority_acc": accuracy(item["private_majority_correct"] for item in items),
                "public_majority_acc": accuracy(item["public_majority_correct"] for item in items),
                "support": len(items),
            })
        for i in range(n_classes):
            for j in range(n_classes):
                confusion.append({
                    "setting": setting, "variant": variant,
                    "true": i, "pred": j, "count": int(matrix[i, j]),
                })

    write_csv(output / "main_results.csv", main_rows)
    write_csv(output / "statistical_comparison.csv", statistical)
    write_csv(output / "replacement_world_results.csv", replacement_rows)
    write_csv(output / "disagreement_analysis.csv", disagreement_rows)
    write_csv(output / "confusion_matrix.csv", confusion)
    write_csv(output / "per_class_results.csv", per_class)

    lines = [
        "| Setting | Variant | Zero-shot | Public MV | Private MV | Repl 50% | Priv Gain pp | Repl Gain pp | Consensus | G1 | G2 | G3 | G4 | G5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for row in main_rows:
        lines.append(
            f"| {row['setting']} | {row['variant']} | {100*row['zero_shot_acc']:.1f} | "
            f"{100*row['public_majority_acc']:.1f} | {100*row['private_majority_acc']:.1f} | "
            f"{100*row['replacement50_acc']:.1f} | {row['private_gain_pp']:+.2f} | "
            f"{row['replacement_gain_pp']:+.2f} | {100*row['consensus_rate']:.1f} | "
            f"{row['G1']} | {row['G2']} | {row['G3']} | {row['G4']} | {row['G5']} |"
        )
    table = "\n".join(lines) + "\n"
    (output / "table.md").write_text(table, encoding="utf-8")

    cost_path = output / "compute_cost.json"
    cost = read_json(cost_path) if cost_path.exists() else {}
    cost["analysis_seconds"] = time.perf_counter() - started
    cost["llama_generation_performed_by_analysis"] = False
    cost["worlds_evaluated_on_cpu"] = True
    write_json(cost_path, cost)

    summary = {
        "round": 23,
        "pilot": config.get("pilot", True),
        "n_classes": n_classes,
        "queries_cached": len({r["query_id"] for r in records}),
        "records": len(records),
        "settings": setting_summaries,
        "primary_aggregation": "majority_voting",
        "bootstrap": {"samples": bootstrap_n, "unit": "query_after_world_expectation", "stratified_by_class": True},
        "pac_dp": False,
        "test_split_opened": False,
        "worlds_50": len(worlds_for_ratio(teachers, teachers // 2)),
        "note_setting_d": "Setting D is a synthetic controlled business-rule adaptation experiment.",
    }
    write_json(output / "summary.json", summary)
    write_report(summary, output, table, config)
    print(table, flush=True)
    return summary


def write_report(summary: dict, output: Path, table: str, config: dict) -> None:
    output = Path(output).resolve()
    official_dir = (REPO / "outputs" / "banking77" / "round23").resolve()
    # Only the full pilot directory may overwrite the Chinese experiment report.
    if output != official_dir and not config.get("force_report"):
        return
    report = REPO / "实验总结" / "23-BANKING77私有示范与分类效用验证.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 第 23 轮：BANKING77 私有示范与分类效用验证",
        "",
        "## 结论",
        "",
        "本轮是 BANKING77 意图分类的无噪声实验。默认是固定种子抽出的 10 类 pilot，不是按模型表现挑选的类别。完整 77 类接口保留。不运行 PAC/DP，不打开官方 test split。开发查询只来自 train 的分层划分。",
        "",
        "主聚合预先固定为 Majority Voting。8 个 teacher、50% 私有时精确枚举全部 C(8,4)=70 个平衡世界，不通过重复采样伪造 128 个世界。每个 query 先对世界求期望效用，再做 query 级 bootstrap。",
        "",
        "```",
        table.strip(),
        "```",
        "",
        f"缓存与结果目录：`{output}`",
        "",
        f"Pilot={summary['pilot']}，类别数={summary['n_classes']}，缓存 query 数={summary['queries_cached']}，50% 世界数={summary['worlds_50']}。",
        "当前若来自 smoke 目录，数字只用于通路检查，不能当作完整 pilot 结论。" if config.get("smoke") else "以下数字来自当前输出目录的完整缓存分析。",
        "",
        "## 关卡",
        "",
    ]
    any_pass = False
    for key, value in summary["settings"].items():
        g = value["gates"]
        if g["G1_private_utility"] == "PASS":
            any_pass = True
        lines.append(
            f"- **{key}**: G1={g['G1_private_utility']}, G2={g['G2_replacement_utility']}, "
            f"G3={g['G3_world_disagreement']}, G4={g['G4_mechanism_headroom']}, "
            f"G5={g['G5_confounding_control']}; "
            f"private gain {value['private_gain']['mean_difference_pp']:+.2f} pp "
            f"[{value['private_gain']['ci_low_pp']:+.2f}, {value['private_gain']['ci_high_pp']:+.2f}]; "
            f"replacement gain {value['replacement_gain']['mean_difference_pp']:+.2f} pp; "
            f"consensus {100*value['consensus_rate']:.1f}%; "
            f"disputed {value['disputed_queries']}"
        )
    lines.extend([
        "",
        "## 阅读说明",
        "",
        "- Setting A 是同分布、互斥 public/private 的 natural-label 对照。",
        "- Setting B 使用公开的 opaque CODE 映射；natural-label + lookup 是强基线。",
        "- Setting C 比较有限公开示范、追加公开示范和追加私有示范。数据量增加本身不等于隐私机制贡献。",
        "- Setting D 是 synthetic controlled business-rule adaptation。人为 mapping 优势不能写成真实数据里自然存在的隐私收益。Membership world 不改变 query gold。",
        "- Prior-mean 和 full-information 只作诊断，不是 public-only 基线。",
        "- 保护单位是 teacher shard membership，不声称 record-level privacy。",
        "- Pilot 统计功效不足时标记为 INCONCLUSIVE，不能把跨零区间直接解释为无效。",
        "",
        "## 是否进入 Select-first PAC",
        "",
    ])
    if any_pass:
        lines.append("至少一组 G1 通过筛查阈值。仍需看 G2–G5，以及 disputed queries 上是否真有超出 consensus+public fallback 的收益。本轮不自动运行 PAC/DP。")
    else:
        lines.append("当前缓存没有稳定通过 G1。若区间跨零，结论是 inconclusive；若区间整体为负，则如实报告 negative result。在 matched-public 无噪声关卡通过之前，不进入 PAC/DP。")
    lines.extend([
        "",
        "## 复现",
        "",
        "```bash",
        "/home/sleep/miniforge3/envs/tianyu/bin/python -m unittest tests.test_round23_banking77 tests.test_round23_worlds",
        "bash banking77/run_round23.sh --smoke",
        "```",
        "",
        f"配置摘要：queries={config.get('queries')}, teachers={config.get('teachers')}, seed={config.get('seed')}, model=`{config.get('model')}`。",
        "",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = REPO / "实验总结" / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "23-BANKING77" not in text:
        insert = (
            "| 23 | BANKING77 上固定 shard 私有示范是否超过 matched public，"
            "以及 50% replacement-world 是否保留收益 | BANKING77 train 开发划分；10-class pilot；"
            "Llama-3.1-8B-Instruct | [23-BANKING77私有示范与分类效用验证](23-BANKING77私有示范与分类效用验证.md) |"
        )
        parts = text.splitlines()
        out = []
        done = False
        for line in parts:
            out.append(line)
            if (not done) and line.startswith("| 22 |"):
                out.append(insert)
                done = True
        if not done:
            out.append(insert)
        readme.write_text("\n".join(out) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else (REPO / args.output)
    run_analysis(output, bootstrap_n=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
