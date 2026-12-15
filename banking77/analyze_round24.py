"""Analyze Round 24 outputs: matched controls, seeds, mechanism headroom, report."""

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
    consensus_or_fallback,
    majority_vote,
    mean_logits,
    mean_probability,
    prior_mean_vote,
)
from audit_round23_cache import audit_and_diagnose, load_d05_records, teacher_labels, teacher_probs, teacher_scores  # noqa: E402
from world_analysis import world_prediction_summary, worlds_for_ratio  # noqa: E402


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_json(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path = Path(path)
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


def bootstrap_comparison(left, right, repeats=10000, seed=42, golds=None):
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
            sampled = [rng.choice(buckets[label], size=len(buckets[label]), replace=True) for label in classes]
            take = np.concatenate(sampled)
            means.append(float(delta[take].mean()))
        means = np.asarray(means, dtype=np.float64)
    p_value = min(
        1.0,
        2 * min(
            (np.count_nonzero(means <= 0) + 1) / (repeats + 1),
            (np.count_nonzero(means >= 0) + 1) / (repeats + 1),
        ),
    )
    return {
        "mean_difference_pp": float(100 * delta.mean()) if len(delta) else 0.0,
        "ci_low_pp": float(100 * np.quantile(means, 0.025)) if len(means) else 0.0,
        "ci_high_pp": float(100 * np.quantile(means, 0.975)) if len(means) else 0.0,
        "wins": int(np.count_nonzero(delta > 1e-12)),
        "ties": int(np.count_nonzero(np.abs(delta) <= 1e-12)),
        "losses": int(np.count_nonzero(delta < -1e-12)),
        "queries": int(len(delta)),
        "bootstrap_p_value": float(p_value),
    }


def holm_correct(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        factor = m - rank
        val = min(1.0, factor * p_values[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def confidence_weighted_vote(probs: np.ndarray) -> int:
    # Weight each teacher by max-prob confidence.
    conf = probs.max(axis=1, keepdims=True)
    weighted = (probs * conf).sum(axis=0)
    return int(np.argmax(weighted))


def evaluate_setting_d_records(records: list[dict], tag: str, bootstrap_n: int, seed: int) -> dict:
    if not records:
        return {"tag": tag, "queries": 0}
    n_classes = len(records[0]["zero_shot"]["scores"])
    teachers = len(records[0]["public_teachers"])
    remap = records[0].get("remap") or {}
    changed_old = set(int(x) for x in remap.get("changed_old_ids", []))
    rows = []
    for r in records:
        gold = int(r["gold_label"])
        pub = teacher_labels(r["public_teachers"])
        priv = teacher_labels(r["private_teachers"])
        pub_maj, _ = majority_vote(pub, n_classes)
        priv_maj, _ = majority_vote(priv, n_classes)
        worlds = world_prediction_summary(priv, pub, n_classes, gold, pub_maj)
        fallback, _ = consensus_or_fallback(worlds["50"]["predictions"], pub_maj)
        prior, _ = prior_mean_vote(worlds["50"]["predictions"], n_classes)
        mean_p, _ = mean_probability(teacher_probs(r["private_teachers"]))
        mean_l, _ = mean_logits(teacher_scores(r["private_teachers"]))
        conf_w = confidence_weighted_vote(teacher_probs(r["private_teachers"]))
        d_baselines = r.get("d_baselines") or {}
        m4 = None
        m7 = None
        m1 = None
        m3 = None
        m8 = None
        if "D7_updated_public_matched_volume" in d_baselines:
            m4, _ = majority_vote(teacher_labels(d_baselines["D7_updated_public_matched_volume"]), n_classes)
        if "D6_natural_plus_updated_lookup" in d_baselines:
            m7 = int(d_baselines["D6_natural_plus_updated_lookup"]["mapped_label_id"])
        if "D1_zero_shot_natural" in d_baselines and remap:
            m1 = int(remap["new_from_old"][int(d_baselines["D1_zero_shot_natural"]["label_id"])])
        if r.get("m3_public_extra"):
            m3, _ = majority_vote(teacher_labels(r["m3_public_extra"]), n_classes)
        if r.get("m8_mapping_instruction"):
            m8 = int(r["m8_mapping_instruction"]["label_id"])
            if remap and r["m8_mapping_instruction"].get("needs_map"):
                m8 = int(remap["new_from_old"][m8])
        updated = int(r.get("gold_label_original", gold)) in changed_old
        rows.append({
            "query_id": r["query_id"],
            "gold": gold,
            "updated": updated,
            "M1": m1,
            "M2": pub_maj,
            "M3": m3,
            "M4": m4,
            "M5": priv_maj,
            "M6": worlds["50"]["expected_accuracy"],
            "M7": m7,
            "M8": m8,
            "M9": fallback,
            "M10": prior,
            "mean_prob": mean_p,
            "mean_logit": mean_l,
            "conf_weighted": conf_w,
            "M1_c": int(m1 == gold) if m1 is not None else None,
            "M2_c": int(pub_maj == gold),
            "M3_c": int(m3 == gold) if m3 is not None else None,
            "M4_c": int(m4 == gold) if m4 is not None else None,
            "M5_c": int(priv_maj == gold),
            "M6_e": float(worlds["50"]["expected_accuracy"]),
            "M7_c": int(m7 == gold) if m7 is not None else None,
            "M8_c": int(m8 == gold) if m8 is not None else None,
            "M9_c": int(fallback == gold),
            "M10_c": int(prior == gold),
            "mean_prob_c": int(mean_p == gold),
            "mean_logit_c": int(mean_l == gold),
            "conf_weighted_c": int(conf_w == gold),
            "consensus": int(worlds["50"]["consensus"]),
            "disputed": int(not worlds["50"]["consensus"]),
            "entropy": worlds["50"]["entropy"],
            "worlds": {k: v["expected_accuracy"] for k, v in worlds.items()},
        })

    golds = [r["gold"] for r in rows]

    def field(name):
        return [r[name] for r in rows if r[name] is not None]

    def paired(a, b):
        left, right, g = [], [], []
        for r in rows:
            if r[a] is None or r[b] is None:
                continue
            left.append(r[a])
            right.append(r[b])
            g.append(r["gold"])
        return bootstrap_comparison(left, right, bootstrap_n, seed, g if g else None)

    comps = {
        "M5_minus_M2": paired("M5_c", "M2_c"),
        "M5_minus_M4": paired("M5_c", "M4_c") if any(r["M4_c"] is not None for r in rows) else None,
        "M5_minus_M3": paired("M5_c", "M3_c") if any(r["M3_c"] is not None for r in rows) else None,
        "M6_minus_M2": paired("M6_e", "M2_c"),
        "M6_minus_M9": paired("M6_e", "M9_c"),
        "M7_minus_M5": paired("M7_c", "M5_c") if any(r["M7_c"] is not None for r in rows) else None,
    }
    pvals = []
    keys = []
    for key, val in comps.items():
        if val is not None:
            keys.append(key)
            pvals.append(val["bootstrap_p_value"])
    adjusted = holm_correct(pvals) if pvals else []
    for key, adj in zip(keys, adjusted):
        comps[key]["holm_p"] = float(adj)

    disputed = [r for r in rows if r["disputed"]]
    consensus = [r for r in rows if r["consensus"]]
    updated = [r for r in rows if r["updated"]]
    unchanged = [r for r in rows if not r["updated"]]

    def mean_c(subset, key):
        vals = [r[key] for r in subset if r[key] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    mechanism = []
    for ratio in ("0", "25", "50", "75", "100"):
        mechanism.append({
            "tag": tag,
            "private_ratio": int(ratio),
            "accuracy": float(np.mean([r["worlds"][ratio] for r in rows])),
            "worlds": len(worlds_for_ratio(teachers, int(round(teachers * int(ratio) / 100)))),
        })

    summary = {
        "tag": tag,
        "queries": len(rows),
        "teachers": teachers,
        "worlds_50": len(worlds_for_ratio(teachers, teachers // 2)),
        "accuracy": {
            "M1": mean_c(rows, "M1_c"),
            "M2": mean_c(rows, "M2_c"),
            "M3": mean_c(rows, "M3_c"),
            "M4": mean_c(rows, "M4_c"),
            "M5": mean_c(rows, "M5_c"),
            "M6": mean_c(rows, "M6_e"),
            "M7": mean_c(rows, "M7_c"),
            "M8": mean_c(rows, "M8_c"),
            "M9": mean_c(rows, "M9_c"),
            "M10": mean_c(rows, "M10_c"),
            "mean_prob": mean_c(rows, "mean_prob_c"),
            "mean_logit": mean_c(rows, "mean_logit_c"),
            "conf_weighted": mean_c(rows, "conf_weighted_c"),
        },
        "comparisons": {k: v for k, v in comps.items() if v is not None},
        "consensus_rate": mean_c(rows, "consensus"),
        "disputed_queries": len(disputed),
        "updated_M5": mean_c(updated, "M5_c"),
        "updated_M2": mean_c(updated, "M2_c"),
        "unchanged_M5": mean_c(unchanged, "M5_c"),
        "unchanged_M2": mean_c(unchanged, "M2_c"),
        "disputed_M6": mean_c(disputed, "M6_e"),
        "disputed_M9": mean_c(disputed, "M9_c"),
        "consensus_M6": mean_c(consensus, "M6_e"),
        "mechanism": mechanism,
        "gates": gate_pack(comps),
    }
    return {"summary": summary, "rows": rows, "mechanism": mechanism}


def gate_pack(comps: dict) -> dict:
    def status(comp, thr=0.0, require_ci=True):
        if comp is None or comp["queries"] == 0:
            return "INCONCLUSIVE"
        mean_ok = comp["mean_difference_pp"] > thr if thr == 0 else comp["mean_difference_pp"] >= thr
        if require_ci and comp["ci_low_pp"] <= 0 <= comp["ci_high_pp"]:
            return "INCONCLUSIVE"
        if mean_ok and (not require_ci or comp["ci_low_pp"] > 0):
            return "PASS"
        return "FAIL"

    g1 = status(comps.get("M5_minus_M2"), thr=3.0)
    g2 = status(comps.get("M6_minus_M2"), thr=0.0)
    g4 = status(comps.get("M6_minus_M9"), thr=0.0)
    # G5: private should not be explained away by matched public updated (M4) or mapping oracle (M7)
    g5 = "PASS"
    m5m4 = comps.get("M5_minus_M4")
    m7m5 = comps.get("M7_minus_M5")
    if m5m4 and m5m4["ci_high_pp"] < 0:
        g5 = "FAIL"
    elif m5m4 and m5m4["ci_low_pp"] <= 0:
        g5 = "INCONCLUSIVE"
    if m7m5 and m7m5["mean_difference_pp"] > 0 and m7m5["ci_low_pp"] > 0:
        # Mapping oracle strictly beats private demos → rule secrecy confound
        g5 = "INCONCLUSIVE" if g5 == "PASS" else g5
    return {
        "G1_private_vs_public_old": g1,
        "G2_replacement_vs_public_old": g2,
        "G4_mechanism_headroom": g4,
        "G5_confounding_vs_M4_M7": g5,
    }


def try_figures(output: Path, summaries: list[dict], mechanism_rows: list[dict]) -> list[str]:
    notes = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        notes.append(f"matplotlib unavailable: {exc}")
        return notes
    fig_dir = output / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1 private vs public
    labels = [s["tag"] for s in summaries]
    m2 = [s["accuracy"]["M2"] * 100 for s in summaries]
    m5 = [s["accuracy"]["M5"] * 100 for s in summaries]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, m2, 0.4, label="M2 public old")
    ax.bar(x + 0.2, m5, 0.4, label="M5 private updated")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Accuracy %")
    ax.legend()
    ax.set_title("Private vs Public Accuracy")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_private_vs_public.png")
    plt.close(fig)

    # 2 updated vs unchanged
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [s.get("updated_M5", float("nan")) * 100 for s in summaries], 0.4, label="updated M5")
    ax.bar(x + 0.2, [s.get("unchanged_M5", float("nan")) * 100 for s in summaries], 0.4, label="unchanged M5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend()
    ax.set_title("Updated vs Unchanged Classes (Private Acc)")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_updated_vs_unchanged.png")
    plt.close(fig)

    # 3 replacement vs ratio
    fig, ax = plt.subplots(figsize=(7, 4))
    by_tag = defaultdict(list)
    for row in mechanism_rows:
        by_tag[row["tag"]].append(row)
    for tag, items in by_tag.items():
        items = sorted(items, key=lambda r: r["private_ratio"])
        ax.plot([r["private_ratio"] for r in items], [100 * r["accuracy"] for r in items], marker="o", label=tag)
    ax.set_xlabel("Private teacher %")
    ax.set_ylabel("Expected accuracy %")
    ax.set_title("Replacement Utility vs Private Ratio")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_replacement_vs_ratio.png")
    plt.close(fig)

    # 4 consensus vs disputed
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [s.get("consensus_M6", float("nan")) * 100 for s in summaries], 0.4, label="consensus M6")
    ax.bar(x + 0.2, [s.get("disputed_M6", float("nan")) * 100 for s in summaries], 0.4, label="disputed M6")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend()
    ax.set_title("Consensus vs Disputed Utility")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_consensus_vs_disputed.png")
    plt.close(fig)

    # 5 seeds
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(labels, [s["accuracy"]["M5"] * 100 for s in summaries], marker="o", label="M5")
    ax.plot(labels, [s["accuracy"]["M2"] * 100 for s in summaries], marker="s", label="M2")
    ax.plot(labels, [s["accuracy"]["M6"] * 100 for s in summaries], marker="^", label="M6")
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.legend()
    ax.set_title("Accuracy Across Seeds / Caches")
    fig.tight_layout()
    fig.savefig(fig_dir / "05_accuracy_across_seeds.png")
    plt.close(fig)

    # 6 mechanism headroom
    fig, ax = plt.subplots(figsize=(8, 4))
    head = [s["comparisons"].get("M6_minus_M9", {}).get("mean_difference_pp", 0.0) for s in summaries]
    ax.bar(labels, head)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("M6-M9 pp")
    ax.set_title("Mechanism Headroom (Disputed-aware replacement vs fallback)")
    fig.tight_layout()
    fig.savefig(fig_dir / "06_mechanism_headroom.png")
    plt.close(fig)
    notes.append("figures_written")
    return notes


def write_report(output: Path, summary: dict, table: str, config: dict) -> None:
    output = Path(output).resolve()
    official = (REPO / "outputs" / "banking77" / "round24").resolve()
    if output != official and not config.get("force_report"):
        return
    report = REPO / "实验总结" / "24-私有规则更新与独立验证.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 第 24 轮：私有规则更新与独立验证",
        "",
        "## 结论",
        "",
        "本轮验证 Round 23 Setting D `rule_0.5` 的正向结果是否可靠，并做 matched controls 与独立 seed 复核。",
        "不运行 PAC/DP，不重跑 A/B/C，不扩展到 77 类。Setting D 仍是 synthetic controlled business-rule adaptation。",
        "Membership privacy 与 rule secrecy 严格区分。",
        "",
        "```",
        table.strip(),
        "```",
        "",
        f"输出目录：`{output}`",
        f"独立 seed 完成数：{summary.get('independent_seeds_completed', 0)}；"
        f"未完成任务见 `remaining_tasks.json`。",
        "",
        "## 关卡与对照",
        "",
    ]
    for item in summary.get("settings", []):
        g = item.get("gates", {})
        c = item.get("comparisons", {})
        pg = c.get("M5_minus_M2", {})
        lines.append(
            f"- **{item['tag']}**: G1={g.get('G1_private_vs_public_old')}, "
            f"G2={g.get('G2_replacement_vs_public_old')}, "
            f"G4={g.get('G4_mechanism_headroom')}, "
            f"G5={g.get('G5_confounding_vs_M4_M7')}; "
            f"M5-M2 {pg.get('mean_difference_pp', float('nan')):+.2f} pp "
            f"[{pg.get('ci_low_pp', float('nan')):+.2f}, {pg.get('ci_high_pp', float('nan')):+.2f}]"
        )
    lines.extend([
        "",
        "## 阅读说明",
        "",
        "- Phase 1 复用 Round 23 的 100 条 D_rule_0.5 缓存，禁止覆盖历史结果。",
        "- M4 是 matched-volume 的 public updated-rule；M5 不要求必须超过 M4。",
        "- M7 是 natural prediction + true mapping lookup，不得用 gold 造预测。",
        "- 50% 世界精确枚举 C(8,4)=70。",
        "- Pilot 功效不足时标记 INCONCLUSIVE。",
        "",
        "## 是否进入 Select-first PAC",
        "",
        summary.get("pac_recommendation", "见 summary.json。"),
        "",
    ])
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = REPO / "实验总结" / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "24-私有规则更新" not in text:
        insert = (
            "| 24 | 验证 Setting D rule_0.5 私有收益：matched controls、"
            "独立 seed、机制空间 | BANKING77 10-class D；Llama-3.1-8B-Instruct | "
            "[24-私有规则更新与独立验证](24-私有规则更新与独立验证.md) |"
        )
        parts = text.splitlines()
        out = []
        done = False
        for line in parts:
            out.append(line)
            if (not done) and line.startswith("| 23 |"):
                out.append(insert)
                done = True
        if not done:
            out.append(insert)
        readme.write_text("\n".join(out) + "\n", encoding="utf-8")


def run_analysis(output: Path, bootstrap_n: int = 10000, seed: int = 42) -> dict:
    started = time.perf_counter()
    output = Path(output)
    config = read_json(output / "config.json") if (output / "config.json").exists() else {}
    round23 = Path(config.get("round23_output", REPO / "outputs/banking77/round23"))
    if not round23.is_absolute():
        round23 = REPO / round23

    # Ensure Phase1 artifacts exist
    audit = audit_and_diagnose(round23, output)

    summaries = []
    all_mechanism = []
    matched_rows = []
    seed_rows = []
    disputed_rows = []
    consensus_rows = []
    statistical = []

    # Round23 cache evaluation
    records_r23, _ = load_d05_records(round23)
    # Attach optional M3/M8 from round24 gpu extras if present
    extras_root = output / "teacher_predictions" / "round23_extras"
    if extras_root.exists():
        by_qid = {}
        for path in extras_root.rglob("*.json"):
            rec = read_json(path)
            by_qid[rec["query_id"]] = rec
        for r in records_r23:
            extra = by_qid.get(r["query_id"])
            if not extra:
                continue
            if "m3_public_extra" in extra:
                r["m3_public_extra"] = extra["m3_public_extra"]
            if "m8_mapping_instruction" in extra:
                r["m8_mapping_instruction"] = extra["m8_mapping_instruction"]

    ev = evaluate_setting_d_records(records_r23, "round23_cache_D05", bootstrap_n, seed)
    summaries.append(ev["summary"])
    all_mechanism.extend(ev["mechanism"])
    for row in ev["rows"]:
        matched_rows.append({"tag": "round23_cache_D05", **{k: row[k] for k in row if k != "worlds"}})
        disputed_rows.append({
            "tag": "round23_cache_D05",
            "query_id": row["query_id"],
            "disputed": row["disputed"],
            "M6": row["M6"],
            "M9_c": row["M9_c"],
            "M5_c": row["M5_c"],
            "M2_c": row["M2_c"],
            "updated": row["updated"],
        })
        consensus_rows.append({
            "tag": "round23_cache_D05",
            "query_id": row["query_id"],
            "consensus": row["consensus"],
            "M6": row["M6"],
            "entropy": row["entropy"],
        })
    for name, comp in ev["summary"]["comparisons"].items():
        statistical.append({"tag": "round23_cache_D05", "comparison": name, **comp})

    # Independent seed caches
    pred_root = output / "teacher_predictions"
    for seed_dir in sorted(p for p in pred_root.iterdir() if p.is_dir() and p.name.startswith("seed")):
        records = []
        for path in sorted(seed_dir.rglob("*.json")):
            if "extras" in path.parts:
                continue
            records.append(read_json(path))
        if not records:
            continue
        tag = seed_dir.name
        ev = evaluate_setting_d_records(records, tag, bootstrap_n, seed + hash(tag) % 1000)
        summaries.append(ev["summary"])
        all_mechanism.extend(ev["mechanism"])
        seed_rows.append({
            "tag": tag,
            "queries": ev["summary"]["queries"],
            "M2": ev["summary"]["accuracy"]["M2"],
            "M4": ev["summary"]["accuracy"]["M4"],
            "M5": ev["summary"]["accuracy"]["M5"],
            "M6": ev["summary"]["accuracy"]["M6"],
            "M7": ev["summary"]["accuracy"]["M7"],
            "private_gain_pp": ev["summary"]["comparisons"].get("M5_minus_M2", {}).get("mean_difference_pp"),
            "replacement_gain_pp": ev["summary"]["comparisons"].get("M6_minus_M2", {}).get("mean_difference_pp"),
            "G1": ev["summary"]["gates"]["G1_private_vs_public_old"],
            "G2": ev["summary"]["gates"]["G2_replacement_vs_public_old"],
            "G4": ev["summary"]["gates"]["G4_mechanism_headroom"],
            "G5": ev["summary"]["gates"]["G5_confounding_vs_M4_M7"],
        })
        for name, comp in ev["summary"]["comparisons"].items():
            statistical.append({"tag": tag, "comparison": name, **comp})
        for row in ev["rows"]:
            disputed_rows.append({
                "tag": tag,
                "query_id": row["query_id"],
                "disputed": row["disputed"],
                "M6": row["M6"],
                "M9_c": row["M9_c"],
                "M5_c": row["M5_c"],
                "M2_c": row["M2_c"],
                "updated": row["updated"],
            })

    # Cross-seed mean of independent seeds only
    indep = [s for s in summaries if s["tag"].startswith("seed")]
    cross = {}
    if indep:
        cross = {
            "n_seeds": len(indep),
            "mean_private_gain_pp": float(np.mean([
                s["comparisons"]["M5_minus_M2"]["mean_difference_pp"] for s in indep
            ])),
            "mean_replacement_gain_pp": float(np.mean([
                s["comparisons"]["M6_minus_M2"]["mean_difference_pp"] for s in indep
            ])),
            "seeds_g1_pass": sum(s["gates"]["G1_private_vs_public_old"] == "PASS" for s in indep),
        }

    lines = [
        "| Tag | M2 | M4 | M5 | M6 | M7 | PrivGain pp | ReplGain pp | Cons% | G1 | G2 | G4 | G5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
    ]
    def fmt_acc(val):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "NA"
        return f"{100 * float(val):.1f}"

    def fmt_pp(val):
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "NA"
        return f"{float(val):+.2f}"

    for s in summaries:
        a = s["accuracy"]
        pg = s["comparisons"].get("M5_minus_M2", {})
        rg = s["comparisons"].get("M6_minus_M2", {})
        g = s["gates"]
        lines.append(
            f"| {s['tag']} | {fmt_acc(a['M2'])} | {fmt_acc(a['M4'])} | {fmt_acc(a['M5'])} | "
            f"{fmt_acc(a['M6'])} | {fmt_acc(a['M7'])} | "
            f"{fmt_pp(pg.get('mean_difference_pp'))} | {fmt_pp(rg.get('mean_difference_pp'))} | "
            f"{fmt_acc(s['consensus_rate'])} | {g['G1_private_vs_public_old']} | "
            f"{g['G2_replacement_vs_public_old']} | {g['G4_mechanism_headroom']} | {g['G5_confounding_vs_M4_M7']} |"
        )
    table = "\n".join(lines) + "\n"
    (output / "table.md").write_text(table, encoding="utf-8")

    remaining = read_json(output / "remaining_tasks.json") if (output / "remaining_tasks.json").exists() else {"tasks": []}
    pac_recommendation = (
        "若独立 seed 上 G1/G2 稳定且 G5 排除 mapping/data-volume 混杂，可考虑进入 Select-first PAC；"
        "否则继续规则适应对照或扩大独立验证，不自动启动 PAC/DP。"
    )
    if cross.get("seeds_g1_pass", 0) == 0 and audit["recomputed"]["private_gain_pp"] >= 3:
        pac_recommendation = (
            "Round23 缓存仍显示 D rule_0.5 有私有收益，但独立 seed 未稳定复现或尚未完成。"
            "在独立验证与 G5 混杂控制完成前，不进入 PAC/DP。"
        )

    summary = {
        "round": 24,
        "settings": summaries,
        "cross_seed": cross,
        "independent_seeds_completed": len(indep),
        "phase1_audit_ok": audit.get("ok"),
        "phase1_private_gain_pp": audit["recomputed"]["private_gain_pp"],
        "pac_recommendation": pac_recommendation,
        "remaining_tasks": remaining,
        "bootstrap": bootstrap_n,
        "analysis_seconds": time.perf_counter() - started,
        "pac_dp": False,
        "test_split_opened": False,
    }
    write_json(output / "summary.json", summary)
    write_csv(output / "matched_controls.csv", matched_rows)
    write_csv(output / "mapping_oracle.csv", [
        {"tag": s["tag"], "M7": s["accuracy"]["M7"], "M5": s["accuracy"]["M5"],
         "M7_minus_M5_pp": s["comparisons"].get("M7_minus_M5", {}).get("mean_difference_pp")}
        for s in summaries
    ])
    write_csv(output / "seed_analysis.csv", seed_rows)
    write_csv(output / "disputed_analysis.csv", disputed_rows)
    write_csv(output / "consensus_analysis.csv", consensus_rows)
    write_csv(output / "statistical_results.csv", statistical)
    write_csv(output / "mechanism_headroom.csv", all_mechanism)
    fig_notes = try_figures(output, summaries, all_mechanism)
    summary["figure_notes"] = fig_notes
    write_json(output / "summary.json", summary)
    write_report(output, summary, table, config)
    print(table, flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    output = args.output if args.output.is_absolute() else REPO / args.output
    run_analysis(output, bootstrap_n=args.bootstrap, seed=args.seed)


if __name__ == "__main__":
    main()
