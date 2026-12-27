#!/usr/bin/env python3
"""Round 30 analysis, tables, figures, and Chinese report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import round30_core as C

METHOD_MAP = {
    "M0": ("main", "P0", "noisy_argmax"),
    "M1": ("main", "P0", "full_map"),
    "M2a": ("main", "P1", "noisy_argmax"),
    "M2b": ("main", "P2", "noisy_argmax"),
    "M3a": ("main", "P1", "full_map"),
    "M3b": ("main", "P2", "full_map"),
    "M4": ("main", "P0", "semantic_mbr"),
    "M5": ("main", "P2", "semantic_mbr"),
    "M6": ("main", "P2", "expected_esa"),
    "history_map": ("main", "P0", "history_map"),
    "prior_modal": ("baseline", None, "modal_winner"),
    "modal_winner": ("baseline", None, "modal_winner"),
    "max_expected_utility": ("baseline", None, "max_expected_utility"),
    "prior_semantic_mbr": ("baseline", None, "prior_semantic_mbr"),
    "nonprivate_esa": ("baseline", None, "nonprivate_esa"),
    "independent_world": ("baseline", None, "independent_world"),
    "public_centroid": ("baseline", None, "public_centroid"),
}


def load_query(out: Path, tag, schedule):
    path = out / "cache" / f"query_{tag}_{schedule}.npz"
    z = np.load(path)
    store = {}
    for key in z.files:
        method, metric = key.split("__", 1)
        store.setdefault(method, {})[metric] = z[key]
    return store


def load_baseline_query(out: Path):
    z = np.load(out / "cache" / "baseline_query.npz")
    store = {}
    for key in z.files:
        method, metric = key.split("__", 1)
        store.setdefault(method, {})[metric] = z[key]
    return store


def metric_vector(out, name, metric):
    kind, schedule, method = METHOD_MAP[name]
    if kind == "baseline":
        return load_baseline_query(out)[method][metric]
    return load_query(out, "main", schedule)[method][metric]


def compare(out, a, b, metric, seed):
    va = metric_vector(out, a, metric)
    vb = metric_vector(out, b, metric)
    # fidelity and rouge: higher better, report a-b
    # regret and semantic_loss: lower better, still report a-b and interpret
    diff = va - vb
    lo, hi = C.paired_bootstrap_ci(diff, repeats=10000, seed=seed)
    p = C.two_sided_bootstrap_pvalue(diff, repeats=10000, seed=seed)
    scale = 100.0 if metric.startswith("rouge") else 1.0
    return {
        "comparison": f"{a} vs {b}",
        "metric": metric,
        "mean_diff": float(diff.mean() * scale),
        "ci95_low": lo * scale,
        "ci95_high": hi * scale,
        "p_two_sided": p,
        "n_queries": int(len(diff)),
    }


def write_table(out, name, rows):
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    C.write_json(tdir / f"{name}.json", rows)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(tdir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lines = ["\\begin{tabular}{" + "l" * len(keys) + "}", "\\hline", " & ".join(keys) + " \\\\", "\\hline"]
    for r in rows:
        vals = []
        for k in keys:
            v = r[k]
            vals.append(f"{v:.6f}" if isinstance(v, float) else str(v).replace("_", "\\_"))
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    (tdir / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def candidate_groups(data):
    picks = data["picks"]
    rows_size = []
    rows_prob = []
    nq = picks.shape[0]
    sizes = []
    maxp = []
    for q in range(nq):
        counts = np.bincount(picks[q], minlength=100)
        sizes.append(int(np.sum(counts > 0)))
        maxp.append(float(counts.max() / counts.sum()))
    return np.array(sizes), np.array(maxp)


def group_label_size(n):
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 5:
        return "3-5"
    if n <= 10:
        return "6-10"
    return ">10"


def group_label_prob(p):
    if p >= 0.9:
        return "[0.9,1.0]"
    if p >= 0.8:
        return "[0.8,0.9)"
    if p >= 0.7:
        return "[0.7,0.8)"
    if p >= 0.6:
        return "[0.6,0.7)"
    return "[0.0,0.6)"


def make_figures(out, main, sweep, sizes, entropy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    def save(fig, stem, data):
        fig.tight_layout()
        fig.savefig(figdir / f"{stem}.pdf")
        fig.savefig(figdir / f"{stem}.png", dpi=200)
        plt.close(fig)
        C.write_json(figdir / f"{stem}.json", data)

    xs, series = [], {m: {"rougeL": [], "fidelity": [], "regret": []} for m in ("M0", "M1", "M5")}
    # include main 60 from main_results
    points = []
    if sweep:
        for key in sorted(sweep):
            points.append((float(key), sweep[key]))
    for bound, block in points:
        xs.append(bound)
        sch = block["schedules"]["P0"]
        series["M0"]["rougeL"].append(sch["noisy_argmax"]["rougeL"])
        series["M1"]["rougeL"].append(sch["full_map"]["rougeL"])
        series["M5"]["rougeL"].append(block["schedules"]["P2"]["semantic_mbr"]["rougeL"])
        series["M0"]["fidelity"].append(sch["noisy_argmax"]["fidelity"])
        series["M1"]["fidelity"].append(sch["full_map"]["fidelity"])
        series["M5"]["fidelity"].append(block["schedules"]["P2"]["semantic_mbr"]["fidelity"])
        series["M0"]["regret"].append(sch["noisy_argmax"]["regret"])
        series["M1"]["regret"].append(sch["full_map"]["regret"])
        series["M5"]["regret"].append(block["schedules"]["P2"]["semantic_mbr"]["regret"])

    def line(metric, ylabel, stem):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        for m, col in (("M0", "#1f4e79"), ("M1", "#c46b2c"), ("M5", "#2f6f4e")):
            if xs:
                ax.plot(xs, series[m][metric], marker="o", ms=3, color=col, label=m)
        ax.set_xlabel("Membership bound")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7, frameon=False)
        save(fig, stem, {"x": xs, "series": {m: series[m][metric] for m in series}})

    line("rougeL", "ROUGE-L", "fig1_bound_vs_rougeL")
    line("fidelity", "Decision fidelity", "fig2_bound_vs_fidelity")
    line("regret", "Semantic regret", "fig3_bound_vs_regret")

    # fig4 entropy vs Bayesian improvement
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    try:
        m0 = metric_vector(out, "M0", "fidelity")
        m1 = metric_vector(out, "M1", "fidelity")
        ax.scatter(entropy, m1 - m0, s=14, color="#1f4e79")
    except Exception:
        pass
    ax.set_xlabel("Winner entropy")
    ax.set_ylabel("Fidelity(M1)-Fidelity(M0)")
    save(fig, "fig4_entropy_vs_bayes_improvement", {})

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    try:
        budgets = np.array(C.read_json(out / "budget_schedules.json")["P2"]["budgets"])
        m0 = metric_vector(out, "M0", "fidelity")
        m2 = metric_vector(out, "M2b", "fidelity")
        ax.scatter(budgets, m2 - m0, s=14, color="#c46b2c")
    except Exception:
        pass
    ax.set_xlabel("Entropy-aware budget")
    ax.set_ylabel("Fidelity(M2b)-Fidelity(M0)")
    save(fig, "fig5_budget_vs_improvement", {})

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    labels, vals = [], []
    results = C.read_json(out / "main_results.json", {})
    for name, key in (("prior modal", "B4_modal_winner"), ("history MAP", "A3_history_map"),
                      ("full MAP", "A4_M1_full_map"), ("prior semantic", "prior_semantic_mbr"),
                      ("M5", "M5_entropy_semantic_mbr")):
        if key in results and results[key]:
            labels.append(name)
            vals.append(results[key]["rougeL"])
    if labels:
        ax.bar(labels, vals, color="#2f6f4e")
        ax.tick_params(axis="x", labelrotation=30, labelsize=7)
    ax.set_ylabel("ROUGE-L")
    save(fig, "fig6_prior_vs_posterior", {"labels": labels, "rougeL": vals})

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    labels, vals = [], []
    for name, key in (("M0", "B3_M0_original_onehot"), ("M1", "A4_M1_full_map"),
                      ("M2b", "M2b_entropy_noisy"), ("M3b", "M3b_entropy_map"),
                      ("M5", "M5_entropy_semantic_mbr")):
        if key in results and results[key]:
            labels.append(name)
            vals.append(results[key]["fidelity"])
    if labels:
        ax.bar(labels, vals, color="#1f4e79")
    ax.set_ylabel("Decision fidelity")
    save(fig, "fig7_component_ablation", {"labels": labels, "fidelity": vals})


def fmt(x, nd=4):
    if x is None:
        return "NA"
    return f"{x:.{nd}f}"


def write_report(out, results, stats, diag):
    path = REPO / "实验总结" / "30-贝叶斯解码与自适应语义One-hot PAC.md"
    def g(key, field):
        rec = results.get(key) or {}
        return rec.get(field)

    lines = []
    lines.append("# 第 30 轮：贝叶斯解码与自适应语义 One-hot PAC")
    lines.append("")
    lines.append("本轮是在 Round 27 已使用的 100 条 SAMSum Query 上的 existing-set exploratory study。未重新运行 Llama 推理。主方法预先固定为 M5：Entropy Budget + Bayesian Semantic MBR。")
    lines.append("")
    lines.append("## 设置")
    lines.append("")
    lines.append("SAMSum，Llama-3.1-8B-Instruct，all-MiniLM-L6-v2，100 条 Query，每题 100 个公开候选，128 个 World。会话成员推断上界 60%，B = 0.02013551355068882 nats。主实验 5 个种子，每个种子 400 个 sessions，共 2000 sessions。该上界不是 DP epsilon。")
    lines.append("")
    lines.append("Modal Winner、Maximum Expected Utility 和 prior-only Semantic MBR 可以使用全部 World 的统计，但不能访问当前真实 World。它们是 actual-world-independent controls，不是 public-only 方法。")
    lines.append("")
    lines.append("## 主结果")
    lines.append("")
    lines.append("| 方法 | ROUGE-L | Decision Fidelity | Semantic Regret | Semantic Loss |")
    lines.append("|---|---:|---:|---:|---:|")
    show = [
        ("Public Centroid", "B0_public_centroid"),
        ("Non-private ESA", "B1_nonprivate_esa"),
        ("Mean-embedding PAC", "B2_mean_pac"),
        ("M0 Original One-hot PAC", "B3_M0_original_onehot"),
        ("Modal Winner", "B4_modal_winner"),
        ("Max Expected Utility", "B5_max_expected_utility"),
        ("Independent World", "B6_independent_world"),
        ("History-only MAP", "A3_history_map"),
        ("M1 Bayesian MAP", "A4_M1_full_map"),
        ("M2a Active + noisy", "M2a_active_noisy"),
        ("M2b Entropy + noisy", "M2b_entropy_noisy"),
        ("M3a Active + MAP", "M3a_active_map"),
        ("M3b Entropy + MAP", "M3b_entropy_map"),
        ("M4 Semantic MBR", "M4_semantic_mbr"),
        ("M5 Full method", "M5_entropy_semantic_mbr"),
        ("M6 Expected ESA", "M6_entropy_expected_esa"),
        ("Prior-only Semantic MBR", "prior_semantic_mbr"),
    ]
    for name, key in show:
        lines.append(
            f"| {name} | {fmt(g(key,'rougeL'))} | {fmt(g(key,'fidelity'))} | {fmt(g(key,'regret'),6)} | {fmt(g(key,'semantic_loss'),6)} |"
        )
    lines.append("")
    lines.append("## 统计比较")
    lines.append("")
    lines.append("Query 级配对 bootstrap，10000 次，双侧 p 值，Holm 校正。2000 个模拟会话不是 2000 个独立 NLP 测试样本。")
    lines.append("")
    for row in stats:
        lines.append(
            f"- {row['id']} {row['comparison']} / {row['metric']}: diff={fmt(row['mean_diff'],6)}, CI=[{fmt(row['ci95_low'],6)}, {fmt(row['ci95_high'],6)}], Holm p={fmt(row.get('p_holm'),4)}"
        )
    lines.append("")
    d = diag or {}
    lines.append("## 后验诊断")
    lines.append("")
    if d:
        lines.append(f"Uniform 轨迹上，MAP 与 noisy argmax 不一致率均值为 {fmt(float(np.mean(d['diag_mean']['map_ne_noisy'])),4)}；当前观测改变 history-only 选择的频率为 {fmt(float(np.mean(d['diag_mean']['obs_changed'])),4)}。")
    lines.append("")
    lines.append("## 问题回答")
    lines.append("")
    m0f, m1f = g("B3_M0_original_onehot", "fidelity"), g("A4_M1_full_map", "fidelity")
    m0r, m5r = g("B3_M0_original_onehot", "rougeL"), g("M5_entropy_semantic_mbr", "rougeL")
    lines.append(f"1. Bayesian MAP 是否显著改善原始 One-hot PAC？M0 fidelity={fmt(m0f)}，M1 fidelity={fmt(m1f)}。是否显著见 C1。")
    lines.append(f"2. Adaptive Budget 是否真正改善效用？M2a fidelity={fmt(g('M2a_active_noisy','fidelity'))}，M2b fidelity={fmt(g('M2b_entropy_noisy','fidelity'))}，M0 fidelity={fmt(m0f)}。")
    lines.append(f"3. Semantic MBR 是否改善摘要质量？M4 ROUGE-L={fmt(g('M4_semantic_mbr','rougeL'))}，M1 ROUGE-L={fmt(g('A4_M1_full_map','rougeL'))}。语义损失与 teacher-alignment regret 分开报告。")
    lines.append(f"4. 三个方法组合是否优于单独使用？预先固定的主方法 M5 ROUGE-L={fmt(m5r)}，fidelity={fmt(g('M5_entropy_semantic_mbr','fidelity'))}。若其他方法更好，以下按实测报告，不改主方法定义。")
    # best methods
    cand = [(k, results[k]) for k in results if isinstance(results[k], dict) and results[k].get("rougeL") is not None]
    if cand:
        best_r = max(cand, key=lambda kv: kv[1]["rougeL"])
        best_f = max(cand, key=lambda kv: kv[1].get("fidelity") or -1)
        best_g = min((kv for kv in cand if kv[1].get("regret") is not None), key=lambda kv: kv[1]["regret"])
        lines.append(f"5. ROUGE-L 最好的已报告方法是 {best_r[0]}，ROUGE-L={fmt(best_r[1]['rougeL'])}。")
        lines.append(f"6. Decision Fidelity 最好的已报告方法是 {best_f[0]}，fidelity={fmt(best_f[1]['fidelity'])}。")
        lines.append(f"7. Semantic Regret 最低的已报告方法是 {best_g[0]}，regret={fmt(best_g[1]['regret'],6)}。")
    modal_f = g("B4_modal_winner", "fidelity")
    modal_r = g("B4_modal_winner", "rougeL")
    lines.append(f"8. 是否超过 Modal Winner？Modal Winner fidelity={fmt(modal_f)}，ROUGE-L={fmt(modal_r)}。M1 fidelity={fmt(m1f)}，M5 ROUGE-L={fmt(m5r)}。")
    lines.append(f"9. 是否超过对应的 prior-only Semantic MBR？prior-only ROUGE-L={fmt(g('prior_semantic_mbr','rougeL'))}，M5 ROUGE-L={fmt(m5r)}。")
    lines.append(f"10. 改善来源：History-only MAP fidelity={fmt(g('A3_history_map','fidelity'))}，Full MAP fidelity={fmt(m1f)}，Modal Winner fidelity={fmt(modal_f)}。History 与 Modal 的差距主要来自既往加噪观测；Full 与 History 的差距来自当前观测。")
    lines.append("11. 在 60% 隐私界限下，如果 Full MAP 只略高于 History-only 或 Modal Winner，则当前加噪观测的实际决策价值有限。具体数字以上表为准。")
    lines.append("12. 统计显著且有效应的比较，以 Holm 校正后区间不含 0、且差值具有实际幅度的条目为准。接近 0 的显著差异不解释为可用收益。")
    lines.append("13. 值得继续的方向，是检验加噪 posterior 是否真的超过 prior-only 决策，以及语义损失与 ROUGE 是否一致。")
    lines.append("14. 当前结果若不能稳定超过 Modal Winner 和 prior-only Semantic MBR，就不能作为 ACL 论文的主要贡献。本轮仍是已查看样本上的探索。")
    lines.append("15. 只有当独立未使用测试样本复现了相对 prior-only 对照的稳定收益时，才值得做确认实验。")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = REPO / "实验总结" / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "第 30 轮" not in text:
        readme.write_text(text.rstrip() + "\n\n第 30 轮在 Round 27 已查看的 100 条 Query 上研究 Bayesian decoding、自适应预算和 Semantic MBR。数字以 `outputs/samsum/round30/` 为准。该轮是 existing-set exploratory study。\n", encoding="utf-8")
    return path


def main():
    cfg = C.load_config()
    out = C.out_dir(cfg)
    results = C.read_json(out / "main_results.json", {})
    data = C.load_experiment()
    sizes, maxp = candidate_groups(data)
    entropy = []
    for q in range(100):
        counts = np.bincount(data["picks"][q], minlength=100).astype(float)
        entropy.append(C.entropy(counts / counts.sum()))
    entropy = np.array(entropy)

    comps = []
    spec = [
        ("C1", "M1", "M0", "fidelity"),
        ("C2", "M2a", "M0", "fidelity"),
        ("C3", "M2b", "M0", "fidelity"),
        ("C4", "M3b", "M1", "fidelity"),
        ("C5", "M4", "M1", "semantic_loss"),
        ("C6", "M5", "M0", "fidelity"),
        ("C7", "M5", "prior_semantic_mbr", "semantic_loss"),
        ("C8", "M1", "modal_winner", "fidelity"),
        ("C9", "M6", "max_expected_utility", "regret"),
    ]
    pvals = []
    for i, (cid, a, b, metric) in enumerate(spec):
        row = compare(out, a, b, metric, cfg["bootstrap_seed"] + i)
        row["id"] = cid
        comps.append(row)
        pvals.append(row["p_two_sided"])
    adj = C.holm_adjust(pvals)
    for row, p in zip(comps, adj):
        row["p_holm"] = float(p)
    C.write_json(out / "statistical_results.json", comps)

    # tables
    table1 = []
    for key, rec in results.items():
        if not isinstance(rec, dict) or rec.get("rougeL") is None:
            continue
        table1.append({
            "method": key,
            "rouge1": rec.get("rouge1"),
            "rouge2": rec.get("rouge2"),
            "rougeL": rec.get("rougeL"),
            "decision_fidelity": rec.get("fidelity"),
            "text_fidelity": rec.get("text_fidelity"),
            "semantic_fidelity": rec.get("semantic_fidelity"),
            "semantic_regret": rec.get("regret"),
            "normalized_regret": rec.get("norm_regret"),
            "winner_escape": rec.get("escape"),
            "semantic_loss": rec.get("semantic_loss"),
        })
    write_table(out, "table1_main_utility", table1)
    write_table(out, "table2_ablation", [r for r in table1 if r["method"].startswith(("B3", "A4", "M2", "M3", "M4", "M5", "M6"))])

    sweep = C.read_json(out / "privacy_sweep.json", {})
    sweep_rows = []
    for bound, block in (sweep or {}).items():
        for sched, methods in block.get("schedules", {}).items():
            for m, rec in methods.items():
                if not isinstance(rec, dict):
                    continue
                sweep_rows.append({
                    "bound": bound,
                    "budget": block.get("B"),
                    "schedule": sched,
                    "decoder": m,
                    "rougeL": rec.get("rougeL"),
                    "fidelity": rec.get("fidelity"),
                    "regret": rec.get("regret"),
                })
    write_table(out, "table3_privacy_sweep", sweep_rows)

    # candidate distribution
    dist_rows = []
    try:
        m0 = metric_vector(out, "M0", "fidelity")
        m1 = metric_vector(out, "M1", "fidelity")
        m2 = metric_vector(out, "M2b", "fidelity")
        m5 = metric_vector(out, "M5", "fidelity")
        modal = metric_vector(out, "modal_winner", "fidelity")
        rouge = metric_vector(out, "M5", "rougeL")
        regret = metric_vector(out, "M5", "regret")
        budgets = np.array(C.read_json(out / "budget_schedules.json")["P2"]["budgets"])
        for labeler, values, kind in (
            (group_label_size, sizes, "winner_set_size"),
            (group_label_prob, maxp, "max_prior"),
        ):
            groups = {}
            for q in range(100):
                groups.setdefault(labeler(values[q]), []).append(q)
            for gname, idx in groups.items():
                idx = np.array(idx)
                dist_rows.append({
                    "group_type": kind,
                    "group": gname,
                    "n_queries": int(len(idx)),
                    "original_fidelity": float(m0[idx].mean()),
                    "bayesian_fidelity": float(m1[idx].mean()),
                    "adaptive_fidelity": float(m2[idx].mean()),
                    "semantic_fidelity_decision": float(m5[idx].mean()),
                    "modal_fidelity": float(modal[idx].mean()),
                    "rougeL": float(rouge[idx].mean() * 100.0),
                    "regret": float(regret[idx].mean()),
                    "allocated_budget": float(budgets[idx].mean()),
                })
    except Exception as e:
        dist_rows.append({"error": str(e)})
    write_table(out, "table4_candidate_distribution", dist_rows)

    gain_rows = []
    for name in ("M0", "M1", "M5", "nonprivate_esa", "independent_world", "modal_winner"):
        try:
            gain_rows.append({
                "method": name,
                "rougeL": float(metric_vector(out, name, "rougeL").mean() * 100),
                "fidelity": float(metric_vector(out, name, "fidelity").mean()),
                "gain_vs_modal_rougeL": float((metric_vector(out, name, "rougeL") - metric_vector(out, "modal_winner", "rougeL")).mean() * 100),
                "gain_vs_independent_rougeL": float((metric_vector(out, name, "rougeL") - metric_vector(out, "independent_world", "rougeL")).mean() * 100),
            })
        except Exception:
            continue
    write_table(out, "table5_actual_world_gain", gain_rows)
    write_table(out, "table6_significance", comps)

    runtime = C.read_json(out / "runtime.json", {})
    write_table(out, "table7_cost", [{
        "method": "round30_pipeline",
        "runtime_seconds": runtime.get("seconds"),
        "peak_cpu_memory_gb": runtime.get("peak_cpu_memory_gb"),
        "peak_gpu_memory_gb": 0.0,
    }])

    diag = C.read_json(out / "cache" / "diag_main_P0.json", {})
    make_figures(out, results, sweep, sizes, entropy)
    report = write_report(out, results, comps, diag)
    C.write_json(out / "analysis_done.json", {"report": str(report)})
    print("wrote", report)


if __name__ == "__main__":
    main()
