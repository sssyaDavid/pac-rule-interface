#!/usr/bin/env python3
"""Round 29 statistics, tables, figures, and Chinese report."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import round29_core as C

COLORS = {
    "blue": "#1f4e79",
    "orange": "#c46b2c",
    "green": "#2f6f4e",
    "red": "#a33b3b",
    "purple": "#5b4b8a",
    "gray": "#666666",
}


def load_all(out: Path):
    return {
        "baselines": C.read_json(out / "phase_a_baselines.json", {}),
        "gauss": C.read_json(out / "main_gaussian_results.json", {}),
        "discrete": C.read_json(out / "main_discrete_results.json", {}),
        "sweep": C.read_json(out / "privacy_sweep.json", {}),
        "alloc": C.read_json(out / "budget_allocation.json", {}),
        "never": C.read_json(out / "never_winning_analysis.json", {}),
        "math": C.read_json(out / "math_checks.json", {}),
        "feas": C.read_json(out / "privacy_feasibility_main.json", {}),
        "proj": C.read_json(out / "projection_diagnostics.json", []),
        "stab": C.read_json(out / "ranking_stability.json", []),
        "adaptive": C.read_json(out / "posterior_adaptive_discrete.json", {}),
        "trunc": C.read_json(out / "truncated_projection.json", []),
        "runtime": C.read_json(out / "runtime_pipeline.json", {}),
    }


def method_table(bundle):
    rows = []
    for src in ("baselines", "gauss", "discrete"):
        for name, rec in (bundle[src] or {}).items():
            if not isinstance(rec, dict) or "rougeL" not in rec:
                continue
            rows.append({
                "method": name,
                "rouge1": rec.get("rouge1"),
                "rouge2": rec.get("rouge2"),
                "rougeL": rec.get("rougeL"),
                "decision_fidelity": rec.get("decision_fidelity"),
                "semantic_fidelity": rec.get("semantic_fidelity"),
                "semantic_regret": rec.get("semantic_regret"),
                "certified_pac": rec.get("certified_pac"),
                "static": rec.get("static"),
            })
    return rows


def write_table(out: Path, name: str, rows: list[dict]):
    tdir = out / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    C.write_json(tdir / f"{name}.json", rows)
    if not rows:
        (tdir / f"{name}.csv").write_text("", encoding="utf-8")
        (tdir / f"{name}.tex").write_text("% empty\n", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with open(tdir / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = ["\\begin{tabular}{" + "l" * len(keys) + "}", "\\hline",
             " & ".join(keys) + " \\\\", "\\hline"]
    for r in rows:
        vals = []
        for k in keys:
            v = r[k]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v).replace("_", "\\_"))
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    (tdir / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def query_metrics(out: Path):
    path = out / "cache" / "main_query_metrics.npz"
    if not path.exists():
        return {}
    z = np.load(path)
    store = {}
    for k in z.files:
        method, metric = k.split("__", 1)
        store.setdefault(method, {})[metric] = z[k]
    base = out / "cache" / "baseline_query_metrics.npz"
    if base.exists():
        b = np.load(base)
        store["_baseline"] = {k: b[k] for k in b.files}
    return store


def paired_stats(a, b, seed=29008):
    diff = np.asarray(a, float) - np.asarray(b, float)
    ci = C.paired_bootstrap(diff, repeats=10000, seed=seed)
    p = C.bootstrap_pvalue(diff, repeats=10000, seed=seed)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
        "p_raw": p,
        "n_queries": int(len(diff)),
    }


def make_figures(out: Path, bundle, qstore):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plotdata = {}

    def save(fig, stem, data):
        fig.tight_layout()
        fig.savefig(figdir / f"{stem}.pdf")
        fig.savefig(figdir / f"{stem}.png", dpi=200)
        plt.close(fig)
        C.write_json(figdir / f"{stem}.json", data)

    sweep = bundle["sweep"] or {}
    methods = [
        "mean_embedding_pac_static",
        "select_first_onehot_pac_static",
        "decision_aware_margin_pac_static",
        "exact_candidate_projection_pac_static",
        "utility_optimized_discrete_teacher_alignment",
        "mean_embedding_pac_dynamic",
        "select_first_onehot_pac_dynamic",
    ]
    xs, series = [], {m: {"rougeL": [], "regret": [], "fid": []} for m in methods}
    for key in sorted(k for k in sweep.keys() if k not in ("0.0",) and isinstance(sweep[k], dict) and "methods" in sweep[k]):
        xs.append(float(key))
        for m in methods:
            rec = sweep[key]["methods"].get(m, {})
            series[m]["rougeL"].append(rec.get("rougeL"))
            series[m]["regret"].append(rec.get("semantic_regret"))
            series[m]["fid"].append(rec.get("decision_fidelity"))
    plotdata["sweep_x"] = xs
    plotdata["sweep"] = series

    def line_plot(metric, ylabel, stem):
        fig, ax = plt.subplots(figsize=(3.4, 2.6))
        palette = [COLORS["blue"], COLORS["orange"], COLORS["green"], COLORS["red"], COLORS["purple"], COLORS["gray"], "#444444"]
        for m, col in zip(methods, palette):
            ys = series[m][metric]
            if any(v is not None for v in ys):
                ax.plot(xs, ys, marker="o", ms=3, lw=1.2, color=col, label=m.replace("_", " "))
        ax.set_xlabel("Membership bound")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=5, frameon=False)
        save(fig, stem, {"x": xs, "series": {m: series[m][metric] for m in methods}})

    if xs:
        line_plot("rougeL", "ROUGE-L", "fig1_budget_vs_rougeL")
        line_plot("regret", "Semantic regret", "fig2_budget_vs_regret")
        line_plot("fid", "Decision fidelity", "fig3_budget_vs_fidelity")

    # fig4 noise energy vs utility
    gauss = bundle["gauss"] or {}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    xs4, ys4, labs = [], [], []
    for name, rec in gauss.items():
        if rec.get("mean_noise_energy") is not None and rec.get("semantic_regret") is not None:
            xs4.append(rec["mean_noise_energy"])
            ys4.append(rec["semantic_regret"])
            labs.append(name)
            ax.scatter(rec["mean_noise_energy"], rec["semantic_regret"], s=18, color=COLORS["blue"])
    ax.set_xlabel("Mean noise energy")
    ax.set_ylabel("Semantic regret")
    save(fig, "fig4_noise_energy_vs_utility", {"energy": xs4, "regret": ys4, "methods": labs})

    # fig5 winner entropy vs utility improvement
    stab = bundle["stab"] or []
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ent, imp = [], []
    if stab and "decision_aware_margin_pac_static" in qstore and "mean_embedding_pac_static" in qstore:
        da = qstore["decision_aware_margin_pac_static"]["regret"]
        base = qstore["mean_embedding_pac_static"]["regret"]
        n = min(len(stab), len(da), len(base))
        for i in range(n):
            ent.append(stab[i]["winner_entropy"])
            imp.append(float(base[i] - da[i]))
        ax.scatter(ent, imp, s=16, color=COLORS["green"])
    ax.set_xlabel("Winner entropy")
    ax.set_ylabel("Regret reduction vs static mean PAC")
    save(fig, "fig5_winner_entropy_vs_improvement", {"entropy": ent, "improvement": imp})

    # fig6 per-query paired regret
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    diffs = []
    if "utility_optimized_discrete_teacher_alignment" in (bundle["discrete"] or {}):
        # discrete per-query regret from cache json
        met = C.read_json(out / "cache" / "metrics_utility_optimized_discrete_teacher_alignment.json", {})
        if met and "mean_embedding_pac_dynamic" in qstore:
            dreg = np.asarray(met["semantic_regret"], float)
            mreg = qstore["mean_embedding_pac_dynamic"]["regret"]
            n = min(len(dreg), len(mreg))
            diffs = (mreg[:n] - dreg[:n]).tolist()
            ax.bar(np.arange(n), diffs, color=COLORS["orange"], width=0.8)
    ax.set_xlabel("Query")
    ax.set_ylabel("Regret(M1) - Regret(M5)")
    save(fig, "fig6_per_query_paired_regret", {"diff": diffs})

    # fig7 winner-only vs all
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    disc = bundle["discrete"] or {}
    labels, vals = [], []
    for name in ("utility_optimized_discrete_teacher_winner_only", "utility_optimized_discrete_teacher_alignment"):
        if name in disc:
            labels.append("winner-only" if "winner" in name else "all-candidate")
            vals.append(disc[name]["semantic_regret"])
    if labels:
        ax.bar(labels, vals, color=[COLORS["gray"], COLORS["blue"]])
    ax.set_ylabel("Semantic regret")
    save(fig, "fig7_winner_only_vs_all", {"labels": labels, "regret": vals})

    # fig8 allocation
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    alloc = bundle["alloc"] or {}
    if "utility_aware_allocation" in alloc:
        b = alloc["utility_aware_allocation"]["budgets"]
        ax.bar(np.arange(len(b)), b, color=COLORS["purple"], width=0.8)
    ax.set_xlabel("Query")
    ax.set_ylabel("Allocated budget")
    save(fig, "fig8_budget_allocation", {"budgets": alloc.get("utility_aware_allocation", {}).get("budgets")})
    C.write_json(figdir / "plot_data.json", plotdata)


def correlations(bundle, qstore):
    stab = bundle["stab"] or []
    out = {}
    if not stab or "mean_embedding_pac_static" not in qstore:
        return out
    regret = qstore["mean_embedding_pac_static"]["regret"]
    n = min(len(stab), len(regret))
    loss = regret[:n]
    fields = ["top12_margin_mean", "top15_margin_mean", "winner_entropy", "n_winners",
              "effective_cov_rank", "modal_winner_freq", "pairwise_semantic_mean", "candidate_rougeL_std"]
    for f in fields:
        x = [stab[i].get(f) for i in range(n)]
        if any(v is None for v in x):
            continue
        out[f] = C.pearson_spearman(x, loss)
    return out


def actual_world_gains(bundle, qstore):
    base = qstore.get("_baseline", {})
    rows = []
    methods = {}
    for name, rec in qstore.items():
        if name.startswith("_"):
            continue
        methods[name] = rec
    controls = {
        "independent_world": ("indep_rougeL", "indep_regret"),
        "modal_winner": ("modal_rougeL", "modal_regret"),
        "max_expected_utility": ("maxeu_rougeL", "maxeu_regret"),
        "public_centroid": ("centroid_rougeL", "centroid_regret"),
        "uniform_winners": ("uniform_rougeL", "uniform_regret"),
    }
    focus = [
        "mean_embedding_pac_dynamic",
        "select_first_onehot_pac_dynamic",
        "decision_aware_margin_pac_static",
        "exact_candidate_projection_pac_static",
        "nonprivate_esa",
    ]
    # nonprivate ESA query metrics may live in baseline esa_*
    if "esa_rougeL" in base:
        methods["nonprivate_esa"] = {"rougeL": base["esa_rougeL"], "regret": base["esa_regret"]}
    pvals = []
    tmp = []
    for m in focus:
        if m not in methods:
            continue
        for cname, (rk, gk) in controls.items():
            if rk not in base or "rougeL" not in methods[m]:
                continue
            # ROUGE gain
            st = paired_stats(methods[m]["rougeL"], base[rk])
            row = {
                "method": m,
                "control": cname,
                "rougeL_gain": st["mean_diff"] * (100.0 if abs(st["mean_diff"]) < 1.5 else 1.0),
                "ci95_low": st["ci95_low"] * (100.0 if abs(st["mean_diff"]) < 1.5 else 1.0),
                "ci95_high": st["ci95_high"] * (100.0 if abs(st["mean_diff"]) < 1.5 else 1.0),
                "p_raw": st["p_raw"],
            }
            if "regret" in methods[m] and gk in base:
                rg = paired_stats(base[gk], methods[m]["regret"])  # control regret - method regret
                row["regret_gain"] = rg["mean_diff"]
            tmp.append(row)
            pvals.append(st["p_raw"])
    if pvals:
        adj = C.holm_adjust(pvals)
        for row, a in zip(tmp, adj):
            row["p_holm"] = float(a)
    return tmp


def primary_comparisons(qstore, out):
    mapping = {
        "M1": "mean_embedding_pac_dynamic",
        "M2": "select_first_onehot_pac_dynamic",
        "M3": "decision_aware_margin_pac_static",
        "M4": "exact_candidate_projection_pac_static",
        "M5": None,
    }
    met = C.read_json(out / "cache" / "metrics_utility_optimized_discrete_teacher_alignment.json", {})
    rows = []
    pvals = []
    pairs = [("M3", "M1"), ("M4", "M1"), ("M5", "M1"), ("M5", "M2"), ("M5", "maxeu")]
    base = qstore.get("_baseline", {})

    def regret_of(tag):
        if tag == "M5":
            return np.asarray(met.get("semantic_regret"), float) if met else None
        if tag == "maxeu":
            return base.get("maxeu_regret")
        name = mapping[tag]
        if name in qstore:
            return qstore[name]["regret"]
        return None

    for a, b in pairs:
        ra, rb = regret_of(a), regret_of(b)
        if ra is None or rb is None:
            rows.append({"comparison": f"{a} vs {b}", "status": "missing"})
            continue
        n = min(len(ra), len(rb))
        # lower regret better: report regret(a)-regret(b); negative means a better
        st = paired_stats(ra[:n], rb[:n])
        st["comparison"] = f"{a} vs {b}"
        st["metric"] = "expected_semantic_regret"
        st["interpretation"] = "negative mean_diff means the first method has lower regret"
        rows.append(st)
        pvals.append(st["p_raw"])
    if pvals:
        adj = C.holm_adjust(pvals)
        j = 0
        for row in rows:
            if "p_raw" in row:
                row["p_holm"] = float(adj[j])
                j += 1
    return rows


def fmt(x, nd=4):
    if x is None:
        return "未报告"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def write_report(out: Path, bundle, tables, stats):
    report = REPO / "实验总结" / "29-面向决策效用的PAC隐私聚合优化.md"
    g = bundle["gauss"] or {}
    d = bundle["discrete"] or {}
    b = bundle["baselines"] or {}
    prim = stats["primary"]
    def row(name, src):
        rec = src.get(name, {})
        return rec

    lines = []
    lines.append("# 第 29 轮：面向决策效用的 PAC 隐私聚合优化")
    lines.append("")
    lines.append("本轮是在 Round 27 已使用的 100 条 SAMSum Query 上的探索性研究，不是新的独立确认实验。未重新运行 Llama 推理。")
    lines.append("")
    lines.append("## 1. 本轮研究动机")
    lines.append("")
    lines.append("已有主实验比较了 Non-private ESA、Mean-embedding PAC 和 Select-first One-hot PAC。Round 28 的 2000 次会话复现得到：Public Centroid 28.24，Non-private ESA 29.75，Mean-embedding PAC 27.30，Select-first PAC 29.62。Zhu et al. (2026) 已经使用 One-hot prediction 加 PAC Gaussian noise，因此本轮不再把 One-hot 编码本身当作新贡献。核心问题是：最小化嵌入扰动是否必然保持下游候选决策效用，以及隐私机制能否在同一信息预算下直接优化候选选择效用。")
    lines.append("")
    lines.append("## 2. 原始 ESA 的不足")
    lines.append("")
    lines.append("Non-private ESA 直接使用真实 World 的教师平均嵌入选择候选，ROUGE-L 为 29.75，但它泄露真实参与集合。Mean-embedding PAC 在连续嵌入上加各向同性校准噪声，主指标 ROUGE-L 降到 27.30，说明嵌入空间的均方扰动与候选排序损失并不等价。")
    lines.append("")
    lines.append("## 3. One-hot PAC 与已有研究的关系")
    lines.append("")
    lines.append("Select-first PAC 先做无噪声候选选择，再对 One-hot 向量做 PAC 高斯校准。这一表示与 Zhu et al. (2026) 的 One-hot prediction 路线同属已有强基线。本轮把它作为 M2，而不是新算法。")
    lines.append("")
    lines.append("## 4. 新方法流程")
    lines.append("")
    lines.append("Decision-Aware Margin PAC 保留连续教师平均嵌入，用公开先验分数构造 margin 权重矩阵 W，在协方差支撑子空间上求解最小化 Tr(W Sigma) 且满足 0.5 Tr(C Sigma^{-1}) <= b 的高斯噪声。主超参数预先固定为 eta=0.001、tau=0.02。")
    lines.append("")
    lines.append("Exact Candidate Projection PAC 先把所有 World 的平均嵌入投影到候选差分空间，再重新做 PAC 协方差校准。截断投影单独报告无噪声排序一致率，不视为严格保持原始决策。")
    lines.append("")
    lines.append("Utility-Optimized Discrete Selection 直接优化 P(J=j|S=s)，在互信息不超过 b 的约束下最大化教师对齐效用。主版本是静态通道；后验自适应版本只作为额外实验。")
    lines.append("")
    lines.append("## 5. 数学推导与隐私保证")
    lines.append("")
    lines.append("会话成员推断成功率上界为 60%。信息预算 B = ln(2) - h(0.60) = 0.02013551355068882 nats，T=100，均匀分配 b=B/T。该上界不是 DP epsilon。静态机制在给定 S 和观察者信息 F 后，各 Query 输出条件独立，因此 I(S; J_1,...,J_T | F) <= sum_t I(S; J_t | F) <= B。动态 PAC 沿用原有后验更新，并按条件互信息记账。详细区分见 mathematical_notes.md。")
    lines.append("")
    lines.append("## 6. 实验设置")
    lines.append("")
    lines.append("数据集 SAMSum，生成模型 Llama 3.1 8B Instruct，编码器 all-MiniLM-L6-v2，嵌入维度 384，100 条评价 Query，每题 100 个公开候选，200 个固定私有示范组，每组 4 条示范，128 个可能 World，每个 World 激活 100 组，64 对互补 World。同一会话内所有 Query 使用同一个真实 World。候选排序约定为内积 <m(s), c_j>。")
    lines.append("")
    lines.append("## 7. 主实验结果")
    lines.append("")
    lines.append("| 方法 | ROUGE-L | Decision Fidelity | Semantic Fidelity | Semantic Regret |")
    lines.append("|---|---:|---:|---:|---:|")
    show = [
        ("Public Centroid", b.get("public_centroid")),
        ("Non-private ESA", b.get("nonprivate_esa")),
        ("Independent World", b.get("independent_world")),
        ("Modal Winner", b.get("modal_winner")),
        ("Max Expected Utility", b.get("max_expected_utility")),
        ("M1 Mean-embedding PAC dynamic", g.get("mean_embedding_pac_dynamic")),
        ("M1 static", g.get("mean_embedding_pac_static")),
        ("M2 Select-first PAC dynamic", g.get("select_first_onehot_pac_dynamic")),
        ("M2 static", g.get("select_first_onehot_pac_static")),
        ("M3 Decision-Aware Margin PAC", g.get("decision_aware_margin_pac_static")),
        ("M4 Exact Projection PAC", g.get("exact_candidate_projection_pac_static")),
        ("M5 Discrete teacher alignment", d.get("utility_optimized_discrete_teacher_alignment")),
        ("M5 winner-only", d.get("utility_optimized_discrete_teacher_winner_only")),
    ]
    for name, rec in show:
        rec = rec or {}
        lines.append(f"| {name} | {fmt(rec.get('rougeL'))} | {fmt(rec.get('decision_fidelity'))} | {fmt(rec.get('semantic_fidelity'))} | {fmt(rec.get('semantic_regret'), 6)} |")
    lines.append("")
    lines.append("完整数字见 `outputs/samsum/round29/tables/`。")
    lines.append("")
    lines.append("## 8. 统计显著性")
    lines.append("")
    lines.append("主比较使用 Query 级配对 bootstrap，10000 次重采样，并做 Holm 校正。模拟会话不是独立 NLP 测试样本。")
    lines.append("")
    for rec in prim:
        lines.append(f"- {rec.get('comparison')}: mean regret diff={fmt(rec.get('mean_diff'), 6)}, CI=[{fmt(rec.get('ci95_low'), 6)}, {fmt(rec.get('ci95_high'), 6)}], Holm p={fmt(rec.get('p_holm'), 4)}")
    lines.append("")
    lines.append("## 9. 隐私预算扫描")
    lines.append("")
    sweep = bundle["sweep"] or {}
    if sweep and not sweep.get("skipped_in_smoke"):
        lines.append("扫描档位为 51%、55%、60%、65%、70%、80%、90%、95%、99%，预算按 B(a)=ln(2)-h(a) 重算。结果见 Table 4 与图 1–3。")
    else:
        lines.append("隐私扫描未完成或仅在 smoke 中跳过。")
    lines.append("")
    lines.append("## 10. 非胜出候选分析")
    lines.append("")
    never = bundle["never"] or {}
    main = never.get("main") or d.get("utility_optimized_discrete_teacher_alignment") or {}
    win = never.get("winner_only") or d.get("utility_optimized_discrete_teacher_winner_only") or {}
    lines.append(f"全候选离散选择的非胜出候选返回率为 {fmt(main.get('nonwinner_rate'), 4)}，Semantic Regret 为 {fmt(main.get('semantic_regret'), 6)}；仅 Winner Set 时 Semantic Regret 为 {fmt(win.get('semantic_regret'), 6)}。")
    lines.append("")
    lines.append("## 11. 实际 World 信息收益")
    lines.append("")
    lines.append("Independent World、Modal Winner、Uniform Winners 和 Maximum Expected Utility 可以使用完整教师缓存和 World 统计，但不根据真实秘密 World 改变输出分布。它们是 actual-world-independent controls，不是 public-only baselines。")
    if b.get("independent_world") and b.get("nonprivate_esa"):
        lines.append(f"Independent World 的 ROUGE-L 为 {fmt(b['independent_world'].get('rougeL'))}，Non-private ESA 为 {fmt(b['nonprivate_esa'].get('rougeL'))}，差值 {fmt(b['independent_world'].get('rougeL_minus_esa'))}。")
    lines.append("")
    lines.append("## 12. 失败案例和原因")
    lines.append("")
    lines.append("若 Decision-Aware 或 Projection 没有降低 Semantic Regret，优先检查：候选分数间隔很小、噪声能量仍然很大、以及 ROUGE 与教师对齐效用并不一致。截断投影若降低无噪声排序一致率，就不能解释为严格决策保持。")
    lines.append("")
    lines.append("## 13. 创新性分析")
    lines.append("")
    lines.append("见 `outputs/samsum/round29/related_work_audit.md`。本轮不把 Rate-Distortion 或 One-hot PAC 本身称为新方法。可能的新贡献是：在同一 PAC 信息预算下，把候选排序几何和离散选择效用直接写入机制设计，并报告 Decision Fidelity 与 Semantic Regret。")
    lines.append("")
    lines.append("## 14. 当前结果是否支持 ACL 投稿")
    lines.append("")
    lines.append("当前分析使用已经查看过的 100 条 Query，只能作为 existing-set exploratory study。即使主比较显著，也需要在未使用测试样本上做独立确认后，才适合作为 ACL 主结果。")
    lines.append("")
    lines.append("## 15. 下一轮建议")
    lines.append("")
    lines.append("若离散效用优化或决策感知噪声在本轮显示出稳定的 regret 优势，下一轮应冻结机制，在未使用的 SAMSum Query 上确认。若优势消失，应转向效用函数与 ROUGE 不一致的诊断，而不是继续调测试集超参数。")
    lines.append("")
    lines.append("## 预先登记问题的回答")
    lines.append("")

    def better_regret(a, b):
        if not a or not b or a.get("semantic_regret") is None or b.get("semantic_regret") is None:
            return None
        return a["semantic_regret"] < b["semantic_regret"]

    m1 = g.get("mean_embedding_pac_dynamic") or {}
    m1s = g.get("mean_embedding_pac_static") or {}
    m2 = g.get("select_first_onehot_pac_dynamic") or {}
    m3 = g.get("decision_aware_margin_pac_static") or {}
    m4 = g.get("exact_candidate_projection_pac_static") or {}
    m5 = d.get("utility_optimized_discrete_teacher_alignment") or {}
    m5w = d.get("utility_optimized_discrete_teacher_winner_only") or {}
    esa = b.get("nonprivate_esa") or {}
    indep = b.get("independent_world") or {}
    maxeu = b.get("max_expected_utility") or {}

    lines.append(f"Q1. 最小化 embedding MSE 是否能够同时最小化候选决策损失？主结果中 Mean-embedding PAC 的 ROUGE-L 为 {fmt(m1.get('rougeL'))}，Semantic Regret 为 {fmt(m1.get('semantic_regret'), 6)}。若其他同预算方法在 regret 或 fidelity 上明显不同，则 MSE 校准并不自动等于决策损失最小化。")
    lines.append("")
    lines.append(f"Q2. Decision-Aware PAC 是否优于原始 Mean-embedding PAC？M3 regret={fmt(m3.get('semantic_regret'), 6)}，静态 Mean PAC regret={fmt(m1s.get('semantic_regret'), 6)}，动态 M1 regret={fmt(m1.get('semantic_regret'), 6)}。以预先登记的主指标为准，不根据 ROUGE 改主方法。")
    lines.append("")
    agree = None
    if bundle["proj"]:
        agree = float(np.mean([r["ranking_agreement"] for r in bundle["proj"]]))
    lines.append(f"Q3. 候选差分空间投影是否能够在保持无噪声排名的同时改善隐私效用？无噪声排序一致率为 {fmt(agree, 4)}。M4 regret={fmt(m4.get('semantic_regret'), 6)}，ROUGE-L={fmt(m4.get('rougeL'))}。")
    lines.append("")
    lines.append(f"Q4. 直接优化候选返回概率是否优于 One-hot Gaussian PAC？M5 regret={fmt(m5.get('semantic_regret'), 6)}，M2 regret={fmt(m2.get('semantic_regret'), 6)}。")
    lines.append("")
    lines.append(f"Q5. 允许返回从未胜出的候选是否能够进一步改善隐私效用？全候选 regret={fmt(m5.get('semantic_regret'), 6)}，winner-only regret={fmt(m5w.get('semantic_regret'), 6)}，非胜出返回率={fmt(m5.get('nonwinner_rate'), 4)}。")
    lines.append("")
    lines.append(f"Q6. 知道实际 World 是否真的有助于最终候选决策？Non-private ESA ROUGE-L={fmt(esa.get('rougeL'))}，Independent World={fmt(indep.get('rougeL'))}，Max Expected Utility={fmt(maxeu.get('rougeL'))}。若后两者接近 ESA，则真实 World 身份对最终 ROUGE 的额外贡献有限。")
    lines.append("")
    alloc = bundle["alloc"] or {}
    if alloc:
        lines.append("Q7. 自适应预算分配是否优于平均分配？" + "； ".join(
            f"{k} regret={fmt(v.get('semantic_regret'), 6)}" for k, v in alloc.items()))
    else:
        lines.append("Q7. 自适应预算分配实验未完成。")
    lines.append("")
    # best certified method by regret among main methods
    cand_methods = [("M1", m1), ("M2", m2), ("M3", m3), ("M4", m4), ("M5", m5)]
    valid = [(n, r) for n, r in cand_methods if r.get("semantic_regret") is not None]
    if valid:
        best = min(valid, key=lambda kv: kv[1]["semantic_regret"])
        lines.append(f"Q8. 在相同 PAC 隐私预算下，预先登记主方法中 Semantic Regret 最低的是 {best[0]}，regret={fmt(best[1].get('semantic_regret'), 6)}，ROUGE-L={fmt(best[1].get('rougeL'))}。")
    else:
        lines.append("Q8. 主方法结果不完整，暂不判定最优方法。")
    lines.append("")
    lines.append("Q9. 是否出现相对于 Zhu et al. (2026) 具有明确区别的新研究贡献？区别在于本轮不只发布 One-hot 预测，而是比较决策感知噪声、候选差分投影和互信息约束下的直接候选通道优化。是否构成可发表贡献，取决于未使用测试集上的独立确认。")
    lines.append("")
    lines.append("Q10. 目前最适合继续发展成 ACL 论文的方向，是在同一信息预算下直接优化候选选择效用，并同时报告 Decision Fidelity 与 Semantic Regret；前提是独立测试集能够复现本轮探索性结果。")
    lines.append("")
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(report)


def update_readme():
    readme = REPO / "实验总结" / "README.md"
    text = readme.read_text(encoding="utf-8")
    marker = "第 29 轮"
    if marker in text:
        return
    text = text.rstrip() + "\n\n第 29 轮在 Round 27 已查看的 100 条 Query 上探索决策效用导向的 PAC 隐私优化。数字以 `outputs/samsum/round29/` 为准。该轮是 existing-set exploratory study。\n"
    readme.write_text(text, encoding="utf-8")


def main():
    cfg = C.load_config()
    out = C.out_dir(cfg)
    bundle = load_all(out)
    qstore = query_metrics(out)
    rows = method_table(bundle)
    write_table(out, "table1_main_utility", rows)

    gains = actual_world_gains(bundle, qstore)
    write_table(out, "table2_actual_world_utility", gains)

    noise_rows = []
    for name, rec in (bundle["gauss"] or {}).items():
        if "mean_noise_energy" in rec or "ranking_flip_rate" in rec:
            noise_rows.append({
                "method": name,
                "representation_dimension": 384 if "onehot" not in name else 100,
                "covariance_rank": rec.get("mean_rank"),
                "noise_energy": rec.get("mean_noise_energy"),
                "weighted_noise_energy": rec.get("weighted_noise"),
                "ranking_flip_rate": rec.get("ranking_flip_rate"),
            })
    write_table(out, "table3_noise_geometry", noise_rows)

    sweep_rows = []
    sweep = bundle["sweep"] or {}
    for key, block in sweep.items():
        if not isinstance(block, dict) or "methods" not in block:
            continue
        for m, rec in block["methods"].items():
            sweep_rows.append({
                "privacy_bound": key,
                "information_budget": block.get("B"),
                "method": m,
                "rougeL": rec.get("rougeL"),
                "decision_fidelity": rec.get("decision_fidelity"),
                "semantic_regret": rec.get("semantic_regret"),
            })
    write_table(out, "table4_privacy_utility", sweep_rows)

    never_rows = []
    disc = bundle["discrete"] or {}
    for name in ("utility_optimized_discrete_teacher_winner_only", "utility_optimized_discrete_teacher_alignment"):
        rec = disc.get(name, {})
        never_rows.append({
            "method": name,
            "nonwinner_selection_rate": rec.get("nonwinner_rate"),
            "expected_utility": rec.get("expected_utility"),
            "semantic_regret": rec.get("semantic_regret"),
            "rougeL": rec.get("rougeL"),
        })
    write_table(out, "table5_never_winning", never_rows)

    alloc = bundle["alloc"] or {}
    alloc_rows = []
    if alloc:
        alloc_rows.append({
            "method": "utility_optimized_discrete_teacher_alignment",
            "uniform": (alloc.get("uniform") or {}).get("semantic_regret"),
            "zero_cost_reallocation": (alloc.get("zero_cost_reallocation") or {}).get("semantic_regret"),
            "uncertainty_allocation": (alloc.get("uncertainty_allocation") or {}).get("semantic_regret"),
            "utility_aware_allocation": (alloc.get("utility_aware_allocation") or {}).get("semantic_regret"),
        })
    write_table(out, "table6_budget_allocation", alloc_rows)

    runtime_rows = []
    for name, rec in list((bundle["gauss"] or {}).items()) + list(disc.items()):
        runtime_rows.append({
            "method": name,
            "runtime": rec.get("runtime_seconds"),
            "peak_gpu_memory": 0.0,
            "peak_cpu_memory": (bundle["runtime"] or {}).get("peak_cpu_memory_gb"),
            "optimization_time": rec.get("runtime_seconds"),
            "convergence_rate": rec.get("n_mixed"),
        })
    write_table(out, "table7_efficiency", runtime_rows)

    stats = {
        "primary": primary_comparisons(qstore, out),
        "correlations": correlations(bundle, qstore),
        "actual_world_gains": gains,
    }
    C.write_json(out / "statistical_results.json", stats)
    make_figures(out, bundle, qstore)
    path = write_report(out, bundle, None, stats)
    update_readme()
    C.write_json(out / "analysis_done.json", {"report": path})
    print("analysis wrote", path)


if __name__ == "__main__":
    main()
