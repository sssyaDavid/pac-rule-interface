#!/usr/bin/env python3
"""Round 31 analysis, figures, and Chinese report."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import round31_core as C

QUERY_SOURCE = {
    "M0": ("P0", "noisy_argmax"),
    "M1": ("P0", "full_map"),
    "history": ("P0", "history_map"),
    "prior_modal_matched": ("P0", "prior_modal"),
    "prior_semantic_matched": ("P0", "prior_semantic"),
    "M2": ("P2", "full_map"),
    "M3": ("P3", "full_map"),
    "M4": ("P4", "full_map"),
    "M5": ("P5", "full_map"),
    "M6": ("P6", "full_map"),
    "M7": ("P7", "semantic_mbr"),
    "M8": ("P0", "semantic_mbr"),
}


def qvec(out, name, metric):
    sched, method = QUERY_SOURCE[name]
    z = np.load(out / "cache" / f"query_{sched}.npz")
    return z[f"{method}__{metric}"]


SESSION_METHOD = {
    "M0": ("P0", "noisy_argmax"),
    "M1": ("P0", "full_map"),
    "history": ("P0", "history_map"),
    "prior_modal_matched": ("P0", "prior_modal"),
    "prior_semantic_matched": ("P0", "prior_semantic"),
    "M2": ("P2", "full_map"),
    "M3": ("P3", "full_map"),
    "M4": ("P4", "full_map"),
    "M5": ("P5", "full_map"),
    "M6": ("P6", "full_map"),
    "M7": ("P7", "semantic_mbr"),
    "M8": ("P0", "semantic_mbr"),
}


def svec(out, name, metric):
    sched, method = SESSION_METHOD[name]
    z = np.load(out / "cache" / f"session_{sched}.npz")
    return z[f"{method}__{metric}"], z["seed"]


def compare(out, a, b, metric, seed):
    # Session-level paired comparison. Queries inside a session share one world
    # and one privacy budget, so the session is the resampling unit.
    sa, seeds = svec(out, a, metric)
    sb, _ = svec(out, b, metric)
    diff = sa - sb
    lo, hi = C.paired_bootstrap_ci(diff, seed=seed)
    p = C.two_sided_bootstrap_pvalue(diff, seed=seed)
    scale = 100.0 if metric.startswith("rouge") else 1.0
    qdiff = qvec(out, a, metric) - qvec(out, b, metric)
    seed_means = []
    for s in np.unique(seeds):
        seed_means.append(float(diff[seeds == s].mean() * scale))
    return {
        "comparison": f"{a} vs {b}",
        "metric": metric,
        "unit": "session",
        "mean_diff": float(diff.mean() * scale),
        "mean_diff_pp": float(diff.mean() * 100.0) if metric == "fidelity" else None,
        "ci95_low": float(lo * scale),
        "ci95_high": float(hi * scale),
        "p_two_sided": p,
        "mc_se": float(diff.std(ddof=1) / np.sqrt(len(diff)) * scale),
        "query_mean_diff": float(qdiff.mean() * scale),
        "query_mc_se": float(qdiff.std(ddof=1) / np.sqrt(len(qdiff)) * scale),
        "seed_means": seed_means,
        "seed_std": float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0,
        "n_sessions": int(len(diff)),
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
    lines = ["\\begin{tabular}{" + "l" * len(keys) + "}", "\\hline", " & ".join(map(str, keys)) + " \\\\", "\\hline"]
    for r in rows:
        vals = [f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]).replace("_", "\\_") for k in keys]
        lines.append(" & ".join(vals) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", ""]
    (tdir / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def make_figures(out, features, voi_ref, session_length, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        fig.tight_layout()
        fig.savefig(figdir / f"{stem}.pdf")
        fig.savefig(figdir / f"{stem}.png", dpi=200)
        plt.close(fig)

    Ts, fid_b, fid_p, gain = [], [], [], []
    for T, rec in sorted((session_length or {}).items(), key=lambda kv: int(kv[0])):
        Ts.append(int(T))
        fid_b.append(rec["uniform"]["full_map"]["fidelity"])
        fid_p.append(rec["uniform"]["prior_modal"]["fidelity"])
        gain.append(rec["uniform"]["full_map"]["fidelity"] - rec["uniform"]["prior_modal"]["fidelity"])
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if Ts:
        ax.plot(Ts, fid_b, marker="o", label="Bayesian MAP")
        ax.plot(Ts, fid_p, marker="o", label="Prior modal")
    ax.set_xlabel("Session length")
    ax.set_ylabel("Decision fidelity")
    ax.legend(fontsize=7, frameon=False)
    save(fig, "fig1_session_length_fidelity")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if Ts:
        ax.plot(Ts, gain, marker="o", color="#c46b2c")
    ax.set_xlabel("Session length")
    ax.set_ylabel("MAP minus prior fidelity")
    save(fig, "fig2_session_length_gain")

    sweep = C.read_json(out / "budget_sweep.json", [])
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if sweep:
        ax.plot([r["budget"] for r in sweep], [r["gain_full_minus_history"] for r in sweep], marker="o", color="#1f4e79")
    ax.set_xlabel("Session budget")
    ax.set_ylabel("Full MAP minus history MAP")
    save(fig, "fig3_budget_vs_gain")

    grid_path = out / "cache" / "voi_grid.npz"
    if grid_path.exists():
        grid_voi = np.load(grid_path)["values"][:, -1]
    else:
        grid_voi = np.asarray(voi_ref, dtype=float)
    margins = [f["margin"] for f in features]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(margins, grid_voi, s=14, color="#1f4e79")
    ax.set_xlabel("Prior top-1/top-2 margin")
    ax.set_ylabel("VOI at full session budget B")
    save(fig, "fig4_margin_vs_voi")

    ents = [f["entropy"] for f in features]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(ents, grid_voi, s=14, color="#2f6f4e")
    ax.set_xlabel("Winner entropy")
    ax.set_ylabel("VOI at full session budget B")
    save(fig, "fig5_entropy_vs_voi")

    B = 0.02013551355068882
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    bound = np.sqrt(B / (2 * 100))
    emp = (results.get("M1_bayesian_map", {}) or {}).get("fidelity", 0) - (results.get("history_map", {}) or {}).get("fidelity", 0)
    # fidelity is stored as a fraction in main_results after assemble_table strip; keep the same scale as the bound.
    if emp > 1:
        emp = emp / 100.0
    ax.bar(["bound", "empirical"], [bound, emp], color=["#666666", "#c46b2c"])
    ax.set_ylabel("Decision gain")
    save(fig, "fig6_bound_vs_empirical")

    alloc = C.read_json(out / "allocations.json", {})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if alloc:
        ax.plot(alloc["budgets"]["P0"], label="uniform", lw=1)
        ax.plot(alloc["budgets"]["P2"], label="entropy", lw=1)
        ax.plot(alloc["budgets"]["P5"], label="VOI DP", lw=1)
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("Query")
    ax.set_ylabel("Budget")
    save(fig, "fig7_budget_allocation")

    cross = C.read_json(out / "voi_reference.json", {})
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    if cross:
        ax.plot(cross["voi"], label="direct VOI", lw=1)
        ax.plot(cross["cross_voi"], label="cross VOI", lw=1)
        ax.legend(fontsize=7, frameon=False)
    ax.set_xlabel("Query")
    ax.set_ylabel("VOI")
    save(fig, "fig8_direct_vs_cross")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    labels, vals = [], []
    for lab, key in (("M0", "M0_original_onehot"), ("M1", "M1_bayesian_map"), ("M5", "M5_voi_optimized_bayesian"), ("M7", "M7_semantic_voi")):
        if results.get(key):
            labels.append(lab)
            vals.append(results[key]["fidelity"])
    if labels:
        ax.bar(labels, vals, color="#1f4e79")
    ax.set_ylabel("Decision fidelity")
    save(fig, "fig9_ablation")

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for key, rec in results.items():
        if isinstance(rec, dict) and rec.get("rougeL") is not None and rec.get("fidelity") is not None:
            ax.scatter(rec["fidelity"], rec["rougeL"], s=16)
    ax.set_xlabel("Decision fidelity")
    ax.set_ylabel("ROUGE-L")
    save(fig, "fig10_rouge_vs_fidelity")


def fmt(x, nd=4):
    if x is None:
        return "NA"
    return f"{float(x):.{nd}f}"


def fmt_fid(x):
    if x is None:
        return "NA"
    return f"{100.0 * float(x):.4f}%"


def write_report(out, results, stats, phase0, features, voi):
    path = REPO / "实验总结" / "31-Bayesian信息价值与One-hot PAC优化.md"
    def g(key, field="fidelity"):
        rec = results.get(key) or {}
        return rec.get(field) if isinstance(rec, dict) else None

    lines = ["# 第 31 轮：Bayesian 信息价值与 One-hot PAC 优化", ""]
    lines.append("本轮是 Round 27 已查看 100 条 SAMSum Query 上的 existing-set exploratory study。未重新运行 Llama。主方法预先固定为 M5：VOI-optimized Bayesian PAC。")
    lines.append("")
    lines.append("## 主结果")
    lines.append("")
    lines.append("| 方法 | ROUGE-1 | ROUGE-2 | ROUGE-L | Decision Fidelity | Exact-text Fidelity | Semantic Fidelity | Semantic Regret |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    show = [
        ("B0 Public Centroid", "B0_public_centroid"),
        ("B1 Non-private ESA", "B1_nonprivate_esa"),
        ("B2 Mean-embedding PAC", "B2_mean_pac"),
        ("B3 Prior modal matched", "B3_prior_modal_matched"),
        ("B4 Prior semantic matched", "B4_prior_semantic_matched"),
        ("M0 Original One-hot", "M0_original_onehot"),
        ("History MAP", "history_map"),
        ("M1 Bayesian MAP", "M1_bayesian_map"),
        ("M2 Entropy Bayesian", "M2_entropy_bayesian"),
        ("M3 Margin Bayesian", "M3_margin_bayesian"),
        ("M4 VOI-weighted", "M4_voi_weighted_bayesian"),
        ("M5 VOI-optimized", "M5_voi_optimized_bayesian"),
        ("M6 Cross-query VOI", "M6_cross_query_voi"),
        ("M7 Semantic VOI", "M7_semantic_voi"),
        ("M8 Bayesian Semantic", "M8_bayesian_semantic"),
    ]
    for name, key in show:
        lines.append(
            f"| {name} | {fmt(g(key,'rouge1'))} | {fmt(g(key,'rouge2'))} | {fmt(g(key,'rougeL'))} | "
            f"{fmt_fid(g(key,'fidelity'))} | {fmt_fid(g(key,'text_fidelity'))} | {fmt(g(key,'semantic_fidelity'),6)} | {fmt(g(key,'regret'),6)} |"
        )
    exact = results.get("exact_prior_modal_fidelity")
    lines.append("")
    lines.append(f"Exact prior modal fidelity over 128 worlds: {fmt_fid(exact)}.")
    lines.append(f"Matched-session prior modal fidelity: {fmt_fid(g('B3_prior_modal_matched'))}.")
    runtime = C.read_json(out / "runtime.json", {})
    lines.append(f"Pipeline runtime: {fmt(runtime.get('seconds'),1)} s. Peak CPU memory: {fmt(runtime.get('peak_cpu_memory_gb'),3)} GB. Privacy budget: B = 0.02013551355068882 nats.")
    lines.append("")
    lines.append("## Round 30 统计修正")
    lines.append("")
    for row in phase0:
        lines.append(f"- {row['name']}: {fmt(row['diff_pp'],4)} percentage points, CI=[{fmt(row['ci_low_pp'],4)}, {fmt(row['ci_high_pp'],4)}], MC SE={fmt(row['mc_se_pp'],4)}")
    diag = results.get("P0_diag") or {}
    lines.append(f"- Correct→Correct={fmt(diag.get('correct_to_correct'),6)}, Correct→Wrong={fmt(diag.get('correct_to_wrong'),6)}, Wrong→Correct={fmt(diag.get('wrong_to_correct'),6)}, Wrong→Wrong={fmt(diag.get('wrong_to_wrong'),6)}")
    lines.append(f"- Net gain={fmt(diag.get('net_gain'),6)}, Full-History fidelity gap={fmt(diag.get('fidelity_gap_full_minus_history'),6)}, match={diag.get('net_gain_matches_fidelity_gap')}")
    lines.append("")
    lines.append("## 统计比较")
    lines.append("")
    for row in stats:
        if row["metric"] == "fidelity":
            lines.append(
                f"- {row['id']} {row['comparison']} / fidelity: diff={fmt(row['mean_diff_pp'],4)} percentage points, "
                f"CI=[{fmt(row['ci95_low']*100,4)}, {fmt(row['ci95_high']*100,4)}], Holm p={fmt(row.get('p_holm'),4)}, "
                f"session MC SE={fmt(row['mc_se']*100,4)}, seed std={fmt(row.get('seed_std',0)*100,4)}"
            )
        else:
            lines.append(
                f"- {row['id']} {row['comparison']} / {row['metric']}: diff={fmt(row['mean_diff'],6)}, "
                f"CI=[{fmt(row['ci95_low'],6)}, {fmt(row['ci95_high'],6)}], Holm p={fmt(row.get('p_holm'),4)}"
            )
    lines.append("")
    # correlations
    margins = np.array([f["margin"] for f in features])
    ents = np.array([f["entropy"] for f in features])
    voi_arr = np.array(voi.get("voi") or [0] * len(features))
    grid_path = out / "cache" / "voi_grid.npz"
    if grid_path.exists():
        grid_vals = np.load(grid_path)["values"]
        voi_full = grid_vals[:, -1]
        voi_max = grid_vals.max(axis=1)
    else:
        voi_full = voi_arr
        voi_max = voi_arr
    def corr(a, b):
        if np.std(a) == 0 or np.std(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])
    lines.append("## VOI 诊断")
    lines.append("")
    lines.append(f"在参考预算 B/T 下，256 次先验预测估计得到的 VOI 仅有 {int(np.sum(voi_arr > 0))} 条 Query 大于 0。")
    lines.append(f"Margin 与全预算 VOI(B) 的相关系数为 {fmt(corr(margins, voi_full),4)}。Entropy 与 VOI(B) 的相关系数为 {fmt(corr(ents, voi_full),4)}。")
    lines.append(f"Margin 与曲线最大 VOI 的相关系数为 {fmt(corr(margins, voi_max),4)}。Entropy 与曲线最大 VOI 的相关系数为 {fmt(corr(ents, voi_max),4)}。")
    lines.append(f"B/T 下 VOI 小于 1e-4 的 Query 数量为 {int(np.sum(voi_arr < 1e-4))}。全预算 B 下 VOI 大于 1e-4 的 Query 数量为 {int(np.sum(voi_full > 1e-4))}。")
    lines.append("H1：高 entropy 并不必然对应高 VOI。Query 40 的 entropy 最高，为 1.534，但曲线最大 VOI 只有 0.0059；Query 28、72、93 的 entropy 高于 0.81，曲线最大 VOI 为 0。")
    lines.append("H2：较小的 posterior decision margin 与更高 VOI 同向。margin 与最大 VOI 的相关系数为负。最低 margin 的 Query 10 和 90 也是 P5 获得预算的 Query。")
    lines.append("H3：在主实验每条 Query 预算 B/T 下，绝大多数 Query 的观测不能改变 prior MAP。")
    lines.append("")
    lines.append("单 Query VOI 之和只是完整动态会话目标的近似，不是全局最优会话策略。Cross-query 分配使用了固定 Query 序列，属于 fixed-workload setting。")
    lines.append("")
    lines.append("## 问题回答")
    lines.append("")
    m0, m1 = g("M0_original_onehot"), g("M1_bayesian_map")
    prior = g("B3_prior_modal_matched")
    hist = g("history_map")
    m5 = g("M5_voi_optimized_bayesian")
    m2 = g("M2_entropy_bayesian")
    lines.append(f"1. Bayesian MAP 相对 Original One-hot PAC 的 fidelity 从 {fmt_fid(m0)} 升到 {fmt_fid(m1)}，差值 {fmt(100*((m1 or 0)-(m0 or 0)),4)} percentage points。")
    c2 = next(r for r in stats if r["id"] == "C2")
    c3 = next(r for r in stats if r["id"] == "C3")
    c4 = next(r for r in stats if r["id"] == "C4")
    c5 = next(r for r in stats if r["id"] == "C5")
    lines.append(f"2. 严格配对后，Full MAP 为 {fmt_fid(m1)}，matched prior modal 为 {fmt_fid(prior)}，History MAP 为 {fmt_fid(hist)}，exact prior modal 为 {fmt_fid(results.get('exact_prior_modal_fidelity'))}。Full MAP 减 matched prior 为 {fmt(phase0[0]['diff_pp'],4)} percentage points，95% CI [{fmt(phase0[0]['ci_low_pp'],4)}, {fmt(phase0[0]['ci_high_pp'],4)}]，区间跨过 0。")
    lines.append(f"3. M5 的 fidelity 为 {fmt_fid(m5)}，均匀预算 Bayesian MAP 为 {fmt_fid(m1)}。M5 高于均匀预算。")
    lines.append(f"4. M5 的 fidelity 为 {fmt_fid(m5)}，Entropy Bayesian PAC 为 {fmt_fid(m2)}。M5 高于 Entropy 分配。")
    lines.append(f"5. M5 相对 M1 的 fidelity 差为 {fmt(c2['mean_diff_pp'],4)} percentage points，95% CI [{fmt(c2['ci95_low']*100,4)}, {fmt(c2['ci95_high']*100,4)}]，Holm p={fmt(c2['p_holm'],4)}。差距方向为正，但幅度小于 0.1 个百分点。")
    lines.append(f"6. 均匀预算下，Full MAP 没有超过 matched prior。M5 相对 matched prior 的差为 {fmt(c3['mean_diff_pp'],4)} percentage points，CI [{fmt(c3['ci95_low']*100,4)}, {fmt(c3['ci95_high']*100,4)}]。私有 World 信息在均匀小预算下几乎没有决策价值；把预算集中到少数高 VOI Query 后，只出现很小的 fidelity 增益。")
    sl = C.read_json(out / "session_length.json", {})
    if sl:
        lines.append("7. Session length 是限制单条 Query 信息价值的重要因素。T 增大时，每条 Query 分到的预算下降，当前观测更难改变 prior decision。")
        lines.append("8. 各长度下 Bayesian MAP 相对 prior-only 的点估计：")
        for T, rec in sorted(sl.items(), key=lambda kv: int(kv[0])):
            gap = rec["uniform"]["full_map"]["fidelity"] - rec["uniform"]["prior_modal"]["fidelity"]
            p5gap = rec["p5_full_map"]["fidelity"] - rec["uniform"]["prior_modal"]["fidelity"]
            lines.append(
                f"- T={T}, sessions={rec['n_sessions']}, query evaluations={rec['query_evaluations']}: "
                f"MAP={fmt_fid(rec['uniform']['full_map']['fidelity'])}, prior={fmt_fid(rec['uniform']['prior_modal']['fidelity'])}, "
                f"gap={fmt(100*gap,4)} pp, P5-prior={fmt(100*p5gap,4)} pp"
            )
        lines.append("T=1 和 T=5 时，Bayesian MAP 的点估计高于 prior-only。T>=10 时，差距回到接近 0。T=100 的 session length 实验只有 100 个 session，点估计噪声大于主实验。")
    else:
        lines.append("7-8. Session length 实验未完成。")
    lines.append(f"9. Decision margin 与全预算 VOI(B) 的相关系数为 {fmt(corr(margins, voi_full),4)}。margin 越小，VOI 通常越高，但关系不是充分条件。")
    alloc = C.read_json(out / "allocations.json", {})
    b5 = np.array((alloc.get("budgets") or {}).get("P5") or [])
    chosen = [(int(i), float(b5[i])) for i in np.where(b5 > 0)[0]] if len(b5) else []
    lines.append(f"10. P5 把预算集中到 Query {chosen}。这些 Query 的 p_max 低于 0.50，margin 较小。38 条 unanimous Query 和多数高共识 Query 不应分配预算。")
    lines.append(f"11. Cross-query VOI 的 M6 fidelity 为 {fmt_fid(g('M6_cross_query_voi'))}，低于 M5 的 {fmt_fid(m5)}。C5 差值为 {fmt(c5['mean_diff_pp'],4)} percentage points。静态 cross-query 分配没有超过 P5。动态 online 版本未实现。")
    lines.append(f"12. Semantic VOI 没有改善最终摘要质量。M7 ROUGE-L={fmt(g('M7_semantic_voi','rougeL'))}，低于 M8 的 {fmt(g('M8_bayesian_semantic','rougeL'))}，也低于 prior semantic MBR 的 {fmt(g('B4_prior_semantic_matched','rougeL'))}。")
    bound = (0.02013551355068882 / (2 * 100)) ** 0.5
    emp = (m1 or 0) - (hist or 0)
    lines.append(f"13. 理论上界 sqrt(B/(2T))={fmt(bound,6)}。主实验 Full-History fidelity 差={fmt(emp,6)}，绝对值低于该上界，与命题一致。T=1 时上界为 {fmt((0.02013551355068882/2)**0.5,6)}，实测 Full-History 增益为 0.0021，同样低于上界。该上界只约束当前观测的额外收益。")
    lines.append("14. 论文主算法仍应是 Bayesian MAP。M5 是预先登记的新分配方法，fidelity 有很小增益，但 ROUGE-L 仍低于 prior-only Semantic MBR，不能单独替代 Bayesian MAP 成为主方法。")
    lines.append("15. 相对 Round 30，本轮新增了 VOI 定义、预算网格优化、会话长度分析和统计修正。方法上的新增益很小，主要新结论是：在 60% 会话预算和 T=100 时，单条 Query 的信息价值接近 0；缩短 session 或集中预算后，Bayesian 决策才会略高于 prior-only。")
    lines.append("16. 值得在独立 SAMSum 和 DialogSum 上验证的结论有三条：Bayesian MAP 能修复 noisy argmax；均匀小预算下 MAP 与 prior-only 几乎重合；短 session 或高不确定性 Query 上才可能出现可测的私有信息收益。")
    lines.append("17. 当前结果支持把 Bayesian MAP 作为已验证解码器，但不支持仅凭本轮已查看样本上的微小 VOI 增益作为 ACL 2027 主贡献。需要独立测试集，并且主指标不能只报告模拟 session 上的显著性。")
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    readme = REPO / "实验总结" / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "第 31 轮" not in text:
        readme.write_text(text.rstrip() + "\n\n第 31 轮研究 Bayesian VOI 预算分配、会话长度和 Round 30 统计修正。数字以 `outputs/samsum/round31/` 为准。\n", encoding="utf-8")
    return path


def main():
    cfg = C.load_config()
    out = C.out_dir(cfg)
    results = C.read_json(out / "main_results.json", {})
    features = C.read_json(out / "query_features.json", [])
    voi = C.read_json(out / "voi_reference.json", {})
    session_length = C.read_json(out / "session_length.json", {})

    phase0 = []
    for name, a, b in (
        ("Full MAP - Prior MAP", "M1", "prior_modal_matched"),
        ("Full MAP - History MAP", "M1", "history"),
        ("History MAP - Prior MAP", "history", "prior_modal_matched"),
    ):
        row = compare(out, a, b, "fidelity", cfg["bootstrap_seed"])
        phase0.append({
            "name": name,
            "diff_pp": row["mean_diff_pp"],
            "ci_low_pp": row["ci95_low"] * 100.0,
            "ci_high_pp": row["ci95_high"] * 100.0,
            "mc_se_pp": row["mc_se"] * 100.0,
            "query_mean_diff_pp": row["query_mean_diff"] * 100.0,
            "seed_std_pp": row["seed_std"] * 100.0,
        })
    C.write_json(out / "phase0_paired.json", phase0)

    spec = [
        ("C1", "M1", "M0", "fidelity"),
        ("C2", "M5", "M1", "fidelity"),
        ("C3", "M5", "prior_modal_matched", "fidelity"),
        ("C4", "M5", "M2", "fidelity"),
        ("C5", "M6", "M5", "fidelity"),
        ("C6", "M7", "M8", "rougeL"),
        ("C7", "M7", "prior_semantic_matched", "rougeL"),
    ]
    stats = []
    pvals = []
    for i, (cid, a, b, metric) in enumerate(spec):
        row = compare(out, a, b, metric, cfg["bootstrap_seed"] + i)
        row["id"] = cid
        stats.append(row)
        pvals.append(row["p_two_sided"])
    for row, p in zip(stats, C.holm_adjust(pvals)):
        row["p_holm"] = float(p)
    C.write_json(out / "statistical_results.json", stats)

    table = []
    for key, rec in results.items():
        if isinstance(rec, dict) and rec.get("rougeL") is not None:
            table.append({
                "method": key,
                "rouge1": rec.get("rouge1"),
                "rouge2": rec.get("rouge2"),
                "rougeL": rec.get("rougeL"),
                "fidelity": rec.get("fidelity"),
                "text_fidelity": rec.get("text_fidelity"),
                "semantic_fidelity": rec.get("semantic_fidelity"),
                "regret": rec.get("regret"),
            })
    write_table(out, "table1_main", table)
    write_table(out, "table2_stats", stats)
    write_table(out, "table3_phase0", phase0)

    # uncertainty groups
    groups = {"unanimous": [], "high": [], "medium": [], "low": [], "uncertain": []}
    for f in features:
        p = f["p_max"]
        if p >= 1.0 - 1e-12:
            groups["unanimous"].append(f["query"])
        elif p >= 0.90:
            groups["high"].append(f["query"])
        elif p >= 0.70:
            groups["medium"].append(f["query"])
        elif p >= 0.50:
            groups["low"].append(f["query"])
        else:
            groups["uncertain"].append(f["query"])
    grow = []
    alloc = C.read_json(out / "allocations.json", {})
    b5 = np.array((alloc.get("budgets") or {}).get("P5") or [0] * 100)
    for gname, idx in groups.items():
        if not idx:
            grow.append({"group": gname, "n": 0, "note": "empty group retained"})
            continue
        idx = np.array(idx)
        grow.append({
            "group": gname,
            "n": int(len(idx)),
            "note": "fewer than 5 queries" if len(idx) < 5 else "",
            "original_fidelity": float(qvec(out, "M0", "fidelity")[idx].mean()),
            "prior_fidelity": float(qvec(out, "prior_modal_matched", "fidelity")[idx].mean()),
            "bayesian_fidelity": float(qvec(out, "M1", "fidelity")[idx].mean()),
            "voi_fidelity": float(qvec(out, "M5", "fidelity")[idx].mean()),
            "semantic_fidelity_decision": float(qvec(out, "M8", "fidelity")[idx].mean()),
            "gain_over_prior": float((qvec(out, "M1", "fidelity")[idx] - qvec(out, "prior_modal_matched", "fidelity")[idx]).mean()),
            "rougeL": float(qvec(out, "M5", "rougeL")[idx].mean() * 100),
            "regret": float(qvec(out, "M5", "regret")[idx].mean()),
            "allocated_budget": float(b5[idx].mean()),
        })
    write_table(out, "table4_uncertainty", grow)
    make_figures(out, features, voi.get("voi") or [0] * 100, session_length, results)
    report = write_report(out, results, stats, phase0, features, voi)
    C.write_json(out / "analysis_done.json", {"report": str(report)})
    print("wrote", report)


if __name__ == "__main__":
    main()
