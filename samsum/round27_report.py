"""Round 27: tables (Markdown/CSV/LaTeX), figures, summary CSVs, protocol audit, validation.

The Chinese report lives in round27_report_text.py and consumes the facts built here.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

import round27_core as C

R1, R2, RL = 0, 1, 2
VARIANT = "plain"

MAIN_ROWS = [
    ("Zero-shot", "none", "zero_shot"),
    ("Direct 4-shot ICL", "none (non-private)", "direct_4shot_dp_protocol"),
    ("Non-private ESA (DP protocol)", "none (non-private)", "nonprivate_esa_dp"),
    ("Non-private ESA (PAC protocol)", "none (non-private)", "nonprivate_esa_pac"),
    ("DP-ESA, eps=1", "eps=1, delta=5e-5 (record-level DP)", "dp_esa_eps1"),
    ("DP-ESA, eps=3", "eps=3, delta=5e-5 (record-level DP)", "dp_esa_eps3"),
    ("DP-ESA, eps=8", "eps=8, delta=5e-5 (record-level DP)", "dp_esa_eps8"),
    ("Mean-embedding PAC-ESA", "MI=0.0201 nats (60% bound)", "pac_mean_mia060"),
    ("Select-first PAC-ESA MI=0.0201 (Ours)", "MI=0.0201 nats (60% bound)", "pac_select_mia060"),
    ("Select-first PAC-ESA MI=0.111 (Ours)", "MI=0.111 nats (eps=1 reference)", "pac_select_eps1"),
    ("Select-first PAC-ESA MI=0.502 (Ours)", "MI=0.502 nats (eps=3 reference)", "pac_select_eps3"),
    ("Select-first PAC-ESA MI=0.690 (Ours)", "MI=0.690 nats (eps=8 reference)", "pac_select_eps8"),
]
BUDGET_LABEL = {"mia060": "0.0201", "eps1": "0.111", "eps3": "0.502", "eps8": "0.690"}
BUDGET_REF = {"mia060": "60% bound", "eps1": "eps=1 ref", "eps3": "eps=3 ref", "eps8": "eps=8 ref"}


# ----------------------------------------------------------------------------- IO
def load(out: Path):
    f = {}
    f["methods"] = C.read_json(out / "all_method_results.json")
    f["res"] = f["methods"]["results"]
    f["cmp"] = C.read_json(out / "paired_comparison_all.json")
    f["extras"] = C.read_json(out / "evaluation_extras.json")
    f["acct"] = C.read_json(out / "privacy_accounting.json")
    f["official"] = C.read_json(out / "official_reproduction.json", {"status": "MISSING", "reproduced": False})
    f["plan"] = C.read_json(out / "generation_plan.json")
    f["pac"] = C.read_json(out / "pac_results.json")
    f["dp"] = C.read_json(out / "dp_results.json")
    return f


def cmp_get(f, a, b, var=VARIANT):
    for c in f["cmp"]:
        if c["variant"] == var and c["a"] == a and c["b"] == b:
            return c
    raise KeyError((a, b, var))


def m(f, key, j, var=VARIANT):
    return f["res"][var][key]["mean"][j]


def pm(f, key, j, var=VARIANT, digits=2):
    r = f["res"][var][key]
    if r["n_repeats"] <= 1:
        return f"{r['mean'][j]:.{digits}f}"
    return f"{r['mean'][j]:.{digits}f} ± {r['sd_over_repeats'][j]:.{digits}f}"


def fmt_ci(c, j, kind="query_ci95", digits=2):
    return f"[{c[kind][0][j]:+.{digits}f}, {c[kind][1][j]:+.{digits}f}]"


# ----------------------------------------------------------------------------- writers
def tex_escape(s: str) -> str:
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
            .replace("±", "$\\pm$").replace("eps=", "$\\epsilon$=").replace("delta=", "$\\delta$=")
            .replace("−", "-").replace("≥", "$\\geq$").replace("Δ", "$\\Delta$"))


def write_table(base: Path, header, rows, caption):
    base.parent.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    base.with_suffix(".md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n", encoding="utf-8")
    with open(base.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    cols = "l" * len(header)
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{tex_escape(caption)}}}",
           f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
           " & ".join(tex_escape(h) for h in header) + " \\\\", "\\midrule"]
    tex += [" & ".join(tex_escape(str(c)) for c in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    base.with_suffix(".tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- tables
def make_tables(out: Path, f):
    t = out / "tables"
    # Table 1 official reproduction
    off = f["official"]
    rows = []
    if off.get("status") == "SUCCESS":
        names = [("Zero-shot", "zero_shot"), ("DP-ESA eps=1", "dp_esa_eps1"), ("DP-ESA eps=3", "dp_esa_eps3"),
                 ("DP-ESA eps=8", "dp_esa_eps8"), ("Non-private ESA", "nonprivate_esa"),
                 ("Direct 4-shot", "direct_4shot")]
        for label, key in names:
            c = off["comparison"][key]
            p, r = c["published_r1_r2_rL"], c["reproduced_r1_r2_rL_rLsum"]
            rows.append([label, f"{p[0]:.2f}", f"{r[0]:.2f}", f"{p[1]:.2f}", f"{r[1]:.2f}", f"{p[2]:.2f}",
                         f"{r[2]:.2f}", f"{r[3]:.2f}"])
    else:
        rows.append(["official reproduction unavailable", "-", "-", "-", "-", "-", "-", off.get("error", "")[:60]])
    write_table(t / "table1_official_reproduction",
                ["Method", "Published R1", "Reproduced R1", "Published R2", "Reproduced R2",
                 "Published RL", "Reproduced RL", "Reproduced RLsum"], rows,
                "Table 1: Official DP-ESA reproduction from the authors' archive (davinci / ada-002 embeddings).")

    # Table 2 main
    rows = []
    for label, budget, key in MAIN_ROWS:
        rows.append([label, budget, pm(f, key, R1), pm(f, key, R2), pm(f, key, RL)])
    write_table(t / "table2_main_results", ["Method", "Privacy budget", "R-1", "R-2", "R-L"], rows,
                "Table 2: SAMSum, local Llama-3.1-8B-Instruct, 100 unused test queries, ROUGE x100 "
                "(mean ± s.d. over noise repeats / sessions).")

    # Table 3 utility comparison
    rows, t3 = [], []
    refs = [(1, "eps1"), (3, "eps3"), (8, "eps8")]
    for eps, b in refs:
        t3.append((eps, b))
    for eps, b in refs:
        t3.append((eps, "mia060"))
    for eps, b in t3:
        c = cmp_get(f, f"pac_select_{b}", f"dp_esa_eps{eps}")
        pac_rl = m(f, f"pac_select_{b}", RL)
        dp_rl = m(f, f"dp_esa_eps{eps}", RL)
        rows.append([f"eps={eps}", f"{BUDGET_LABEL[b]} ({BUDGET_REF[b]})", f"{dp_rl:.2f}", f"{pac_rl:.2f}",
                     f"{c['delta'][R1]:+.2f}", f"{c['delta'][R2]:+.2f}", f"{c['delta'][RL]:+.2f}",
                     fmt_ci(c, RL), fmt_ci(c, RL, "mc_ci95")])
    write_table(t / "table3_utility_comparison",
                ["DP epsilon", "PAC MI (nats)", "DP R-L", "PAC R-L", "Delta R-1", "Delta R-2", "Delta R-L",
                 "95% CI R-L (query bootstrap)", "95% CI R-L (simulation)"], rows,
                "Table 3: Select-first PAC-ESA minus original DP-ESA, paired on the same 100 queries. "
                "PAC MI values are MIA-bound reference points, not equivalent DP guarantees.")

    # Table 4 retention
    rows, ret = [], []
    def retention(label, key, base_key):
        npriv, priv = m(f, base_key, RL), m(f, key, RL)
        ret.append({"method": label, "key": key, "nonprivate_key": base_key, "nonprivate_rougeL": npriv,
                    "private_rougeL": priv, "absolute_loss": npriv - priv, "retention_pct": 100 * priv / npriv})
        rows.append([label, f"{npriv:.2f}", f"{priv:.2f}", f"{npriv - priv:+.2f}", f"{100 * priv / npriv:.1f}"])
    for eps in C.DP_EPS:
        retention(f"DP-ESA eps={eps}", f"dp_esa_eps{eps}", "nonprivate_esa_dp")
    retention("Mean-embedding PAC-ESA MI=0.0201", "pac_mean_mia060", "nonprivate_esa_pac")
    for b in C.PAC_BUDGET_NAMES:
        retention(f"Select-first PAC-ESA MI={BUDGET_LABEL[b]}", f"pac_select_{b}", "nonprivate_esa_pac")
    write_table(t / "table4_utility_retention",
                ["Method", "Non-private R-L (own protocol)", "Private R-L", "Absolute utility loss",
                 "Utility retention (%)"], rows,
                "Table 4: Utility retention = private R-L / R-L of the non-private ESA of the same protocol x 100.")
    C.write_json(out / "retention_cache.json", ret)
    with open(out / "utility_retention.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ret[0].keys()))
        w.writeheader()
        w.writerows(ret)

    # Supplementary table: replacement world, matched Gaussian, diagnostics, stemmed ROUGE
    rows = []
    supp_keys = [("Public centroid (diagnostic)", "public_centroid"),
                 ("Zero-shot, mean of 100 pool candidates", "zero_shot_pool_mean"),
                 ("Direct 4-shot (PAC protocol teachers)", "direct_4shot_pac_protocol"),
                 ("Non-private ESA (replacement worlds)", "nonprivate_esa_supp")]
    for b in C.PAC_BUDGET_NAMES:
        supp_keys += [(f"Matched-Gaussian ESA, {BUDGET_REF[b]} (Round 17 style)", f"gauss_matched_{b}"),
                      (f"Mean-embedding PAC-ESA MI={BUDGET_LABEL[b]}", f"pac_mean_{b}")]
    for b in C.PAC_BUDGET_NAMES:
        supp_keys += [(f"Replacement-world Select-first MI={BUDGET_LABEL[b]}", f"pac_select_supp_{b}"),
                      (f"Replacement-world Matched-Gaussian, {BUDGET_REF[b]}", f"gauss_matched_supp_{b}")]
    for label, key in supp_keys:
        rows.append([label, pm(f, key, R1), pm(f, key, R2), pm(f, key, RL),
                     pm(f, key, R1, "stem"), pm(f, key, R2, "stem"), pm(f, key, RL, "stem")])
    write_table(t / "table_s1_supplementary",
                ["Method", "R-1", "R-2", "R-L", "R-1 (stemmed)", "R-2 (stemmed)", "R-L (stemmed)"], rows,
                "Table S1: diagnostics and supplementary controls; last three columns use the Round 17 "
                "stemmed ROUGE setting.")

    # summary.csv
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "method", "n_repeats", "rouge1", "rouge2", "rougeL", "sd1", "sd2", "sdL",
                    "mc_halfwidth95_L", "query_ci95_low_L", "query_ci95_high_L"])
        for var, d in f["res"].items():
            for k, v in d.items():
                w.writerow([var, k, v["n_repeats"], *[round(x, 4) for x in v["mean"]],
                            *[round(x, 4) for x in v["sd_over_repeats"]], round(v["mc_halfwidth95"][RL], 4),
                            round(v["query_ci95_low"][RL], 4), round(v["query_ci95_high"][RL], 4)])
    with open(out / "paired_comparison.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "kind", "a", "b", "d_r1", "d_r2", "d_rL", "rel_pct_rL", "ci_query_low_rL",
                    "ci_query_high_rL", "ci_sim_low_rL", "ci_sim_high_rL", "queries_a_better_rL",
                    "queries_b_better_rL", "ci_query_low_r1", "ci_query_high_r1", "ci_query_low_r2",
                    "ci_query_high_r2"])
        for c in f["cmp"]:
            w.writerow([c["variant"], c["kind"], c["a"], c["b"], *[round(x, 4) for x in c["delta"]],
                        None if c["relative_pct"][RL] is None else round(c["relative_pct"][RL], 3),
                        round(c["query_ci95"][0][RL], 4), round(c["query_ci95"][1][RL], 4),
                        round(c["mc_ci95"][0][RL], 4), round(c["mc_ci95"][1][RL], 4),
                        c["queries_a_better"][RL], c["queries_b_better"][RL],
                        round(c["query_ci95"][0][R1], 4), round(c["query_ci95"][1][R1], 4),
                        round(c["query_ci95"][0][R2], 4), round(c["query_ci95"][1][R2], 4)])
    return {"retention": ret}


# ----------------------------------------------------------------------------- figures
def make_figures(out: Path, f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150})
    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    res = f["res"][VARIANT]

    def err(key, j=RL):
        r = res[key]
        return [[r["mean"][j] - r["query_ci95_low"][j]], [r["query_ci95_high"][j] - r["mean"][j]]]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(figs / f"{name}.png", dpi=200)
        fig.savefig(figs / f"{name}.pdf")
        plt.close(fig)

    # 1 privacy-utility trade-off
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    xs = ["60% bound\n(MI=0.0201)", "eps=1 ref\n(MI=0.111)", "eps=3 ref\n(MI=0.502)", "eps=8 ref\n(MI=0.690)"]
    pos = np.arange(4)
    for label, keys, style in (("Select-first PAC-ESA (Ours)", [f"pac_select_{b}" for b in C.PAC_BUDGET_NAMES], "o-"),
                               ("Mean-embedding PAC-ESA", [f"pac_mean_{b}" for b in C.PAC_BUDGET_NAMES], "s--"),
                               ("Matched-Gaussian ESA (Round 17 style)", [f"gauss_matched_{b}" for b in C.PAC_BUDGET_NAMES], "^:")):
        ax.errorbar(pos, [res[k]["mean"][RL] for k in keys], yerr=np.array([[res[k]["mean"][RL] - res[k]["query_ci95_low"][RL] for k in keys],
                                                                          [res[k]["query_ci95_high"][RL] - res[k]["mean"][RL] for k in keys]]),
                    fmt=style, capsize=2, label=label)
    ax.errorbar(pos[1:], [res[f"dp_esa_eps{e}"]["mean"][RL] for e in C.DP_EPS], yerr=np.array(
        [[res[f"dp_esa_eps{e}"]["mean"][RL] - res[f"dp_esa_eps{e}"]["query_ci95_low"][RL] for e in C.DP_EPS],
         [res[f"dp_esa_eps{e}"]["query_ci95_high"][RL] - res[f"dp_esa_eps{e}"]["mean"][RL] for e in C.DP_EPS]]),
        fmt="D-", color="k", capsize=2, label="Original DP-ESA (record-level eps)")
    for key, lab, ls in (("nonprivate_esa_dp", "Non-private ESA (DP protocol)", "-."),
                         ("nonprivate_esa_pac", "Non-private ESA (PAC protocol)", ":"),
                         ("public_centroid", "Public centroid (diagnostic)", "--"),
                         ("zero_shot", "Zero-shot", "--")):
        ax.axhline(res[key]["mean"][RL], color="gray", lw=0.9, ls=ls, label=lab)
    ax.set_xticks(pos)
    ax.set_xticklabels(xs)
    ax.set_ylabel("ROUGE-L")
    ax.set_xlabel("Privacy reference point (membership-bound reference; DP and PAC units differ)")
    ax.legend(fontsize=6.5, ncol=2, loc="lower right")
    ax.set_title("Privacy-utility trade-off on SAMSum (95% query-bootstrap CI)")
    save(fig, "fig1_privacy_utility_tradeoff")

    # 2 grouped bars
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [r[0].replace("Select-first PAC-ESA", "SF-PAC").replace("(Ours)", "") for r in MAIN_ROWS]
    x = np.arange(len(MAIN_ROWS))
    for j, name in enumerate(("ROUGE-1", "ROUGE-2", "ROUGE-L")):
        ax.bar(x + (j - 1) * 0.27, [res[r[2]]["mean"][j] for r in MAIN_ROWS], 0.27, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Score (x100)")
    ax.legend()
    ax.set_title("ROUGE-1/2/L on SAMSum (local Llama-3.1-8B-Instruct)")
    save(fig, "fig2_rouge_grouped_bars")

    # 3 retention
    ret = [r for r in C.read_json(out / "retention_cache.json", [])]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.bar(range(len(ret)), [r["retention_pct"] for r in ret],
           color=["#555555" if r["method"].startswith("DP") else "#1f77b4" for r in ret])
    ax.set_xticks(range(len(ret)))
    ax.set_xticklabels([r["method"].replace("Select-first PAC-ESA", "SF-PAC").replace("Mean-embedding PAC-ESA", "Mean-PAC")
                        for r in ret], rotation=35, ha="right", fontsize=7)
    ax.axhline(100, color="k", lw=0.6)
    ax.set_ylabel("Utility retention of R-L (%)")
    ax.set_title("Utility retention vs the non-private ESA of the same protocol")
    save(fig, "fig3_utility_retention")

    # 4 PAC budget vs ROUGE-L
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    mi = [C.pac_budgets()[b] for b in C.PAC_BUDGET_NAMES]
    for label, pref, style in (("Select-first PAC-ESA (Ours)", "pac_select_", "o-"),
                               ("Mean-embedding PAC-ESA", "pac_mean_", "s--"),
                               ("Matched-Gaussian ESA", "gauss_matched_", "^:"),
                               ("Select-first, replacement worlds", "pac_select_supp_", "x-")):
        order = np.argsort(mi)
        ax.errorbar(np.array(mi)[order], [res[f"{pref}{C.PAC_BUDGET_NAMES[i]}"]["mean"][RL] for i in order],
                    yerr=np.array([[res[f"{pref}{C.PAC_BUDGET_NAMES[i]}"]["mean"][RL] - res[f"{pref}{C.PAC_BUDGET_NAMES[i]}"]["query_ci95_low"][RL] for i in order],
                                   [res[f"{pref}{C.PAC_BUDGET_NAMES[i]}"]["query_ci95_high"][RL] - res[f"{pref}{C.PAC_BUDGET_NAMES[i]}"]["mean"][RL] for i in order]]),
                    fmt=style, capsize=2, label=label)
    for e, c in zip(C.DP_EPS, ("#444444", "#777777", "#aaaaaa")):
        ax.axhline(res[f"dp_esa_eps{e}"]["mean"][RL], color=c, lw=1, ls="--", label=f"DP-ESA eps={e} (separate unit)")
    ax.axhline(res["nonprivate_esa_pac"]["mean"][RL], color="g", lw=1, ls=":", label="Non-private ESA (PAC)")
    ax.axhline(res["public_centroid"]["mean"][RL], color="r", lw=1, ls=":", label="Public centroid")
    ax.set_xscale("log")
    ax.set_xlabel("Session-level MI budget (nats, log scale)")
    ax.set_ylabel("ROUGE-L")
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title("PAC budget vs ROUGE-L (session = 100 queries)")
    save(fig, "fig4_pac_budget_vs_rougeL")


# ----------------------------------------------------------------------------- protocol audit
def protocol_audit(out: Path, plan, usage, acct_preview, extra=None):
    q = plan["query_indices"]
    used_counts = {k: len(set(q) & set(v)) for k, v in usage.items()}
    text = f"""# Round 27 协议审计（Original DP-ESA vs Select-first PAC-ESA）

本文件由 `samsum/round27_report.py` 在实验开始前生成，随后不再修改；实验后的数字见报告和 `privacy_accounting.json`。

## 1. 数据与 Query 重叠审计

- 数据：SAMSum（本地 `train.jsonl` {plan['train_rows_after_dedup'] + plan['train_rows_dropped']} 条，`test.jsonl` {plan['test_rows']} 条）。
- 私有示范池：训练集去掉与任何测试对话重复的行、以及训练集内部重复行，共丢弃 {plan['train_rows_dropped']} 条，剩余 **N = {plan['train_rows_after_dedup']}**。
- 测试 Query：从 {plan['test_rows']} 条测试集中，先排除历史各轮已经用于调参或评估的下标，再用预先固定的种子 `{C.SEEDS['query_selection']}` 无放回抽取 {len(q)} 条，**没有看过任何结果**。可用的未使用 Query 共 {plan['unused_eligible_queries']} 条。
- 历史使用情况与本轮重叠数：
""" + "\n".join(f"  - {k}：历史 {len(v)} 条；与本轮重叠 **{used_counts[k]}** 条" for k, v in usage.items()) + f"""
- 结论：本轮 {len(q)} 条 Query 与 Round 11–19、21、22、26 已知使用的测试下标重叠 **{sum(used_counts.values())}** 条（保守地把 Round 16 计划但未必打开的 96–395 也算作已使用）。
- 选中的测试下标：`{q}`。

## 2. 两个协议的共享部分与差异

| 项目 | Original DP-ESA（本地复用） | Select-first PAC-ESA |
|---|---|---|
| 模型 / 编码器 | Llama-3.1-8B-Instruct，all-MiniLM-L6-v2 | 相同 |
| 公开候选 | 每个 Query 同一份 100 条零样本候选（第 0 条贪心，其余 99 条温度 0.7、top-p 0.95） | 相同 |
| 教师 | 每个 Query 从私有池**重新**无放回抽取 400 条示范，切成 100 个互不相交的 4-shot 组，全部参与 | 全局固定 200 个 4-shot 组（800 条示范，种子 {C.SEEDS['pac_groups']}），身份跨 Query 不变；每个 World 激活其中 100 个 |
| 世界 | 无（单一数据集） | 128 个互补配对 World，每个组恰好出现在一半 World 中，先验 0.5 |
| 聚合 | 100 个教师嵌入求和，加 N(0, σ²I)，除以 100 | World 内 100 个教师嵌入的均值 |
| 选择 | 对 100 个公开候选取余弦相似度最大者 | 先在每个 World 内选候选，编码成 100 维 one-hot，再加各向异性高斯噪声取 argmax |
| 隐私校准 | PRV Accountant：q = 400/N，100 步，δ = 5e-5，ε ∈ {{1,3,8}} | 会话级 MI 预算按 100 个 Query 平分，每个有信息的 Query 花 B/100 |
| 保护单位 | 单条训练记录（添加/删除） | 整个 4-shot 教师组是否在真实 World 中（成员先验 0.5） |

## 3. 必须核对的 DP 细节（faithful implementation 与理论保证的适用范围）

1. **Poisson 抽样与固定数量抽样。** PRV Accountant 的 `find_noise_multiplier` 假设对每一步做 Poisson 抽样（每条记录独立以概率 q 入选）。官方 notebook 和本实现都使用固定 100 个教师、固定除数 100，也就是固定大小抽样。因此 ε 是按 Poisson 放大假设计算的，**严格说固定大小抽样下的理论保证不同**；这是官方实现与论文假设之间的已知差异，本轮按官方做法实现，并把 ε 标为 *nominal*。
2. **实际抽样率。** 官方 q = 400/14732 = {400 / 14732:.6f}。本轮实际私有池 N = {plan['train_rows_after_dedup']}，q = 400/N = {400 / plan['train_rows_after_dedup']:.6f}，主实验使用后者；两个 q 对应的噪声乘子都写在 `privacy_accounting.json`。
3. **嵌入归一化与 L2 敏感度。** 嵌入逐个归一化到单位长度（MiniLM；空输出教师置零向量），所以每个教师嵌入的 L2 范数 ≤ 1。官方做法把"添加或删除一个教师嵌入"的敏感度取为 1，噪声标准差 = 噪声乘子 × 1。若按"替换一条训练记录会改变一个教师组的输出"计算，一个教师的嵌入可能从 e 变到 e'，和的变化最大可到 2；官方 notebook 并没有把敏感度取为 2。本轮不修改这一假设，也**不**为了抬高 PAC 的相对优势人为增大 DP 噪声。
4. **邻接关系。** 论文用记录级添加/删除。官方实现把一条记录的影响等同于一个单位范数教师向量的出现与否，这依赖"组互不相交、一条记录只在一个组里"。每个 Query 的组确实互不相交，但跨 Query 重新抽样，由 Accountant 的子采样组合处理。
5. **PRV Accountant 适用条件。** 要求每步是 Poisson 子采样高斯机制、敏感度等于噪声缩放基准、各步自适应组合。本实现满足高斯机制和 100 步组合；不满足的是上面第 1 点的 Poisson 抽样。
6. **没有后处理泄露。** 候选集合由零样本生成，不依赖私有示范，所以选择公开候选是对噪声均值嵌入的后处理。

## 4. PAC 侧的构造与适用范围

- 主实验把 Round 17 的"每个 World 用私有/公开替换"改为"200 个固定私有组里每个 World 激活 100 个"。这样每个 World 里**实际参与聚合的私有教师是 100 个**，与 DP-ESA 一致；互补配对保证每个组的成员先验正好是 0.5，每个 World 的激活数相同。
- Round 17 的推导只用到：World 有限、先验均匀、每步释放是 World 的函数加高斯噪声、后验用真实似然更新、总 MI 上界取各步预算之和。上述改动没有改变这些条件，所以推导仍适用；`tests/test_round27.py` 和 `validation.json` 检查了先验、激活数、互补配对和预算不超支。
- 补充对照保留 Round 17 的私有/公开替换结构：100 个槽位，每个 World 中一半槽位使用私有组、一半使用公开替换组，因此**实际私有教师只有 50 个**。这两个版本的数字分开报告。
- 全 World 在所有候选上选择一致的 Query 不消耗预算，按 Round 17 原规则处理并记录零信息 Query 比例。

## 5. DP 与 PAC 的预算对应（只作参考点）

对每个 ε，取 p_dp = (e^ε + δ)/(1 + e^ε)，PAC 参考预算 B = KL(Bern(p_dp) ‖ Bern(0.5))，由代码计算，不使用取整数字。这三个点连同 60% 上界一起标为 **MIA-bound reference points**。它们**不是**等价 DP 保证，也不代表相同的隐私保护，原因：

- 保护单位不同（单条记录 vs 整个 4-shot 教师组）；
- 先验不同（DP 对相邻数据集取最坏情况，PAC 对 128 个等概率 World 取平均）；
- 邻接关系和攻击者模型不同（DP 为任意攻击者的 (ε,δ) 保证，PAC 为有限 World 先验下的互信息上界）；
- DP 的 δ = 5e-5 在 PAC 侧没有对应物。

{extra or ''}
"""
    (out / "protocol_audit.md").write_text(text, encoding="utf-8")
    return text
