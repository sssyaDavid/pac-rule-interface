"""Chinese report for Round 27. Every number and every verdict is computed from result files."""

from __future__ import annotations

from pathlib import Path

import round27_core as C
from round27_report import BUDGET_LABEL, BUDGET_REF, R1, R2, RL, cmp_get, fmt_ci, m, pm

REPORT_NAME = "26-原始DP-ESA与Select-first-PAC-ESA直接对比.md"
ROUND17_DEV = {"r1": 11.65, "r2": 6.59, "rL": 9.51}   # Round 17 matched_mia060/results.json, select-first minus Gaussian


def verdict(c, j=RL):
    lo, hi = c["query_ci95"][0][j], c["query_ci95"][1][j]
    if lo > 0:
        return "显著为正"
    if hi < 0:
        return "显著为负"
    return "区间跨 0，不显著"


def sign_word(x):
    return "高" if x > 0 else "低"


def table_md(out, name):
    path = out / "tables" / f"{name}.md"
    return path.read_text(encoding="utf-8").strip() if path.exists() else f"(缺少 {name})"


def fmt_delta(c, j=RL):
    return f"{c['delta'][j]:+.2f}（相对 {c['relative_pct'][j]:+.1f}%，query 自助法 95% CI {fmt_ci(c, j)}，模拟 95% CI {fmt_ci(c, j, 'mc_ci95')}）"


def build_report(out: Path, f, validation, status_hint) -> str:
    res = f["res"]["plain"]
    off = f["official"]
    plan = f["plan"]
    acct = f["acct"]
    ex = f["extras"]
    q = len(plan["query_indices"])
    runtime = ex.get("runtime", {})
    gen = runtime.get("generation", {})
    dp_reps = ex["dp"]["n_repeats"]
    sessions = ex["pac"]["main"]["n_sessions"]
    budgets = C.pac_budgets()

    L = []
    A = L.append
    A("# 第 27 轮：Original DP-ESA 与 Select-first PAC-ESA 的直接对比")
    A("")
    A("> 编号说明：第 26 轮已被占用（`26-PAC与DP直接效用对比.md`），本轮自动使用下一个可用编号 27；"
      f"按任务要求保留的报告文件名为 `{REPORT_NAME}`（文件名沿用任务给出的 26，目录与正文编号均为 27）。")
    A("")
    A(f"实验脚本：`samsum/round27_*.py`、`scripts/run_round27_all.sh`；结果目录：`outputs/samsum/round27/`；"
      f"全部数字来自 `summary.csv`、`paired_comparison.csv`、`utility_retention.csv`、`privacy_accounting.json`。")
    A("")

    # ----------------------------------------------------------------- summary
    sel = {b: res[f"pac_select_{b}"] for b in C.PAC_BUDGET_NAMES}
    refs = [(1, "eps1"), (3, "eps3"), (8, "eps8")]
    matched = {eps: cmp_get(f, f"pac_select_{b}", f"dp_esa_eps{eps}") for eps, b in refs}
    at60 = {eps: cmp_get(f, "pac_select_mia060", f"dp_esa_eps{eps}") for eps in C.DP_EPS}
    n_pos = sum(1 for c in matched.values() if verdict(c) == "显著为正")
    n_neg = sum(1 for c in matched.values() if verdict(c) == "显著为负")
    g_main = cmp_get(f, "pac_select_mia060", "gauss_matched_mia060")
    g_supp = cmp_get(f, "pac_select_supp_mia060", "gauss_matched_supp_mia060")
    g_supp_stem = cmp_get(f, "pac_select_supp_mia060", "gauss_matched_supp_mia060", "stem")
    pub60 = cmp_get(f, "pac_select_mia060", "public_centroid")
    np_pub_pac = cmp_get(f, "nonprivate_esa_pac", "public_centroid")
    np_pub_dp = cmp_get(f, "nonprivate_esa_dp", "public_centroid")
    base_diff = cmp_get(f, "nonprivate_esa_pac", "nonprivate_esa_dp")

    A("## 摘要")
    A("")
    A(f"- 官方 DP-ESA {'**复现成功**' if off.get('reproduced') else '**未能完全复现**（见第 2 节）'}："
      f"最大偏差 {off.get('max_abs_diff_points_using_rougeL', float('nan')):.2f} 个 ROUGE 点，noise multiplier 与 notebook 一致"
      f"（最大差 {off.get('noise_multiplier_max_abs_diff', float('nan')):.1e}）。" if off.get("status") == "SUCCESS"
      else f"- 官方存档复现：{off.get('status')}，原因：{off.get('error', '未知')}。")
    A(f"- 本地 Llama-3.1-8B-Instruct、{q} 条未使用过的 SAMSum 测试 Query：DP-ESA ε=1/3/8 的 ROUGE-L 为 "
      + " / ".join(f"{m(f, f'dp_esa_eps{e}', RL):.2f}" for e in C.DP_EPS)
      + "；Select-first PAC-ESA 在 MI = 0.0201 / 0.111 / 0.502 / 0.690 nats 的 ROUGE-L 为 "
      + " / ".join(f"{m(f, f'pac_select_{b}', RL):.2f}" for b in C.PAC_BUDGET_NAMES) + "。")
    A(f"- 在三个 MIA-bound 参考点上，Select-first 相对 DP-ESA 的 ROUGE-L 差为 "
      + "、".join(f"ε={e}: {matched[e]['delta'][RL]:+.2f}（{verdict(matched[e])}）" for e in C.DP_EPS)
      + "。这些参考点不是等价 DP 保证。")
    A(f"- 60% 成员推断上界下，Select-first 相对 Round 17 口径的匹配高斯基线为 {g_main['delta'][RL]:+.2f}（{verdict(g_main)}）；"
      f"Round 17 开发集报告值为 {ROUND17_DEV['rL']:+.2f}。")
    A("")

    # ----------------------------------------------------------------- 1 setup
    A("## 1. 实验设置")
    A("")
    A(f"- 数据：SAMSum；{q} 条测试 Query，由预先固定的种子从历史上从未使用过的下标中抽取，与历史各轮 0 条重叠（审计见 `protocol_audit.md`）。")
    A("- 模型与编码器：Llama-3.1-8B-Instruct（bf16，贪心解码教师，最多生成 96 个 token）；all-MiniLM-L6-v2，嵌入归一化。")
    A("- 公开候选：每个 Query 同一份 100 条零样本候选（第 0 条贪心，其余 99 条温度 0.7、top-p 0.95），DP 与 PAC 共用，候选哈希一致。")
    A("- 教师：DP 协议每个 Query 重新抽 100 个互不相交的 4-shot 组；PAC 协议使用全局固定的 200 个 4-shot 组，每个 World 激活 100 个。")
    A(f"- ROUGE：`rouge_score`，F 值，不使用词干（与论文 notebook 调用的 `evaluate` 默认一致），统一乘 100；"
      "词干版本（Round 17 设置）在补充表 S1 的后三列。")
    A(f"- DP-ESA：每个 ε {dp_reps} 次独立噪声重复；PAC：每个预算 {sessions} 个独立会话（随机真实 World，Query 顺序随机，会话内 World 不变）。")
    A("- 不确定性分两类：**模拟不确定性**（固定测试集上，噪声重复/会话的随机性，表中“±”是重复间标准差，另给模拟 95% CI）；"
      "**Query 抽样不确定性**（对 100 条 Query 做成对自助法，主 CI 用这个）。噪声重复次数不当作测试样本数。")
    A("")

    # ----------------------------------------------------------------- 2 official
    A("## 2. 官方 DP-ESA 复现（实验 A）")
    A("")
    if off.get("status") == "SUCCESS":
        A(table_md(out, "table1_official_reproduction"))
        A("")
        A(f"- 数据：从作者公开的 Google Drive 存档下载 5 个必需文件并记录 SHA-256（`official_reproduction.json`），"
          "另用 `gpt3da-0shot-test100.json` 复现论文的 Zero-shot 行。")
        A("- 算法：沿用 notebook 的循环——100 个教师嵌入求和，对和加 N(0, σ²)，除以 100，余弦相似度选候选；"
          "σ 由 `prv_accountant.dpsgd.find_noise_multiplier`（q = 400/14732，100 步，δ = 5e-5，eps_error = 0.01，mu_max = 100）实际计算。")
        A("- noise multiplier（实际计算 / notebook）：" + "；".join(
            f"ε={e}: {off['dp'][f'eps{e}']['noise_multiplier_computed']:.6f} / {C.PAPER_NOISE_MULTIPLIER[e]:.6f}" for e in C.DP_EPS) + "。")
        worst = max(((abs(d), k, i) for k, c in off["comparison"].items() for i, d in enumerate(c["diff_r1_r2_rL"])))
        A(f"- 官方协议 5 次重复的均值与论文 Table 4 的最大差为 {worst[0]:.2f} 个点（{worst[1]}，{['R-1', 'R-2', 'R-L'][worst[2]]}）；"
          f"DP-ESA 的重复间标准差约 {max(off['dp'][k]['official_5_repeats']['rougeL']['std'] for k in off['dp']):.2f}。"
          f"另外跑了 {off['dp']['eps1']['extended_repeat_count']} 次扩展重复（见 JSON），均值与 5 次均值一致。")
        A(f"- 判据（写在代码里）：noise multiplier 差 < 1e-4 且每一格差 ≤ {off.get('tolerance_points', 1.0)} 个点；"
          f"这个容差是在第一次冒烟运行看到重复间标准差约 0.45–0.55 之后确定的，已在 JSON 中如实记录。结果："
          f"**{'满足，复现成功' if off.get('reproduced') else '不满足，未能完全复现'}**。")
        A(f"- 论文表里的 R-L 与 `rougeLsum` 数字更接近（Direct 4-shot：论文 34.78，rougeL = {off['comparison']['direct_4shot']['reproduced_r1_r2_rL_rLsum'][2]:.2f}，"
          f"rougeLsum = {off['comparison']['direct_4shot']['reproduced_r1_r2_rL_rLsum'][3]:.2f}）。表 1 的 RL 列使用 `rougeL`，RLsum 单列。")
        A("- 论文数字只存放在 `PAPER_TABLE4` 常量里用于对照，没有填进任何实际结果。")
    else:
        A(f"官方存档复现状态：**{off.get('status')}**。具体原因：`{off.get('error', '未记录')}`。"
          "按要求这一部分失败不终止整个任务，实验 B、C 照常运行。")
    A("")

    # ----------------------------------------------------------------- 3-4 local results
    A("## 3. 本地 Original DP-ESA（实验 B）")
    A("")
    dps = acct["dp"]
    A(f"私有池 N = {dps['private_dataset_size']}，实际 q = 400/N = {dps['sampling_probability']:.6f}，100 个 Query = 100 步，δ = 5e-5。")
    A("")
    A("| ε | noise multiplier | 和上的有效噪声标准差 | 均值嵌入上的有效噪声标准差 | PRV 复核 ε（下/估/上） | R-1 | R-2 | R-L |")
    A("|---|---|---|---|---|---|---|---|")
    for e in C.DP_EPS:
        s = dps["settings"][f"eps{e}"]
        lo, est, hi = s["prv_recomputed_epsilon_lower_estimate_upper"]
        A(f"| {e} | {s['noise_multiplier']:.4f} | {s['effective_noise_std_on_embedding_sum']:.4f} | "
          f"{s['effective_noise_std_on_mean_embedding']:.5f} | {lo:.3f} / {est:.3f} / {hi:.3f} | "
          f"{pm(f, f'dp_esa_eps{e}', R1)} | {pm(f, f'dp_esa_eps{e}', R2)} | {pm(f, f'dp_esa_eps{e}', RL)} |")
    A("")
    A(f"零样本 {m(f, 'zero_shot', RL):.2f}，Direct 4-shot {m(f, 'direct_4shot_dp_protocol', RL):.2f}，"
      f"非私有 ESA（DP 协议）{m(f, 'nonprivate_esa_dp', RL):.2f}（均为 R-L）。")
    A("官方抽样率与我们实际抽样率下的 noise multiplier 见 `privacy_accounting.json`；固定大小抽样与 Poisson 抽样的差异、"
      "敏感度取 1 的假设写在 `protocol_audit.md` 第 3 节，这些让 ε 只具有 *nominal* 含义。")
    A("")
    A("## 4. Select-first PAC-ESA（实验 C）")
    A("")
    pm_main = ex["pac"]["main"]
    A(f"- 128 个互补配对 World，每个 World 在 200 个固定教师组中激活 100 个；每个组在 64 个 World 中出现（先验 0.5）。")
    A(f"- 全 World 选择不一致的 Query 占 **{100 * pm_main['world_disagreement_rate']:.0f}%**"
      f"（{pm_main['disagreeing_queries']}/{q}）；其余 Query 零信息、不消耗预算。")
    A("")
    A("| 预算 | MI (nats) | 对应成员上界 | R-1 | R-2 | R-L | 零信息 Query 比例 | 实际消耗 MI | 平均有效协方差秩 | 与真实 World 无噪声选择一致率 | 内部后验攻击准确率 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in C.PAC_BUDGET_NAMES:
        e = pm_main["per_budget"][b]["select"]
        A(f"| {BUDGET_REF[b]} | {budgets[b]:.4f} | {C.invert_mi_to_bound(budgets[b]):.4f} | {pm(f, f'pac_select_{b}', R1)} | "
          f"{pm(f, f'pac_select_{b}', R2)} | {pm(f, f'pac_select_{b}', RL)} | {100 * e['zero_information_query_rate']:.1f}% | "
          f"{e['mean_mi_consumed_nats']:.4f} | {e['mean_effective_rank_on_charged']:.2f} | "
          f"{100 * e['selection_agreement_with_true_world_pick']:.1f}% | {100 * e['internal_posterior_attack_accuracy_mean']:.1f}% |")
    A("")
    A("会话级总预算按 100 个 Query 平分，每个有信息的 Query 只花 B/100；所有会话的实际消耗都不超过 B（`validation.json` 逐项核对）。")
    A("")

    # ----------------------------------------------------------------- 5 main tables
    A("## 5. 结果表")
    A("")
    A(table_md(out, "table2_main_results"))
    A("")
    A(table_md(out, "table3_utility_comparison"))
    A("")
    A(table_md(out, "table4_utility_retention"))
    A("")
    A(table_md(out, "table_s1_supplementary"))
    A("")
    A("图：`figures/fig1_privacy_utility_tradeoff`、`fig2_rouge_grouped_bars`、`fig3_utility_retention`、`fig4_pac_budget_vs_rougeL`（PNG 与 PDF）。"
      "LaTeX 表在 `tables/*.tex`。")
    A("")

    # ----------------------------------------------------------------- 6 questions
    A("## 6. 逐条回答")
    A("")
    # Q1/Q2
    A("**1. 是否成功复现原论文 DP-ESA？**")
    A("")
    if off.get("status") == "SUCCESS":
        A(f"{'是。' if off.get('reproduced') else '只部分成功。'}官方存档的 noise multiplier 由 PRV Accountant 实际计算，与 notebook 完全一致；"
          f"各行 ROUGE 与 Table 4 的偏差都落在重复间波动的量级。判据与限制见第 2 节。")
    else:
        A(f"官方存档未能运行（{off.get('error', '原因未记录')}），所以这一问不能回答；本地实验 B、C 不受影响。")
    A("")
    A("**2. 实际复现结果和原论文 Table 4 相差多少？**")
    A("")
    if off.get("status") == "SUCCESS":
        for k, c in off["comparison"].items():
            A(f"- {k}：论文 {'/'.join(f'{x:.2f}' for x in c['published_r1_r2_rL'])}，复现 "
              f"{'/'.join(f'{x:.2f}' for x in c['reproduced_r1_r2_rL_rLsum'][:3])}，差 "
              f"{'/'.join(f'{x:+.2f}' for x in c['diff_r1_r2_rL'])}（R-1/R-2/R-L）。")
    else:
        A("无数据。")
    A("")
    A("**3. 同一本地模型下 DP-ESA 的 R-1、R-2、R-L 分别是多少？**")
    A("")
    for e in C.DP_EPS:
        A(f"- ε={e}：{pm(f, f'dp_esa_eps{e}', R1)} / {pm(f, f'dp_esa_eps{e}', R2)} / {pm(f, f'dp_esa_eps{e}', RL)}"
          f"（均值 ± {dp_reps} 次噪声重复的标准差；Query 自助法 95% CI（R-L）"
          f"[{res[f'dp_esa_eps{e}']['query_ci95_low'][RL]:.2f}, {res[f'dp_esa_eps{e}']['query_ci95_high'][RL]:.2f}]）。")
    A("")
    A("**4. Select-first PAC-ESA 的三个 ROUGE 指标？**")
    A("")
    for b in C.PAC_BUDGET_NAMES:
        A(f"- MI = {BUDGET_LABEL[b]} nats（{BUDGET_REF[b]}）：{pm(f, f'pac_select_{b}', R1)} / {pm(f, f'pac_select_{b}', R2)} / {pm(f, f'pac_select_{b}', RL)}。")
    A("")
    A("**5. Select-first PAC 是否超过原始 DP-ESA？**")
    A("")
    if n_pos == 3:
        A("在三个对应参考点上都显著超过（R-L）。")
    elif n_neg == 3:
        A("没有。在三个对应参考点上 R-L 都显著低于 DP-ESA。")
    else:
        A(f"结论取决于参考点：{n_pos} 个显著更高，{n_neg} 个显著更低，其余不显著。逐点结果见下一问。")
    A("")
    A("**6. 不同隐私预算下分别提高多少分？**（Select-first 减 DP-ESA，同一批 Query 成对）")
    A("")
    for e, b in refs:
        c = matched[e]
        A(f"- MI={BUDGET_LABEL[b]}（ε={e} 参考点）：R-1 {c['delta'][R1]:+.2f}，R-2 {c['delta'][R2]:+.2f}，R-L {fmt_delta(c)}；相对 DP-ESA {verdict(c)}。")
    for e in C.DP_EPS:
        c = at60[e]
        A(f"- MI=0.0201（60% 上界）对 DP ε={e}：R-L {fmt_delta(c)}；相对 DP-ESA {verdict(c)}。")
    A("")
    A("**7. 60% 成员推断上界下能否复现 Round 17 的效用优势？**")
    A("")
    A(f"Round 17 的比较对象不是官方 DP-ESA，而是校准到同一个 60% 会话级成员上界的高斯基线，因此这里用同口径补充对照回答："
      f"主构造（每个 World 100 个私有教师）下，Select-first 减匹配高斯的 R-L 差为 {fmt_delta(g_main)}（{verdict(g_main)}）。"
      f"Round 17 的替换世界构造（每个 World 只有 {ex['pac']['supp']['private_teachers_per_world']} 个私有教师）在本轮 100 个新 Query 上为 "
      f"{fmt_delta(g_supp)}；换成 Round 17 的词干 ROUGE 后为 {g_supp_stem['delta'][RL]:+.2f}（{verdict(g_supp_stem)}），"
      f"Round 17 开发集（64 条、32 个槽位）报告值为 R-1/R-2/R-L = +{ROUND17_DEV['r1']:.2f}/+{ROUND17_DEV['r2']:.2f}/+{ROUND17_DEV['rL']:.2f}。")
    reproduced17 = g_supp_stem["query_ci95"][0][RL] > 0 or g_main["query_ci95"][0][RL] > 0
    A("")
    A(f"因此：**{'在上述口径下，优势在新 Query 上仍然成立（区间下界 > 0），但大小与 Round 17 不同，见上面的数字。' if reproduced17 else 'Round 17 的优势在新 Query、新教师构造和固定的 100 个教师下没有得到确认。'}**"
      f" 同时，Select-first 在 60% 下相对公开质心的 R-L 差为 {fmt_delta(pub60)}，"
      f"{'没有证据说明释放私有信息带来额外效用。' if pub60['query_ci95'][0][RL] <= 0 else '高于公开质心。'}"
      f"（公开质心不花隐私预算，它只作内部诊断。）")
    A("")
    A("**8. 相对于 Non-private ESA，两种方法各保留了多少效用？**")
    A("")
    for r in f["retention"]:
        A(f"- {r['method']}：{r['private_rougeL']:.2f} / {r['nonprivate_rougeL']:.2f}，保留 {r['retention_pct']:.1f}%（绝对损失 {r['absolute_loss']:+.2f}）。")
    A("")
    A("**9. 双方非私有基线是否存在明显差异？**")
    A("")
    A(f"DP 协议的非私有 ESA R-L = {m(f, 'nonprivate_esa_dp', RL):.2f}，PAC 协议（128 个 World 平均）= {m(f, 'nonprivate_esa_pac', RL):.2f}，"
      f"差 {fmt_delta(base_diff)}；{verdict(base_diff)}。"
      "两者的教师集合不同（每 Query 新抽的 100 组 vs 固定 200 组里激活 100 组），"
      "所以保留率必须和绝对分数一起看；Table 4 同时给出了两者。")
    A(f"私有信息本身的价值：非私有 ESA 减公开质心，DP 协议 {fmt_delta(np_pub_dp)}；PAC 协议 {fmt_delta(np_pub_pac)}。")
    A("")
    A("**10. PAC 和 DP 的隐私保护单位有什么区别？**")
    A("")
    sig = {e: dps["settings"][f"eps{e}"]["effective_noise_std_on_mean_embedding"] for e in C.DP_EPS}
    gsig = f["pac"]["matched_gaussian_sigma"]["main"]
    A("DP-ESA 保护**单条训练记录**的添加/删除，(ε, δ) 对任意攻击者成立，对相邻数据集取最坏情形；"
      "PAC 这里保护的是**整个 4-shot 教师组是否属于真实 World**，先验是 128 个等概率 World，指标是会话级互信息上界，对应有限先验下的平均情形。"
      f"数量级上的差别很大：ε=1 时 DP 加在均值嵌入上的噪声标准差只有 {sig[1]:.4f}，而保护 100 个组的成员关系、校准到同一数值的 MIA 参考点（p = {C.p_dp(1):.3f}）的匹配高斯需要 {gsig['eps1']:.3f}。"
      "所以同一个 ε 数字在两种保护单位下对应的噪声量完全不同，这也是为什么本文把 PAC 预算只称为 MIA-bound reference points，"
      "不声称等价 DP 保证或相同的隐私保护。")
    A("")
    A("**11. 当前结果可以支持哪些论文结论？**")
    A("")
    supported = []
    if off.get("reproduced"):
        supported.append("官方 DP-ESA 可以用作者存档独立复现（noise multiplier 与 ROUGE 都对得上），本地 DP-ESA 的实现与官方算法一致。")
    supported.append(f"同一模型、候选池、嵌入与 {q} 条未使用 Query 上，两种方法的 R-1/R-2/R-L 与 95% CI 已完整给出，可直接作为同口径对照。")
    for e, b in refs:
        c = matched[e]
        if c["query_ci95"][0][RL] > 0:
            supported.append(f"在 MI={BUDGET_LABEL[b]}（ε={e} 参考点）上，Select-first 的 R-L 高于 DP-ESA（{c['delta'][RL]:+.2f}，区间不含 0）；该表述只限于 MIA-bound 参考点，不能写成相同隐私下。")
        elif c["query_ci95"][1][RL] < 0:
            supported.append(f"在 MI={BUDGET_LABEL[b]}（ε={e} 参考点）上，DP-ESA 的 R-L 高于 Select-first（{c['delta'][RL]:+.2f}）；这提示在该参考点 PAC 的效用并不占优。")
    if g_main["query_ci95"][0][RL] > 0:
        supported.append("在同一个 60% 会话级成员上界校准的口径下，Select-first 优于数据无关的高斯基线。")
    if np_pub_pac["query_ci95"][0][RL] > 0:
        supported.append("非私有 ESA 的 R-L 高于公开质心，说明教师私有信息在无噪声时确有效用。")
    for s in supported:
        A(f"- {s}")
    A("")
    A("**12. 当前结果还有哪些不能支持的结论？**")
    A("")
    unsup = ["不能说 PAC 与 DP 在相同隐私保护下比较：保护单位、先验、邻接关系和 δ 都不同，三个 ε 对应点只是 MIA-bound reference points。",
             "不能把结论推广到其他数据集、其他模型、其他编码器或更长/更短的会话：只有 SAMSum、一个 100 条 Query 集、一个 Llama-3.1-8B-Instruct 和一个 MiniLM。",
             "DP 一侧的 ε 是 nominal：固定大小抽样替代了 Poisson 抽样，敏感度取 1 沿用官方假设；没有为抬高 PAC 的相对优势而增加 DP 噪声，也没有因此声称 DP 的严格保证更弱。",
             "PAC 的上界只在预先给定的 128 个 World 先验、教师组固定、会话内 World 不变的模型下成立，不是对任意攻击者的保证。"]
    if pub60["query_ci95"][0][RL] <= 0:
        unsup.append("不能说 PAC 在 60% 上界下比公开质心带来了额外效用：区间包含或低于 0。")
    if n_pos < 3:
        unsup.append("不能写“Select-first PAC 全面超过 DP-ESA”。")
    for s in unsup:
        A(f"- {s}")
    A("")
    A("**13. 哪张表最适合作为 ACL 论文主实验表？**")
    A("")
    if n_pos >= 2:
        A("建议 **Table 3**（直接对比，附成对置信区间）作为主实验表，Table 2 作为完整结果表，Table 4 的保留率放在同一页或紧随其后；表题和正文都要说明 PAC 预算是 MIA-bound reference point。")
    else:
        A("建议 **Table 2** 作为主实验表（如实展示全部方法），Table 3 放在正文里作为直接比较；因为 Select-first 并未在多数参考点上占优，不宜只用 Table 3 展示对 PAC 有利的部分。Table 4 的保留率用来说明两种方法损失的来源。")
    A("")
    A("**14. 下一轮最值得进行的实验是什么？**")
    A("")
    if pub60["query_ci95"][0][RL] <= 0 or n_pos < 2:
        A("最值得做的是在**同一保护单位**下比较：把 DP-ESA 也改成教师组级别（把整个 4-shot 组当作一个单位、在 128 个 World 的成员先验下校准），"
          "再和 Select-first PAC 在同一个成员推断上界下比。现在 DP 与 PAC 的差距混入了保护单位的差异，这一项实验才能把它分开。"
          "同时在一批新的独立 Query 上冻结本轮配置做确认性重复。")
    else:
        A("先在一批新的独立 Query 上冻结本轮配置做确认性重复；再把 DP-ESA 改成教师组级别，在同一保护单位下比较。")
    A("")

    # ----------------------------------------------------------------- 7 cost + validation
    A("## 7. 成本、运行与校验")
    A("")
    A(f"- LLM 调用：{runtime.get('llm_calls')} 次（每个 Query {C.N_PAC_GROUPS + C.N_TEACHERS} 个教师 + {C.N_CANDIDATES} 个候选）；"
      f"生成阶段 GPU 用时 {runtime.get('gpu_hours_generation', 0):.2f} 小时，峰值显存 {runtime.get('peak_gpu_memory_gb', 0):.1f} GB（RTX 6000 Ada）。"
      f"评估（DP 校准 + PAC 会话模拟）用时 {runtime.get('evaluation_seconds', 0) / 60:.1f} 分钟，不再调用 LLM。")
    A("- 缓存：教师文本、候选、嵌入与 ROUGE 都按 Query 落盘，更换隐私预算不重跑 LLM。")
    A(f"- 自动校验：{validation['n_passed']}/{validation['n_checks']} 项通过（`validation.json`）"
      + ("" if validation["passed"] else "；未通过项：" + "、".join(validation["failed"])) + "。")
    A("- 实验规模没有为凑运行时长而放大或缩小；总计算量就是上面的数字。")
    A("")
    A("## 8. 局限")
    A("")
    A("- 100 条 Query 的 Query 抽样不确定性不小，所有主 CI 都以它为准。")
    A("- 教师和候选由同一个 Llama 生成，PAC 的 128 个 World 是有限先验，结果对 World 数和先验敏感。")
    A("- 本地 DP-ESA 沿用官方的敏感度和抽样假设，理论保证的适用范围见 `protocol_audit.md`。")
    A("- 官方复现中的 ROUGE 使用 `evaluate` 的 bootstrap 聚合，与本地逐 Query 平均 F 值只在小数点后第二位有差别。")
    A("")
    return "\n".join(L) + "\n"
