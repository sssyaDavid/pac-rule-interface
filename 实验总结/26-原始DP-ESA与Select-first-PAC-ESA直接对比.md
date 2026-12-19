# 第 27 轮：Original DP-ESA 与 Select-first PAC-ESA 的直接对比

> 编号说明：第 26 轮已被占用（`26-PAC与DP直接效用对比.md`），本轮自动使用下一个可用编号 27；按任务要求保留的报告文件名为 `26-原始DP-ESA与Select-first-PAC-ESA直接对比.md`（文件名沿用任务给出的 26，目录与正文编号均为 27）。

实验脚本：`samsum/round27_*.py`、`scripts/run_round27_all.sh`；结果目录：`outputs/samsum/round27/`；全部数字来自 `summary.csv`、`paired_comparison.csv`、`utility_retention.csv`、`privacy_accounting.json`。

## 摘要

- 官方 DP-ESA **复现成功**：最大偏差 0.56 个 ROUGE 点，noise multiplier 与 notebook 一致（最大差 1.6e-07）。
- 本地 Llama-3.1-8B-Instruct、100 条未使用过的 SAMSum 测试 Query：DP-ESA ε=1/3/8 的 ROUGE-L 为 29.67 / 29.73 / 29.73；Select-first PAC-ESA 在 MI = 0.0201 / 0.111 / 0.502 / 0.690 nats 的 ROUGE-L 为 29.62 / 29.62 / 29.62 / 29.62。
- 在三个 MIA-bound 参考点上，Select-first 相对 DP-ESA 的 ROUGE-L 差为 ε=1: -0.05（区间跨 0，不显著）、ε=3: -0.11（区间跨 0，不显著）、ε=8: -0.11（区间跨 0，不显著）。这些参考点不是等价 DP 保证。
- 60% 成员推断上界下，Select-first 相对 Round 17 口径的匹配高斯基线为 +3.23（显著为正）；Round 17 开发集报告值为 +9.51。

## 1. 实验设置

- 数据：SAMSum；100 条测试 Query，由预先固定的种子从历史上从未使用过的下标中抽取，与历史各轮 0 条重叠（审计见 `protocol_audit.md`）。
- 模型与编码器：Llama-3.1-8B-Instruct（bf16，贪心解码教师，最多生成 96 个 token）；all-MiniLM-L6-v2，嵌入归一化。
- 公开候选：每个 Query 同一份 100 条零样本候选（第 0 条贪心，其余 99 条温度 0.7、top-p 0.95），DP 与 PAC 共用，候选哈希一致。
- 教师：DP 协议每个 Query 重新抽 100 个互不相交的 4-shot 组；PAC 协议使用全局固定的 200 个 4-shot 组，每个 World 激活 100 个。
- ROUGE：`rouge_score`，F 值，不使用词干（与论文 notebook 调用的 `evaluate` 默认一致），统一乘 100；词干版本（Round 17 设置）在补充表 S1 的后三列。
- DP-ESA：每个 ε 1000 次独立噪声重复；PAC：每个预算 1000 个独立会话（随机真实 World，Query 顺序随机，会话内 World 不变）。
- 不确定性分两类：**模拟不确定性**（固定测试集上，噪声重复/会话的随机性，表中“±”是重复间标准差，另给模拟 95% CI）；**Query 抽样不确定性**（对 100 条 Query 做成对自助法，主 CI 用这个）。噪声重复次数不当作测试样本数。

## 2. 官方 DP-ESA 复现（实验 A）

**Table 1: Official DP-ESA reproduction from the authors' archive (davinci / ada-002 embeddings).**

| Method | Published R1 | Reproduced R1 | Published R2 | Reproduced R2 | Published RL | Reproduced RL | Reproduced RLsum |
|---|---|---|---|---|---|---|---|
| Zero-shot | 35.31 | 35.24 | 12.65 | 12.63 | 27.02 | 27.04 | 27.06 |
| DP-ESA eps=1 | 38.21 | 37.79 | 14.55 | 14.61 | 29.85 | 29.74 | 29.78 |
| DP-ESA eps=3 | 38.92 | 39.28 | 15.18 | 15.74 | 30.86 | 31.13 | 31.17 |
| DP-ESA eps=8 | 39.62 | 39.47 | 15.43 | 15.62 | 31.24 | 31.15 | 31.17 |
| Non-private ESA | 40.27 | 40.28 | 16.52 | 16.52 | 32.29 | 32.31 | 32.30 |
| Direct 4-shot | 43.32 | 43.33 | 19.08 | 19.07 | 34.78 | 34.78 | 34.78 |

- 数据：从作者公开的 Google Drive 存档下载 5 个必需文件并记录 SHA-256（`official_reproduction.json`），另用 `gpt3da-0shot-test100.json` 复现论文的 Zero-shot 行。
- 算法：沿用 notebook 的循环——100 个教师嵌入求和，对和加 N(0, σ²)，除以 100，余弦相似度选候选；σ 由 `prv_accountant.dpsgd.find_noise_multiplier`（q = 400/14732，100 步，δ = 5e-5，eps_error = 0.01，mu_max = 100）实际计算。
- noise multiplier（实际计算 / notebook）：ε=1: 1.271861 / 1.271861；ε=3: 0.787037 / 0.787037；ε=8: 0.548188 / 0.548188。
- 官方协议 5 次重复的均值与论文 Table 4 的最大差为 0.56 个点（dp_esa_eps3，R-2）；DP-ESA 的重复间标准差约 0.27。另外跑了 50 次扩展重复（见 JSON），均值与 5 次均值一致。
- 判据（写在代码里）：noise multiplier 差 < 1e-4 且每一格差 ≤ 1.0 个点；这个容差是在第一次冒烟运行看到重复间标准差约 0.45–0.55 之后确定的，已在 JSON 中如实记录。结果：**满足，复现成功**。
- 论文表里的 R-L 与 `rougeLsum` 数字更接近（Direct 4-shot：论文 34.78，rougeL = 34.78，rougeLsum = 34.78）。表 1 的 RL 列使用 `rougeL`，RLsum 单列。
- 论文数字只存放在 `PAPER_TABLE4` 常量里用于对照，没有填进任何实际结果。

## 3. 本地 Original DP-ESA（实验 B）

私有池 N = 14209，实际 q = 400/N = 0.028151，100 个 Query = 100 步，δ = 5e-5。

| ε | noise multiplier | 和上的有效噪声标准差 | 均值嵌入上的有效噪声标准差 | PRV 复核 ε（下/估/上） | R-1 | R-2 | R-L |
|---|---|---|---|---|---|---|---|
| 1 | 1.2997 | 1.2997 | 0.01300 | 0.985 / 0.995 / 1.005 | 38.70 ± 0.28 | 15.43 ± 0.27 | 29.67 ± 0.29 |
| 3 | 0.7967 | 0.7967 | 0.00797 | 2.983 / 2.993 / 3.004 | 38.81 ± 0.21 | 15.49 ± 0.23 | 29.73 ± 0.23 |
| 8 | 0.5535 | 0.5535 | 0.00554 | 7.983 / 7.994 / 8.005 | 38.81 ± 0.18 | 15.50 ± 0.19 | 29.73 ± 0.19 |

零样本 27.46，Direct 4-shot 30.77，非私有 ESA（DP 协议）29.78（均为 R-L）。
官方抽样率与我们实际抽样率下的 noise multiplier 见 `privacy_accounting.json`；固定大小抽样与 Poisson 抽样的差异、敏感度取 1 的假设写在 `protocol_audit.md` 第 3 节，这些让 ε 只具有 *nominal* 含义。

## 4. Select-first PAC-ESA（实验 C）

- 128 个互补配对 World，每个 World 在 200 个固定教师组中激活 100 个；每个组在 64 个 World 中出现（先验 0.5）。
- 全 World 选择不一致的 Query 占 **62%**（62/100）；其余 Query 零信息、不消耗预算。

| 预算 | MI (nats) | 对应成员上界 | R-1 | R-2 | R-L | 零信息 Query 比例 | 实际消耗 MI | 平均有效协方差秩 | 与真实 World 无噪声选择一致率 | 内部后验攻击准确率 |
|---|---|---|---|---|---|---|---|---|---|---|
| 60% bound | 0.0201 | 0.6000 | 38.65 ± 0.24 | 15.63 ± 0.21 | 29.62 ± 0.23 | 38.0% | 0.0125 | 1.98 | 64.6% | 51.0% |
| eps=1 ref | 0.1110 | 0.7311 | 38.65 ± 0.23 | 15.62 ± 0.21 | 29.62 ± 0.22 | 38.0% | 0.0688 | 1.98 | 65.7% | 51.8% |
| eps=3 ref | 0.5023 | 0.9526 | 38.66 ± 0.24 | 15.62 ± 0.21 | 29.62 ± 0.23 | 38.0% | 0.3114 | 1.98 | 68.8% | 54.1% |
| eps=8 ref | 0.6901 | 0.9997 | 38.67 ± 0.23 | 15.61 ± 0.21 | 29.62 ± 0.23 | 38.0% | 0.4279 | 1.98 | 69.5% | 54.5% |

会话级总预算按 100 个 Query 平分，每个有信息的 Query 只花 B/100；所有会话的实际消耗都不超过 B（`validation.json` 逐项核对）。

## 5. 结果表

**Table 2: SAMSum, local Llama-3.1-8B-Instruct, 100 unused test queries, ROUGE x100 (mean ± s.d. over noise repeats / sessions).**

| Method | Privacy budget | R-1 | R-2 | R-L |
|---|---|---|---|---|
| Zero-shot | none | 36.15 | 13.19 | 27.46 |
| Direct 4-shot ICL | none (non-private) | 39.22 | 16.36 | 30.77 |
| Non-private ESA (DP protocol) | none (non-private) | 38.72 | 15.50 | 29.78 |
| Non-private ESA (PAC protocol) | none (non-private) | 38.79 ± 0.15 | 15.56 ± 0.12 | 29.75 ± 0.16 |
| DP-ESA, eps=1 | eps=1, delta=5e-5 (record-level DP) | 38.70 ± 0.28 | 15.43 ± 0.27 | 29.67 ± 0.29 |
| DP-ESA, eps=3 | eps=3, delta=5e-5 (record-level DP) | 38.81 ± 0.21 | 15.49 ± 0.23 | 29.73 ± 0.23 |
| DP-ESA, eps=8 | eps=8, delta=5e-5 (record-level DP) | 38.81 ± 0.18 | 15.50 ± 0.19 | 29.73 ± 0.19 |
| Mean-embedding PAC-ESA | MI=0.0201 nats (60% bound) | 35.83 ± 0.61 | 12.68 ± 0.60 | 27.29 ± 0.59 |
| Select-first PAC-ESA MI=0.0201 (Ours) | MI=0.0201 nats (60% bound) | 38.65 ± 0.24 | 15.63 ± 0.21 | 29.62 ± 0.23 |
| Select-first PAC-ESA MI=0.111 (Ours) | MI=0.111 nats (eps=1 reference) | 38.65 ± 0.23 | 15.62 ± 0.21 | 29.62 ± 0.22 |
| Select-first PAC-ESA MI=0.502 (Ours) | MI=0.502 nats (eps=3 reference) | 38.66 ± 0.24 | 15.62 ± 0.21 | 29.62 ± 0.23 |
| Select-first PAC-ESA MI=0.690 (Ours) | MI=0.690 nats (eps=8 reference) | 38.67 ± 0.23 | 15.61 ± 0.21 | 29.62 ± 0.23 |

**Table 3: Select-first PAC-ESA minus original DP-ESA, paired on the same 100 queries. PAC MI values are MIA-bound reference points, not equivalent DP guarantees.**

| DP epsilon | PAC MI (nats) | DP R-L | PAC R-L | Delta R-1 | Delta R-2 | Delta R-L | 95% CI R-L (query bootstrap) | 95% CI R-L (simulation) |
|---|---|---|---|---|---|---|---|---|
| eps=1 | 0.111 (eps=1 ref) | 29.67 | 29.62 | -0.05 | +0.19 | -0.05 | [-0.35, +0.25] | [-0.08, -0.03] |
| eps=3 | 0.502 (eps=3 ref) | 29.73 | 29.62 | -0.15 | +0.13 | -0.11 | [-0.42, +0.22] | [-0.13, -0.09] |
| eps=8 | 0.690 (eps=8 ref) | 29.73 | 29.62 | -0.15 | +0.11 | -0.11 | [-0.46, +0.24] | [-0.13, -0.09] |
| eps=1 | 0.0201 (60% bound) | 29.67 | 29.62 | -0.05 | +0.20 | -0.05 | [-0.36, +0.25] | [-0.08, -0.03] |
| eps=3 | 0.0201 (60% bound) | 29.73 | 29.62 | -0.16 | +0.14 | -0.11 | [-0.43, +0.22] | [-0.13, -0.09] |
| eps=8 | 0.0201 (60% bound) | 29.73 | 29.62 | -0.16 | +0.13 | -0.12 | [-0.48, +0.26] | [-0.13, -0.10] |

**Table 4: Utility retention = private R-L / R-L of the non-private ESA of the same protocol x 100.**

| Method | Non-private R-L (own protocol) | Private R-L | Absolute utility loss | Utility retention (%) |
|---|---|---|---|---|
| DP-ESA eps=1 | 29.78 | 29.67 | +0.11 | 99.6 |
| DP-ESA eps=3 | 29.78 | 29.73 | +0.05 | 99.8 |
| DP-ESA eps=8 | 29.78 | 29.73 | +0.05 | 99.8 |
| Mean-embedding PAC-ESA MI=0.0201 | 29.75 | 27.29 | +2.46 | 91.7 |
| Select-first PAC-ESA MI=0.0201 | 29.75 | 29.62 | +0.14 | 99.5 |
| Select-first PAC-ESA MI=0.111 | 29.75 | 29.62 | +0.14 | 99.5 |
| Select-first PAC-ESA MI=0.502 | 29.75 | 29.62 | +0.13 | 99.6 |
| Select-first PAC-ESA MI=0.690 | 29.75 | 29.62 | +0.13 | 99.6 |

**Table S1: diagnostics and supplementary controls; last three columns use the Round 17 stemmed ROUGE setting.**

| Method | R-1 | R-2 | R-L | R-1 (stemmed) | R-2 (stemmed) | R-L (stemmed) |
|---|---|---|---|---|---|---|
| Public centroid (diagnostic) | 36.18 | 13.83 | 28.24 | 37.91 | 14.67 | 29.27 |
| Zero-shot, mean of 100 pool candidates | 35.73 | 12.64 | 27.08 | 37.30 | 13.32 | 28.06 |
| Direct 4-shot (PAC protocol teachers) | 39.09 | 16.32 | 30.67 | 40.62 | 17.05 | 31.66 |
| Non-private ESA (replacement worlds) | 38.81 ± 0.14 | 15.58 ± 0.15 | 29.77 ± 0.15 | 40.32 ± 0.13 | 16.25 ± 0.14 | 30.74 ± 0.15 |
| Matched-Gaussian ESA, 60% bound (Round 17 style) | 34.85 ± 0.60 | 11.81 ± 0.59 | 26.39 ± 0.59 | 36.41 ± 0.60 | 12.46 ± 0.60 | 27.35 ± 0.59 |
| Mean-embedding PAC-ESA MI=0.0201 | 35.83 ± 0.61 | 12.68 ± 0.60 | 27.29 ± 0.59 | 37.34 ± 0.61 | 13.36 ± 0.62 | 28.26 ± 0.60 |
| Matched-Gaussian ESA, eps=1 ref (Round 17 style) | 34.87 ± 0.59 | 11.82 ± 0.57 | 26.39 ± 0.57 | 36.42 ± 0.60 | 12.48 ± 0.58 | 27.35 ± 0.57 |
| Mean-embedding PAC-ESA MI=0.111 | 36.22 ± 0.60 | 13.07 ± 0.60 | 27.64 ± 0.61 | 37.74 ± 0.60 | 13.77 ± 0.62 | 28.63 ± 0.61 |
| Matched-Gaussian ESA, eps=3 ref (Round 17 style) | 34.95 ± 0.59 | 11.89 ± 0.59 | 26.46 ± 0.59 | 36.49 ± 0.59 | 12.53 ± 0.61 | 27.42 ± 0.59 |
| Mean-embedding PAC-ESA MI=0.502 | 36.86 ± 0.57 | 13.68 ± 0.55 | 28.22 ± 0.57 | 38.36 ± 0.56 | 14.41 ± 0.58 | 29.21 ± 0.57 |
| Matched-Gaussian ESA, eps=8 ref (Round 17 style) | 35.07 ± 0.60 | 12.01 ± 0.59 | 26.56 ± 0.60 | 36.62 ± 0.60 | 12.66 ± 0.61 | 27.51 ± 0.60 |
| Mean-embedding PAC-ESA MI=0.690 | 36.98 ± 0.56 | 13.85 ± 0.54 | 28.34 ± 0.56 | 38.48 ± 0.56 | 14.60 ± 0.55 | 29.33 ± 0.57 |
| Replacement-world Select-first MI=0.0201 | 38.72 ± 0.24 | 15.63 ± 0.22 | 29.75 ± 0.24 | 40.24 ± 0.24 | 16.35 ± 0.23 | 30.75 ± 0.25 |
| Replacement-world Matched-Gaussian, 60% bound | 34.83 ± 0.59 | 11.79 ± 0.58 | 26.36 ± 0.59 | 36.39 ± 0.59 | 12.44 ± 0.59 | 27.33 ± 0.59 |
| Replacement-world Select-first MI=0.111 | 38.74 ± 0.24 | 15.63 ± 0.21 | 29.76 ± 0.24 | 40.25 ± 0.25 | 16.35 ± 0.23 | 30.75 ± 0.25 |
| Replacement-world Matched-Gaussian, eps=1 ref | 34.87 ± 0.61 | 11.84 ± 0.60 | 26.40 ± 0.60 | 36.42 ± 0.61 | 12.48 ± 0.60 | 27.36 ± 0.60 |
| Replacement-world Select-first MI=0.502 | 38.74 ± 0.23 | 15.63 ± 0.22 | 29.74 ± 0.23 | 40.25 ± 0.24 | 16.33 ± 0.22 | 30.73 ± 0.24 |
| Replacement-world Matched-Gaussian, eps=3 ref | 34.88 ± 0.62 | 11.87 ± 0.61 | 26.42 ± 0.61 | 36.44 ± 0.62 | 12.52 ± 0.63 | 27.39 ± 0.61 |
| Replacement-world Select-first MI=0.690 | 38.73 ± 0.24 | 15.62 ± 0.22 | 29.73 ± 0.24 | 40.24 ± 0.24 | 16.32 ± 0.22 | 30.72 ± 0.24 |
| Replacement-world Matched-Gaussian, eps=8 ref | 35.06 ± 0.60 | 12.00 ± 0.60 | 26.56 ± 0.59 | 36.62 ± 0.61 | 12.65 ± 0.62 | 27.53 ± 0.60 |

图：`figures/fig1_privacy_utility_tradeoff`、`fig2_rouge_grouped_bars`、`fig3_utility_retention`、`fig4_pac_budget_vs_rougeL`（PNG 与 PDF）。LaTeX 表在 `tables/*.tex`。

## 6. 逐条回答

**1. 是否成功复现原论文 DP-ESA？**

是。官方存档的 noise multiplier 由 PRV Accountant 实际计算，与 notebook 完全一致；各行 ROUGE 与 Table 4 的偏差都落在重复间波动的量级。判据与限制见第 2 节。

**2. 实际复现结果和原论文 Table 4 相差多少？**

- zero_shot：论文 35.31/12.65/27.02，复现 35.24/12.63/27.04，差 -0.07/-0.02/+0.02（R-1/R-2/R-L）。
- dp_esa_eps1：论文 38.21/14.55/29.85，复现 37.79/14.61/29.74，差 -0.42/+0.06/-0.11（R-1/R-2/R-L）。
- dp_esa_eps3：论文 38.92/15.18/30.86，复现 39.28/15.74/31.13，差 +0.36/+0.56/+0.27（R-1/R-2/R-L）。
- dp_esa_eps8：论文 39.62/15.43/31.24，复现 39.47/15.62/31.15，差 -0.15/+0.19/-0.09（R-1/R-2/R-L）。
- nonprivate_esa：论文 40.27/16.52/32.29，复现 40.28/16.52/32.31，差 +0.01/+0.00/+0.02（R-1/R-2/R-L）。
- direct_4shot：论文 43.32/19.08/34.78，复现 43.33/19.07/34.78，差 +0.01/-0.01/+0.00（R-1/R-2/R-L）。

**3. 同一本地模型下 DP-ESA 的 R-1、R-2、R-L 分别是多少？**

- ε=1：38.70 ± 0.28 / 15.43 ± 0.27 / 29.67 ± 0.29（均值 ± 1000 次噪声重复的标准差；Query 自助法 95% CI（R-L）[27.15, 32.38]）。
- ε=3：38.81 ± 0.21 / 15.49 ± 0.23 / 29.73 ± 0.23（均值 ± 1000 次噪声重复的标准差；Query 自助法 95% CI（R-L）[27.19, 32.46]）。
- ε=8：38.81 ± 0.18 / 15.50 ± 0.19 / 29.73 ± 0.19（均值 ± 1000 次噪声重复的标准差；Query 自助法 95% CI（R-L）[27.21, 32.45]）。

**4. Select-first PAC-ESA 的三个 ROUGE 指标？**

- MI = 0.0201 nats（60% bound）：38.65 ± 0.24 / 15.63 ± 0.21 / 29.62 ± 0.23。
- MI = 0.111 nats（eps=1 ref）：38.65 ± 0.23 / 15.62 ± 0.21 / 29.62 ± 0.22。
- MI = 0.502 nats（eps=3 ref）：38.66 ± 0.24 / 15.62 ± 0.21 / 29.62 ± 0.23。
- MI = 0.690 nats（eps=8 ref）：38.67 ± 0.23 / 15.61 ± 0.21 / 29.62 ± 0.23。

**5. Select-first PAC 是否超过原始 DP-ESA？**

结论取决于参考点：0 个显著更高，0 个显著更低，其余不显著。逐点结果见下一问。

**6. 不同隐私预算下分别提高多少分？**（Select-first 减 DP-ESA，同一批 Query 成对）

- MI=0.111（ε=1 参考点）：R-1 -0.05，R-2 +0.19，R-L -0.05（相对 -0.2%，query 自助法 95% CI [-0.35, +0.25]，模拟 95% CI [-0.08, -0.03]）；相对 DP-ESA 区间跨 0，不显著。
- MI=0.502（ε=3 参考点）：R-1 -0.15，R-2 +0.13，R-L -0.11（相对 -0.4%，query 自助法 95% CI [-0.42, +0.22]，模拟 95% CI [-0.13, -0.09]）；相对 DP-ESA 区间跨 0，不显著。
- MI=0.690（ε=8 参考点）：R-1 -0.15，R-2 +0.11，R-L -0.11（相对 -0.4%，query 自助法 95% CI [-0.46, +0.24]，模拟 95% CI [-0.13, -0.09]）；相对 DP-ESA 区间跨 0，不显著。
- MI=0.0201（60% 上界）对 DP ε=1：R-L -0.05（相对 -0.2%，query 自助法 95% CI [-0.36, +0.25]，模拟 95% CI [-0.08, -0.03]）；相对 DP-ESA 区间跨 0，不显著。
- MI=0.0201（60% 上界）对 DP ε=3：R-L -0.11（相对 -0.4%，query 自助法 95% CI [-0.43, +0.22]，模拟 95% CI [-0.13, -0.09]）；相对 DP-ESA 区间跨 0，不显著。
- MI=0.0201（60% 上界）对 DP ε=8：R-L -0.12（相对 -0.4%，query 自助法 95% CI [-0.48, +0.26]，模拟 95% CI [-0.13, -0.10]）；相对 DP-ESA 区间跨 0，不显著。

**7. 60% 成员推断上界下能否复现 Round 17 的效用优势？**

Round 17 的比较对象不是官方 DP-ESA，而是校准到同一个 60% 会话级成员上界的高斯基线，因此这里用同口径补充对照回答：主构造（每个 World 100 个私有教师）下，Select-first 减匹配高斯的 R-L 差为 +3.23（相对 +12.2%，query 自助法 95% CI [+1.99, +4.51]，模拟 95% CI [+3.19, +3.26]）（显著为正）。Round 17 的替换世界构造（每个 World 只有 50 个私有教师）在本轮 100 个新 Query 上为 +3.39（相对 +12.8%，query 自助法 95% CI [+2.16, +4.65]，模拟 95% CI [+3.35, +3.43]）；换成 Round 17 的词干 ROUGE 后为 +3.42（显著为正），Round 17 开发集（64 条、32 个槽位）报告值为 R-1/R-2/R-L = +11.65/+6.59/+9.51。

因此：**在上述口径下，优势在新 Query 上仍然成立（区间下界 > 0），但大小与 Round 17 不同，见上面的数字。** 同时，Select-first 在 60% 下相对公开质心的 R-L 差为 +1.38（相对 +4.9%，query 自助法 95% CI [+0.24, +2.52]，模拟 95% CI [+1.36, +1.39]），高于公开质心。（公开质心不花隐私预算，它只作内部诊断。）

**8. 相对于 Non-private ESA，两种方法各保留了多少效用？**

- DP-ESA eps=1：29.67 / 29.78，保留 99.6%（绝对损失 +0.11）。
- DP-ESA eps=3：29.73 / 29.78，保留 99.8%（绝对损失 +0.05）。
- DP-ESA eps=8：29.73 / 29.78，保留 99.8%（绝对损失 +0.05）。
- Mean-embedding PAC-ESA MI=0.0201：27.29 / 29.75，保留 91.7%（绝对损失 +2.46）。
- Select-first PAC-ESA MI=0.0201：29.62 / 29.75，保留 99.5%（绝对损失 +0.14）。
- Select-first PAC-ESA MI=0.111：29.62 / 29.75，保留 99.5%（绝对损失 +0.14）。
- Select-first PAC-ESA MI=0.502：29.62 / 29.75，保留 99.6%（绝对损失 +0.13）。
- Select-first PAC-ESA MI=0.690：29.62 / 29.75，保留 99.6%（绝对损失 +0.13）。

**9. 双方非私有基线是否存在明显差异？**

DP 协议的非私有 ESA R-L = 29.78，PAC 协议（128 个 World 平均）= 29.75，差 -0.03（相对 -0.1%，query 自助法 95% CI [-0.48, +0.45]，模拟 95% CI [-0.05, +0.00]）；区间跨 0，不显著。两者的教师集合不同（每 Query 新抽的 100 组 vs 固定 200 组里激活 100 组），所以保留率必须和绝对分数一起看；Table 4 同时给出了两者。
私有信息本身的价值：非私有 ESA 减公开质心，DP 协议 +1.54（相对 +5.4%，query 自助法 95% CI [+0.35, +2.78]，模拟 95% CI [+1.54, +1.54]）；PAC 协议 +1.51（相对 +5.4%，query 自助法 95% CI [+0.28, +2.75]，模拟 95% CI [+1.49, +1.54]）。

**10. PAC 和 DP 的隐私保护单位有什么区别？**

DP-ESA 保护**单条训练记录**的添加/删除，(ε, δ) 对任意攻击者成立，对相邻数据集取最坏情形；PAC 这里保护的是**整个 4-shot 教师组是否属于真实 World**，先验是 128 个等概率 World，指标是会话级互信息上界，对应有限先验下的平均情形。数量级上的差别很大：ε=1 时 DP 加在均值嵌入上的噪声标准差只有 0.0130，而保护 100 个组的成员关系、校准到同一数值的 MIA 参考点（p = 0.731）的匹配高斯需要 7.017。所以同一个 ε 数字在两种保护单位下对应的噪声量完全不同，这也是为什么本文把 PAC 预算只称为 MIA-bound reference points，不声称等价 DP 保证或相同的隐私保护。

**11. 当前结果可以支持哪些论文结论？**

- 官方 DP-ESA 可以用作者存档独立复现（noise multiplier 与 ROUGE 都对得上），本地 DP-ESA 的实现与官方算法一致。
- 同一模型、候选池、嵌入与 100 条未使用 Query 上，两种方法的 R-1/R-2/R-L 与 95% CI 已完整给出，可直接作为同口径对照。
- 在同一个 60% 会话级成员上界校准的口径下，Select-first 优于数据无关的高斯基线。
- 非私有 ESA 的 R-L 高于公开质心，说明教师私有信息在无噪声时确有效用。

**12. 当前结果还有哪些不能支持的结论？**

- 不能说 PAC 与 DP 在相同隐私保护下比较：保护单位、先验、邻接关系和 δ 都不同，三个 ε 对应点只是 MIA-bound reference points。
- 不能把结论推广到其他数据集、其他模型、其他编码器或更长/更短的会话：只有 SAMSum、一个 100 条 Query 集、一个 Llama-3.1-8B-Instruct 和一个 MiniLM。
- DP 一侧的 ε 是 nominal：固定大小抽样替代了 Poisson 抽样，敏感度取 1 沿用官方假设；没有为抬高 PAC 的相对优势而增加 DP 噪声，也没有因此声称 DP 的严格保证更弱。
- PAC 的上界只在预先给定的 128 个 World 先验、教师组固定、会话内 World 不变的模型下成立，不是对任意攻击者的保证。
- 不能写“Select-first PAC 全面超过 DP-ESA”。

**13. 哪张表最适合作为 ACL 论文主实验表？**

建议 **Table 2** 作为主实验表（如实展示全部方法），Table 3 放在正文里作为直接比较；因为 Select-first 并未在多数参考点上占优，不宜只用 Table 3 展示对 PAC 有利的部分。Table 4 的保留率用来说明两种方法损失的来源。

**14. 下一轮最值得进行的实验是什么？**

最值得做的是在**同一保护单位**下比较：把 DP-ESA 也改成教师组级别（把整个 4-shot 组当作一个单位、在 128 个 World 的成员先验下校准），再和 Select-first PAC 在同一个成员推断上界下比。现在 DP 与 PAC 的差距混入了保护单位的差异，这一项实验才能把它分开。同时在一批新的独立 Query 上冻结本轮配置做确认性重复。

## 7. 成本、运行与校验

- LLM 调用：40000 次（每个 Query 300 个教师 + 100 个候选）；生成阶段 GPU 用时 2.95 小时，峰值显存 28.1 GB（RTX 6000 Ada）。评估（DP 校准 + PAC 会话模拟）用时 4.9 分钟，不再调用 LLM。
- 缓存：教师文本、候选、嵌入与 ROUGE 都按 Query 落盘，更换隐私预算不重跑 LLM。
- 自动校验：23/23 项通过（`validation.json`）。
- 实验规模没有为凑运行时长而放大或缩小；总计算量就是上面的数字。

## 8. 局限

- 100 条 Query 的 Query 抽样不确定性不小，所有主 CI 都以它为准。
- 教师和候选由同一个 Llama 生成，PAC 的 128 个 World 是有限先验，结果对 World 数和先验敏感。
- 本地 DP-ESA 沿用官方的敏感度和抽样假设，理论保证的适用范围见 `protocol_audit.md`。
- 官方复现中的 ROUGE 使用 `evaluate` 的 bootstrap 聚合，与本地逐 Query 平均 F 值只在小数点后第二位有差别。

