# 第 20 轮：DialogSum 无噪声 G1 关卡

脚本 `samsum/run_esa_dialogsum_g1.py`，汇总 `outputs/samsum/esa_dialogsum_g1/summary.json`，表在同目录的 `table.md`。模型是 Llama-3.1-8B-Instruct，编码器是 MiniLM。私有示范来自 DialogSum 训练集，公开替换示范来自 SAMSum 训练集；评估使用种子 73 从 DialogSum validation 固定选择的 100 条对话，测试集没有使用。每题有 32 个私有 teacher、32 个公开替换 teacher、512 个互补 world，以及各 100 条格式化零样本和公开 few-shot 候选。

这一轮只做无噪声关卡，不运行 PAC 或 DP。G1 的 treatment 是混合 replacement world 的无噪声 ESA。它必须比普通零样本、格式化零样本和公开 few-shot 质心中数据集均值最高的一组至少高 2.00 ROUGE-L，而且题目配对 bootstrap 区间下界高于 0。

| 方法 | ROUGE-1 | ROUGE-2 | ROUGE-L | speaker-normalized ROUGE-L |
|---|---:|---:|---:|---:|
| 普通零样本 | 29.76 | 10.99 | 23.67 | 23.65 |
| 格式化零样本 | 32.67 | 11.64 | 25.26 | 25.83 |
| 公开 few-shot 质心 | 33.78 | 12.07 | 26.23 | 26.75 |
| 公开 teacher ESA | 33.95 | 12.49 | 26.56 | 27.00 |
| replacement-world ESA | 33.77 | 12.33 | 26.20 | 26.65 |
| 全私有 ESA | 34.23 | 12.21 | 26.57 | 27.02 |
| 共识后公开回退 | 33.78 | 12.07 | 26.23 | 26.75 |
| 直接私有 4-shot | 25.92 | 7.41 | 20.05 | 20.52 |
| 公开池 oracle | 42.96 | 20.49 | 37.81 | 38.35 |

G1 失败。最强门槛基线是公开 few-shot 质心。replacement-world ESA 减它是 −0.03 ROUGE-L，95% 配对区间 [−0.71, +0.62]。speaker-normalized 诊断也是 −0.10，区间 [−0.82, +0.58]。全私有 ESA 减公开 teacher ESA 只有 +0.01，区间 [−1.06, +1.09]。100 条题里没有共识题，world 选择的平均支持数是 6.12。

候选池 oracle 比公开质心高 11.57 个百分点，说明候选池里存在更好的摘要；问题是私有 DialogSum teacher 的平均嵌入没有提供稳定优于公开排序的信息。因此按预设关卡停在这里，不接 PAC 或 DP 噪声，也不打开 DialogSum 测试集。
