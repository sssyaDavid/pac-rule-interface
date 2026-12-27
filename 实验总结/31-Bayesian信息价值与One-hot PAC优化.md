# 第 31 轮：Bayesian 信息价值与 One-hot PAC 优化

本轮是 Round 27 已查看 100 条 SAMSum Query 上的 existing-set exploratory study。未重新运行 Llama。主方法预先固定为 M5：VOI-optimized Bayesian PAC。

## 主结果

| 方法 | ROUGE-L | Decision Fidelity | Semantic Regret |
|---|---:|---:|---:|
| B0 Public Centroid | 28.2411 | 11.4531% | 0.017034 |
| B1 Non-private ESA | 29.7548 | 100.0000% | 0.000000 |
| B2 Mean-embedding PAC | 27.2940 | 1.3955% | 0.057981 |
| B3 Prior modal matched | 29.6881 | 87.0215% | 0.000103 |
| B4 Prior semantic matched | 29.8518 | 87.0085% | 0.000103 |
| M0 Original One-hot | 29.6076 | 64.4860% | 0.000785 |
| History MAP | 29.6936 | 87.0160% | 0.000103 |
| M1 Bayesian MAP | 29.6993 | 87.0130% | 0.000103 |
| M2 Entropy Bayesian | 29.7164 | 87.0280% | 0.000103 |
| M3 Margin Bayesian | 29.7249 | 87.0130% | 0.000103 |
| M4 VOI-weighted | 29.7089 | 87.0125% | 0.000103 |
| M5 VOI-optimized | 29.7451 | 87.1000% | 0.000103 |
| M6 Cross-query VOI | 29.6936 | 87.0355% | 0.000103 |
| M7 Semantic VOI | 29.7666 | 87.0215% | 0.000103 |
| M8 Bayesian Semantic | 29.7761 | 87.0230% | 0.000103 |

## Round 30 统计修正

- Full MAP - Prior MAP: -0.0085 percentage points, CI=[-0.0225, 0.0050], MC SE=0.0071
- Full MAP - History MAP: -0.0030 percentage points, CI=[-0.0170, 0.0100], MC SE=0.0069
- History MAP - Prior MAP: -0.0055 percentage points, CI=[-0.0125, 0.0010], MC SE=0.0035
- Correct→Correct=0.000000, Correct→Wrong=0.000470, Wrong→Correct=0.000440, Wrong→Wrong=0.000265
- Net gain=-0.000030, Full-History fidelity gap=-0.000030, match=True

## 统计比较

- C1 M1 vs M0 / fidelity: diff=0.225270, CI=[0.223215, 0.227240], Holm p=0.0007
- C2 M5 vs M1 / fidelity: diff=0.000870, CI=[0.000450, 0.001280], Holm p=0.0007
- C3 M5 vs prior_modal_matched / fidelity: diff=0.000785, CI=[0.000370, 0.001190], Holm p=0.0007
- C4 M5 vs M2 / fidelity: diff=0.000720, CI=[0.000290, 0.001135], Holm p=0.0016
- C5 M6 vs M5 / fidelity: diff=-0.000645, CI=[-0.001050, -0.000235], Holm p=0.0026
- C6 M7 vs M8 / rougeL: diff=-0.009524, CI=[-0.014519, -0.004498], Holm p=0.0007
- C7 M7 vs prior_semantic_matched / rougeL: diff=-0.085215, CI=[-0.088746, -0.081668], Holm p=0.0007

## VOI 诊断

Margin 与 VOI 的相关系数为 NA。Entropy 与 VOI 的相关系数为 NA。
VOI 接近 0 的 Query 数量为 100。

单 Query VOI 之和只是完整动态会话目标的近似，不是全局最优会话策略。Cross-query 分配使用了固定 Query 序列，属于 fixed-workload setting。

## 问题回答

1. Bayesian MAP 相对 Original One-hot PAC 的 fidelity 从 64.4860% 升到 87.0130%，差值 22.5270 percentage points。
2. 严格配对后，Full MAP 为 87.0130%，matched prior modal 为 87.0215%，History MAP 为 87.0160%。配对差距见上文统计修正。
3. VOI allocation 是否超过 Uniform：M5 fidelity=87.1000%，M1 fidelity=87.0130%。
4. VOI allocation 是否超过 Entropy：M5 fidelity=87.1000%，M2 fidelity=87.0280%。
5. VOI 优化是否超过原始 Bayesian MAP：比较 M5 与 M1。若差距接近 0，则本轮预算重分配没有提高 0-1 恢复率。
6. 若 Full MAP 与 matched prior 的差距仍然接近 0，则 60% 预算下真实 World 的加噪信息几乎没有额外决策价值。
7-8. Session length 结果：
- T=1: MAP=87.2300%, prior=87.0200%, gap=0.2100 percentage points
- T=5: MAP=87.1800%, prior=87.0100%, gap=0.1700 percentage points
- T=10: MAP=86.7600%, prior=86.7500%, gap=0.0100 percentage points
- T=25: MAP=87.3400%, prior=87.3000%, gap=0.0400 percentage points
- T=50: MAP=86.8700%, prior=86.8400%, gap=0.0300 percentage points
- T=100: MAP=86.6900%, prior=86.6700%, gap=0.0200 percentage points
9. Decision margin 与 VOI 的关系以相关系数 NA 为准，不预设方向。
10. 最值得分配预算的 Query，是 VOI 或 margin 权重较高且 winner 不唯一的 Query。具体预算见 allocations.json。
11. Cross-query VOI：M6 fidelity=87.0355%，M5 fidelity=87.1000%。
12. Semantic VOI：M7 ROUGE-L=29.7666，M8 ROUGE-L=29.7761，prior semantic ROUGE-L=29.8518。
13. 理论上界 sqrt(B/(2T))=0.010034，实测 Full-History fidelity 差=-0.000030。若实测低于上界，则与命题一致。该上界只约束当前观测的额外收益，不约束全部历史相对初始 prior 的收益。
14. 若 M5 没有稳定超过 M1 和 prior-only，论文主算法仍应是已经验证的 Bayesian MAP，而不是尚未带来增益的 VOI 分配。
15. 本轮新贡献是 VOI 定义、预算优化和理论上界。是否构成方法贡献，取决于 M5/M6/M7 是否超过 Round 30 的 Bayesian MAP 与 prior-only 对照。
16. 值得独立验证的结论，是 Bayesian MAP 能修复 noisy argmax，以及当前预算下 posterior 几乎不改变 prior decision。
17. 当前结果若仍不能超过 prior-only 对照，就不能单独支持 ACL 2027 主贡献。本轮仍是已查看样本上的探索。

