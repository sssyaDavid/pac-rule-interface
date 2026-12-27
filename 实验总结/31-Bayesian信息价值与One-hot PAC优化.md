# 第 31 轮：Bayesian 信息价值与 One-hot PAC 优化

本轮是 Round 27 已查看 100 条 SAMSum Query 上的 existing-set exploratory study。未重新运行 Llama。主方法预先固定为 M5：VOI-optimized Bayesian PAC。

## 主结果

| 方法 | ROUGE-1 | ROUGE-2 | ROUGE-L | Decision Fidelity | Exact-text Fidelity | Semantic Fidelity | Semantic Regret |
|---|---:|---:|---:|---:|---:|---:|---:|
| B0 Public Centroid | 36.1808 | 13.8262 | 28.2411 | 11.4531% | 11.4688% | 0.952125 | 0.017034 |
| B1 Non-private ESA | 38.7854 | 15.5634 | 29.7548 | 100.0000% | 100.0000% | 1.000000 | 0.000000 |
| B2 Mean-embedding PAC | 35.8258 | 12.6857 | 27.2940 | 1.3955% | 1.4020% | 0.899195 | 0.057981 |
| B3 Prior modal matched | 38.7318 | 15.5193 | 29.6881 | 87.0215% | 87.0340% | 0.995462 | 0.000103 |
| B4 Prior semantic matched | 38.8095 | 15.6380 | 29.8518 | 87.0085% | 87.0210% | 0.995466 | 0.000103 |
| M0 Original One-hot | 38.6413 | 15.6156 | 29.6076 | 64.4860% | 64.7550% | 0.986076 | 0.000785 |
| History MAP | 38.7344 | 15.5233 | 29.6936 | 87.0160% | 87.0285% | 0.995461 | 0.000103 |
| M1 Bayesian MAP | 38.7375 | 15.5305 | 29.6993 | 87.0130% | 87.0255% | 0.995460 | 0.000103 |
| M2 Entropy Bayesian | 38.7467 | 15.5504 | 29.7164 | 87.0280% | 87.0405% | 0.995464 | 0.000103 |
| M3 Margin Bayesian | 38.7518 | 15.5626 | 29.7249 | 87.0130% | 87.0255% | 0.995459 | 0.000103 |
| M4 VOI-weighted | 38.7571 | 15.5772 | 29.7340 | 87.1005% | 87.1130% | 0.995480 | 0.000102 |
| M5 VOI-optimized | 38.7631 | 15.5836 | 29.7451 | 87.1000% | 87.1125% | 0.995480 | 0.000103 |
| M6 Cross-query VOI | 38.7368 | 15.5399 | 29.6936 | 87.0355% | 87.0480% | 0.995465 | 0.000103 |
| M7 Semantic VOI | 38.7692 | 15.5770 | 29.7666 | 87.0215% | 87.0340% | 0.995465 | 0.000103 |
| M8 Bayesian Semantic | 38.7736 | 15.5833 | 29.7761 | 87.0230% | 87.0355% | 0.995467 | 0.000103 |

Exact prior modal fidelity over 128 worlds: 87.0469%.
Matched-session prior modal fidelity: 87.0215%.
Pipeline runtime: 187.4 s. Peak CPU memory: 1.099 GB. Privacy budget: B = 0.02013551355068882 nats.

## Round 30 统计修正

- Full MAP - Prior MAP: -0.0085 percentage points, CI=[-0.0225, 0.0050], MC SE=0.0071
- Full MAP - History MAP: -0.0030 percentage points, CI=[-0.0170, 0.0100], MC SE=0.0069
- History MAP - Prior MAP: -0.0055 percentage points, CI=[-0.0125, 0.0010], MC SE=0.0035
- Correct→Correct=0.000000, Correct→Wrong=0.000470, Wrong→Correct=0.000440, Wrong→Wrong=0.000265
- Net gain=-0.000030, Full-History fidelity gap=-0.000030, match=True

## 统计比较

- C1 M1 vs M0 / fidelity: diff=22.5270 percentage points, CI=[22.3215, 22.7240], Holm p=0.0007, session MC SE=0.1015, seed std=0.3750
- C2 M5 vs M1 / fidelity: diff=0.0870 percentage points, CI=[0.0450, 0.1280], Holm p=0.0007, session MC SE=0.0213, seed std=0.0299
- C3 M5 vs prior_modal_matched / fidelity: diff=0.0785 percentage points, CI=[0.0370, 0.1190], Holm p=0.0007, session MC SE=0.0208, seed std=0.0336
- C4 M5 vs M2 / fidelity: diff=0.0720 percentage points, CI=[0.0290, 0.1135], Holm p=0.0016, session MC SE=0.0217, seed std=0.0269
- C5 M6 vs M5 / fidelity: diff=-0.0645 percentage points, CI=[-0.1050, -0.0235], Holm p=0.0026, session MC SE=0.0208, seed std=0.0473
- C6 M7 vs M8 / rougeL: diff=-0.009524, CI=[-0.014519, -0.004498], Holm p=0.0007
- C7 M7 vs prior_semantic_matched / rougeL: diff=-0.085215, CI=[-0.088746, -0.081668], Holm p=0.0007

## VOI 诊断

在参考预算 B/T 下，256 次先验预测估计得到的 VOI 仅有 2 条 Query 大于 0。
Margin 与全预算 VOI(B) 的相关系数为 -0.5688。Entropy 与 VOI(B) 的相关系数为 0.4239。
Margin 与曲线最大 VOI 的相关系数为 -0.6557。Entropy 与曲线最大 VOI 的相关系数为 0.4591。
B/T 下 VOI 小于 1e-4 的 Query 数量为 99。全预算 B 下 VOI 大于 1e-4 的 Query 数量为 17。
H1：高 entropy 并不必然对应高 VOI。Query 40 的 entropy 最高，为 1.534，但曲线最大 VOI 只有 0.0059；Query 28、72、93 的 entropy 高于 0.81，曲线最大 VOI 为 0。
H2：较小的 posterior decision margin 与更高 VOI 同向。margin 与最大 VOI 的相关系数为负。最低 margin 的 Query 10 和 90 也是 P5 获得预算的 Query。
H3：在主实验每条 Query 预算 B/T 下，绝大多数 Query 的观测不能改变 prior MAP。

单 Query VOI 之和只是完整动态会话目标的近似，不是全局最优会话策略。Cross-query 分配使用了固定 Query 序列，属于 fixed-workload setting。

## 问题回答

1. Bayesian MAP 相对 Original One-hot PAC 的 fidelity 从 64.4860% 升到 87.0130%，差值 22.5270 percentage points。
2. 严格配对后，Full MAP 为 87.0130%，matched prior modal 为 87.0215%，History MAP 为 87.0160%，exact prior modal 为 87.0469%。Full MAP 减 matched prior 为 -0.0085 percentage points，95% CI [-0.0225, 0.0050]，区间跨过 0。
3. M5 的 fidelity 为 87.1000%，均匀预算 Bayesian MAP 为 87.0130%。M5 高于均匀预算。
4. M5 的 fidelity 为 87.1000%，Entropy Bayesian PAC 为 87.0280%。M5 高于 Entropy 分配。
5. M5 相对 M1 的 fidelity 差为 0.0870 percentage points，95% CI [0.0450, 0.1280]，Holm p=0.0007。差距方向为正，但幅度小于 0.1 个百分点。
6. 均匀预算下，Full MAP 没有超过 matched prior。M5 相对 matched prior 的差为 0.0785 percentage points，CI [0.0370, 0.1190]。私有 World 信息在均匀小预算下几乎没有决策价值；把预算集中到少数高 VOI Query 后，只出现很小的 fidelity 增益。
7. Session length 是限制单条 Query 信息价值的重要因素。T 增大时，每条 Query 分到的预算下降，当前观测更难改变 prior decision。
8. 各长度下 Bayesian MAP 相对 prior-only 的点估计：
- T=1, sessions=10000, query evaluations=10000: MAP=87.2300%, prior=87.0200%, gap=0.2100 pp, P5-prior=0.4300 pp
- T=5, sessions=2000, query evaluations=10000: MAP=87.1800%, prior=87.0100%, gap=0.1700 pp, P5-prior=0.1800 pp
- T=10, sessions=1000, query evaluations=10000: MAP=86.7600%, prior=86.7500%, gap=0.0100 pp, P5-prior=0.1300 pp
- T=25, sessions=400, query evaluations=10000: MAP=87.3400%, prior=87.3000%, gap=0.0400 pp, P5-prior=0.0800 pp
- T=50, sessions=200, query evaluations=10000: MAP=86.8700%, prior=86.8400%, gap=0.0300 pp, P5-prior=0.0900 pp
- T=100, sessions=100, query evaluations=10000: MAP=86.6900%, prior=86.6700%, gap=0.0200 pp, P5-prior=0.0700 pp
T=1 和 T=5 时，Bayesian MAP 的点估计高于 prior-only。T>=10 时，差距回到接近 0。T=100 的 session length 实验只有 100 个 session，点估计噪声大于主实验。
9. Decision margin 与全预算 VOI(B) 的相关系数为 -0.5688。margin 越小，VOI 通常越高，但关系不是充分条件。
10. P5 把预算集中到 Query [(10, 0.009765724072084078), (20, 0.004731845684411873), (90, 0.005335911090932538)]。这些 Query 的 p_max 低于 0.50，margin 较小。38 条 unanimous Query 和多数高共识 Query 不应分配预算。
11. Cross-query VOI 的 M6 fidelity 为 87.0355%，低于 M5 的 87.1000%。C5 差值为 -0.0645 percentage points。静态 cross-query 分配没有超过 P5。动态 online 版本未实现。
12. Semantic VOI 没有改善最终摘要质量。M7 ROUGE-L=29.7666，低于 M8 的 29.7761，也低于 prior semantic MBR 的 29.8518。
13. 理论上界 sqrt(B/(2T))=0.010034。主实验 Full-History fidelity 差=-0.000030，绝对值低于该上界，与命题一致。T=1 时上界为 0.100338，实测 Full-History 增益为 0.0021，同样低于上界。该上界只约束当前观测的额外收益。
14. 论文主算法仍应是 Bayesian MAP。M5 是预先登记的新分配方法，fidelity 有很小增益，但 ROUGE-L 仍低于 prior-only Semantic MBR，不能单独替代 Bayesian MAP 成为主方法。
15. 相对 Round 30，本轮新增了 VOI 定义、预算网格优化、会话长度分析和统计修正。方法上的新增益很小，主要新结论是：在 60% 会话预算和 T=100 时，单条 Query 的信息价值接近 0；缩短 session 或集中预算后，Bayesian 决策才会略高于 prior-only。
16. 值得在独立 SAMSum 和 DialogSum 上验证的结论有三条：Bayesian MAP 能修复 noisy argmax；均匀小预算下 MAP 与 prior-only 几乎重合；短 session 或高不确定性 Query 上才可能出现可测的私有信息收益。
17. 当前结果支持把 Bayesian MAP 作为已验证解码器，但不支持仅凭本轮已查看样本上的微小 VOI 增益作为 ACL 2027 主贡献。需要独立测试集，并且主指标不能只报告模拟 session 上的显著性。

