# 第 29 轮：面向决策效用的 PAC 隐私聚合优化

本轮是在 Round 27 已使用的 100 条 SAMSum Query 上的探索性研究，不是新的独立确认实验。未重新运行 Llama 推理。

## 1. 本轮研究动机

已有主实验比较了 Non-private ESA、Mean-embedding PAC 和 Select-first One-hot PAC。Round 28 的 2000 次会话复现得到：Public Centroid 28.24，Non-private ESA 29.75，Mean-embedding PAC 27.30，Select-first PAC 29.62。Zhu et al. (2026) 已经使用 One-hot prediction 加 PAC Gaussian noise，因此本轮不再把 One-hot 编码本身当作新贡献。核心问题是：最小化嵌入扰动是否必然保持下游候选决策效用，以及隐私机制能否在同一信息预算下直接优化候选选择效用。

## 2. 原始 ESA 的不足

Non-private ESA 直接使用真实 World 的教师平均嵌入选择候选，ROUGE-L 为 29.75，但它泄露真实参与集合。Mean-embedding PAC 在连续嵌入上加各向同性校准噪声，主指标 ROUGE-L 降到 27.30，说明嵌入空间的均方扰动与候选排序损失并不等价。

## 3. One-hot PAC 与已有研究的关系

Select-first PAC 先做无噪声候选选择，再对 One-hot 向量做 PAC 高斯校准。这一表示与 Zhu et al. (2026) 的 One-hot prediction 路线同属已有强基线。本轮把它作为 M2，而不是新算法。

## 4. 新方法流程

Decision-Aware Margin PAC 保留连续教师平均嵌入，用公开先验分数构造 margin 权重矩阵 W，在协方差支撑子空间上求解最小化 Tr(W Sigma) 且满足 0.5 Tr(C Sigma^{-1}) <= b 的高斯噪声。主超参数预先固定为 eta=0.001、tau=0.02。

Exact Candidate Projection PAC 先把所有 World 的平均嵌入投影到候选差分空间，再重新做 PAC 协方差校准。截断投影单独报告无噪声排序一致率，不视为严格保持原始决策。

Utility-Optimized Discrete Selection 直接优化 P(J=j|S=s)，在互信息不超过 b 的约束下最大化教师对齐效用。主版本是静态通道；后验自适应版本只作为额外实验。

## 5. 数学推导与隐私保证

会话成员推断成功率上界为 60%。信息预算 B = ln(2) - h(0.60) = 0.02013551355068882 nats，T=100，均匀分配 b=B/T。该上界不是 DP epsilon。静态机制在给定 S 和观察者信息 F 后，各 Query 输出条件独立，因此 I(S; J_1,...,J_T | F) <= sum_t I(S; J_t | F) <= B。动态 PAC 沿用原有后验更新，并按条件互信息记账。详细区分见 mathematical_notes.md。

## 6. 实验设置

数据集 SAMSum，生成模型 Llama 3.1 8B Instruct，编码器 all-MiniLM-L6-v2，嵌入维度 384，100 条评价 Query，每题 100 个公开候选，200 个固定私有示范组，每组 4 条示范，128 个可能 World，每个 World 激活 100 组，64 对互补 World。同一会话内所有 Query 使用同一个真实 World。候选排序约定为内积 <m(s), c_j>。

## 7. 主实验结果

| 方法 | ROUGE-L | Decision Fidelity | Semantic Fidelity | Semantic Regret |
|---|---:|---:|---:|---:|
| Public Centroid | 28.2411 | 0.1145 | 0.9521 | 0.017034 |
| Non-private ESA | 29.7548 | 1.0000 | 1.0000 | 0.000000 |
| Independent World | 29.7558 | 0.8192 | 0.9935 | 0.000222 |
| Modal Winner | 29.6881 | 0.8705 | 0.9955 | 0.000104 |
| Max Expected Utility | 29.6881 | 0.8705 | 0.9955 | 0.000104 |
| M1 Mean-embedding PAC dynamic | 27.3042 | 0.0138 | 0.8991 | 0.058033 |
| M1 static | 27.2899 | 0.0136 | 0.8989 | 0.058155 |
| M2 Select-first PAC dynamic | 29.6160 | 0.6433 | 0.9859 | 0.000796 |
| M2 static | 29.6112 | 0.6461 | 0.9861 | 0.000785 |
| M3 Decision-Aware Margin PAC | 27.1572 | 0.0186 | 0.9003 | 0.057276 |
| M4 Exact Projection PAC | 27.2686 | 0.0141 | 0.8994 | 0.057759 |
| M5 Discrete teacher alignment | 29.6883 | 0.8498 | 0.9955 | 0.000104 |
| M5 winner-only | 29.6883 | 0.8660 | 0.9955 | 0.000104 |

完整数字见 `outputs/samsum/round29/tables/`。

## 8. 统计显著性

主比较使用 Query 级配对 bootstrap，10000 次重采样，并做 Holm 校正。模拟会话不是独立 NLP 测试样本。

- M3 vs M1: mean regret diff=-0.000757, CI=[-0.001652, 0.000153], Holm p=0.0493
- M4 vs M1: mean regret diff=-0.000274, CI=[-0.000537, -0.000012], Holm p=0.0394
- M5 vs M1: mean regret diff=-0.057929, CI=[-0.062706, -0.053382], Holm p=0.0005
- M5 vs M2: mean regret diff=-0.000692, CI=[-0.000884, -0.000522], Holm p=0.0005
- M5 vs maxeu: mean regret diff=-0.000000, CI=[-0.000000, -0.000000], Holm p=0.0005

## 9. 隐私预算扫描

扫描档位为 51%、55%、60%、65%、70%、80%、90%、95%、99%，预算按 B(a)=ln(2)-h(a) 重算。结果见 Table 4 与图 1–3。

## 10. 非胜出候选分析

全候选离散选择的非胜出候选返回率为 0.0241，Semantic Regret 为 0.000104；仅 Winner Set 时 Semantic Regret 为 0.000104。

## 11. 实际 World 信息收益

Independent World、Modal Winner、Uniform Winners 和 Maximum Expected Utility 可以使用完整教师缓存和 World 统计，但不根据真实秘密 World 改变输出分布。它们是 actual-world-independent controls，不是 public-only baselines。
Independent World 的 ROUGE-L 为 29.7558，Non-private ESA 为 29.7548，差值 0.0009。

## 12. 失败案例和原因

连续均值嵌入上的 PAC 噪声仍然很大。M1 的 Decision Fidelity 只有 0.0138，Semantic Regret 为 0.058033，ROUGE-L 为 27.3042。Decision-Aware Margin PAC 把 regret 降到 0.057276，但 ROUGE-L 降到 27.1572；它没有把连续发布重新变成可靠的候选决策。Exact Projection 的无噪声排序一致率为 1.0000，但加噪后的 ROUGE-L 为 27.2686，与静态 Mean PAC 的 27.2899 几乎相同。投影去掉了不影响排序的方向，却没有去掉候选分数本身对 World 变化的敏感度。

截断投影不能保持原始决策。维度 2、4、8、16、32、64 的无噪声排序一致率分别约为 0.021、0.054、0.111、0.263、0.384、0.707。

M5 的 regret 与 Maximum Expected Utility 只相差约 3.5e-8。这个差值在配对 bootstrap 中区间不含 0，但数值上可以忽略。在 60% 主预算下，离散优化几乎退化为不看真实 World 的最大期望效用选择。非胜出候选被返回的比例为 0.0241，但全候选与 winner-only 的 regret 和 ROUGE-L 相同。

BERTScore 未运行：本机没有预先缓存的默认 BERTScore 模型，本轮语义保真度使用与任务相同的 MiniLM 候选余弦，不把它标成独立评价模型。后验自适应离散选择因运行时间过长而停止，没有报告效用数字。DP-ESA ε=1 仅作为 Round 28 参考结果，ROUGE-L 为 29.6721，不进入同 PAC 预算的理论比较。

## 13. 创新性分析

见 `outputs/samsum/round29/related_work_audit.md`。本轮不把 Rate-Distortion 或 One-hot PAC 本身称为新方法。可能的新贡献是：在同一 PAC 信息预算下，把候选排序几何和离散选择效用直接写入机制设计，并报告 Decision Fidelity 与 Semantic Regret。

## 14. 当前结果是否支持 ACL 投稿

当前分析使用已经查看过的 100 条 Query，只能作为 existing-set exploratory study。主结果还不支持直接 ACL 投稿：Decision-Aware PAC 和 Projection PAC 没有改善连续均值发布，离散优化又几乎退化为零信息对照。需要未使用测试样本上的独立确认，以及更依赖私有示范的任务。

## 15. 下一轮建议

若离散效用优化或决策感知噪声在本轮显示出稳定的 regret 优势，下一轮应冻结机制，在未使用的 SAMSum Query 上确认。若优势消失，应转向效用函数与 ROUGE 不一致的诊断，而不是继续调测试集超参数。

## 预先登记问题的回答

Q1. 最小化 embedding MSE 不能同时最小化候选决策损失。Mean-embedding PAC 的 Decision Fidelity 为 0.0138，Semantic Regret 为 0.058033，ROUGE-L 为 27.3042；同一预算下 Select-first PAC 的 regret 为 0.000796，ROUGE-L 为 29.6160。嵌入扰动目标和候选决策目标在这批数据上明显分离。

Q2. Decision-Aware Margin PAC 没有稳定优于原始 Mean-embedding PAC。相对动态 M1，regret 差为 -0.000757，95% CI 为 [-0.001652, 0.000153]，区间跨过 0。ROUGE-L 从 27.3042 降到 27.1572。主指标上的小幅 regret 变化不足以支持该方法更好。

Q3. 精确候选差分投影在无噪声时保持了全部排名，一致率为 1.0000。加噪后 regret 为 0.057759，ROUGE-L 为 27.2686，没有改善隐私效用。投影解决的是表示冗余，不是这批 Query 上的决策噪声问题。

Q4. 直接优化候选返回概率在主指标 Semantic Regret 上优于 One-hot Gaussian PAC：M5 为 0.000104，M2 为 0.000796。M5 的 ROUGE-L 为 29.6883，M2 为 29.6160。但 M5 与 Maximum Expected Utility 的 regret 几乎相同，因此这个优势主要来自改用低信息、近乎 World 无关的选择，而不是来自更有效地使用真实 World。

Q5. 允许返回从未胜出的候选没有进一步改善隐私效用。全候选非胜出返回率为 0.0241，但 regret 和 ROUGE-L 与 winner-only 相同，均为 0.000104 和 29.6883。本轮结果不支持“从未胜出的折中候选在紧预算下更优”这一假设。

Q6. 知道实际 World 对最终 ROUGE-L 的额外帮助很小。Non-private ESA 为 29.7548，Independent World 为 29.7558，Maximum Expected Utility 和 Modal Winner 为 29.6881。真实 World 能把 Decision Fidelity 提到 1，但对这 100 条 Query 的摘要 ROUGE 几乎没有额外收益。Independent World 的条件互信息为 0，其期望 ROUGE-L 与 Non-private ESA 的差为 0.0009。

Q7. 自适应预算分配没有降低主指标 Semantic Regret。四种分配的 regret 都是 0.000104。Uncertainty allocation 和 utility-aware allocation 的 ROUGE-L 分别为 29.7286 和 29.7125，高于均匀分配的 29.6883，但这不是预先登记的主指标，而且分配是在固定全会话 Query 集合上的 offline allocation。

Q8. 在相同 60% PAC 预算下，预先登记主方法中 Semantic Regret 最低的是 M5，regret=0.000104，ROUGE-L=29.6883。它与不使用真实 World 的 Maximum Expected Utility 基本重合。若同时看 ROUGE-L，Non-private ESA 和 Independent World 仍略高，但它们不是同一类认证发布机制。

Q9. 相对于 Zhu et al. (2026)，本轮有明确的问题区别：研究对象是生成式候选选择，并比较了决策感知噪声、候选差分投影和互信息约束通道。但本轮没有得到一个既明显使用隐私预算、又稳定超过强零信息对照的新机制。因此现在还不能把探索性结果写成已经确立的新贡献。

Q10. 目前最值得继续的方向，是解释为什么真实 World 对 ROUGE 几乎无增益，以及为什么连续均值 PAC 的决策保真度接近随机。若要发展成 ACL 论文，需要在未使用测试样本上确认：低信息选择是否已经达到该任务的效用上限，以及是否存在真正依赖私有示范、且能被决策感知机制保留的效用。

