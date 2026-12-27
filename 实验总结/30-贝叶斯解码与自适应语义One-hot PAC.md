# 第 30 轮：贝叶斯解码与自适应语义 One-hot PAC

本轮是在 Round 27 已使用的 100 条 SAMSum Query 上的 existing-set exploratory study。未重新运行 Llama 推理。主方法预先固定为 M5：Entropy Budget + Bayesian Semantic MBR。

## 设置

SAMSum，Llama-3.1-8B-Instruct，all-MiniLM-L6-v2，100 条 Query，每题 100 个公开候选，128 个 World。会话成员推断上界 60%，B = 0.02013551355068882 nats。主实验 5 个种子，每个种子 400 个 sessions，共 2000 sessions。该上界不是 DP epsilon。

Modal Winner、Maximum Expected Utility 和 prior-only Semantic MBR 可以使用全部 World 的统计，但不能访问当前真实 World。它们是 actual-world-independent controls，不是 public-only 方法。

## 主结果

| 方法 | ROUGE-L | Decision Fidelity | Semantic Regret | Semantic Loss |
|---|---:|---:|---:|---:|
| Public Centroid | 28.2411 | 0.1145 | 0.017034 | 0.047875 |
| Non-private ESA | 29.7548 | 1.0000 | 0.000000 | -0.000000 |
| Mean-embedding PAC | 27.2856 | 0.0136 | 0.058193 | 0.101079 |
| M0 Original One-hot PAC | 29.6106 | 0.6460 | 0.000790 | 0.013934 |
| Modal Winner | 29.6881 | 0.8705 | 0.000104 | 0.004529 |
| Max Expected Utility | 29.6881 | 0.8705 | 0.000104 | 0.004529 |
| Independent World | 29.7506 | 0.8179 | 0.000224 | 0.006511 |
| History-only MAP | 29.6946 | 0.8709 | 0.000104 | 0.004516 |
| M1 Bayesian MAP | 29.7004 | 0.8709 | 0.000104 | 0.004515 |
| M2a Active + noisy | 29.6168 | 0.6483 | 0.000784 | 0.013844 |
| M2b Entropy + noisy | 29.6144 | 0.6456 | 0.000791 | 0.013954 |
| M3a Active + MAP | 29.7070 | 0.8709 | 0.000104 | 0.004516 |
| M3b Entropy + MAP | 29.7173 | 0.8708 | 0.000104 | 0.004515 |
| M4 Semantic MBR | 29.7762 | 0.8709 | 0.000104 | 0.004512 |
| M5 Full method | 29.7741 | 0.8709 | 0.000104 | 0.004510 |
| M6 Expected ESA | 29.6999 | 0.8710 | 0.000104 | 0.004514 |
| Prior-only Semantic MBR | 29.8518 | 0.8702 | 0.000104 | 0.004529 |

## 统计比较

Query 级配对 bootstrap，10000 次，双侧 p 值，Holm 校正。2000 个模拟会话不是 2000 个独立 NLP 测试样本。

- C1 M1 vs M0 / fidelity: diff=0.224965, CI=[0.184174, 0.266317], Holm p=0.0009
- C2 M2a vs M0 / fidelity: diff=0.002315, CI=[0.000185, 0.004530], Holm p=0.2639
- C3 M2b vs M0 / fidelity: diff=-0.000365, CI=[-0.003055, 0.002335], Holm p=1.0000
- C4 M3b vs M1 / fidelity: diff=-0.000120, CI=[-0.000615, 0.000270], Holm p=1.0000
- C5 M4 vs M1 / semantic_loss: diff=-0.000003, CI=[-0.000011, 0.000002], Holm p=1.0000
- C6 M5 vs M0 / fidelity: diff=0.224900, CI=[0.183914, 0.267211], Holm p=0.0009
- C7 M5 vs prior_semantic_mbr / semantic_loss: diff=-0.000019, CI=[-0.000070, 0.000035], Holm p=1.0000
- C8 M1 vs modal_winner / fidelity: diff=0.000456, CI=[-0.000744, 0.001720], Holm p=1.0000
- C9 M6 vs max_expected_utility / regret: diff=0.000000, CI=[-0.000001, 0.000002], Holm p=1.0000

## 后验诊断

实际重新计算得到 38 条完全一致 Query 和 62 条分歧 Query。Uniform 轨迹上：

- MAP 与 noisy argmax 不一致率：全部 Query 为 0.3525，分歧 Query 为 0.5686
- MAP 与 Modal Winner 不一致率：全部 Query 为 0.0013
- 当前观测改变 history-only 选择的频率：全部 Query 为 0.0011
- 改变后变正确的频率为 0.0005，变错误的频率为 0.0006
- 平均 posterior entropy 为 4.846，prior-to-posterior KL 为 0.0059

分歧 Query 上，M0 fidelity 为 0.4290，M1 为 0.7918，Modal Winner 为 0.7911，M5 为 0.7917。完全一致 Query 没有掩盖 Bayesian MAP 相对 noisy argmax 的 fidelity 差距，但 Bayesian 方法与 Modal Winner 的差距在分歧 Query 上同样很小。

五个种子的 ROUGE-L 标准差：M0 为 0.0108，M1 为 0.0027，M5 为 0.0020。Session 级 M1 减 M0 的 fidelity 均值为 0.2250，标准误为 0.0010。这是 Monte Carlo 误差，不是 2000 个独立测试样本的泛化误差。

BERTScore 未运行，因为本地没有预先缓存的独立 BERTScore 模型。MiniLM cosine 只作为候选语义损失，不称为独立语义评估。

## 问题回答

1. Bayesian MAP 显著改善了原始 One-hot PAC 的 Decision Fidelity。M0 为 0.6460，M1 为 0.8709，差值 0.2250，95% CI [0.1842, 0.2663]，Holm p=0.0009。ROUGE-L 从 29.6106 升到 29.7004。这个 fidelity 改善是真实的，但它几乎全部来自改用后验 MAP，而不是来自比 Modal Winner 更多的新信息。

2. Adaptive Budget 没有真正改善效用。M2a fidelity 为 0.6483，相对 M0 的 Holm p=0.2639。M2b fidelity 为 0.6456，与 M0 无显著差异。Entropy budget 加 Bayesian MAP 的 M3b fidelity 为 0.8708，也不高于 M1 的 0.8709。

3. Semantic MBR 提高了 ROUGE-L，但没有明显改善 Decision Fidelity 或 Semantic Regret。M4 ROUGE-L 为 29.7762，M1 为 29.7004。M4 的 semantic loss 相对 M1 的差值为 -0.000003，Holm p=1.0000。语义解码改变了摘要选择，但没有改变对 ESA winner 的恢复能力。

4. 三个方法的组合没有稳定优于单独使用。预先固定的主方法 M5 的 ROUGE-L 为 29.7741，低于单独的 M4 29.7762，也低于 prior-only Semantic MBR 的 29.8518。M5 的 fidelity 为 0.8709，与 M1 相同。

5. 在已报告方法中，ROUGE-L 最好的是 prior-only Semantic MBR，为 29.8518。它不访问当前真实 World，也不使用加噪观测。认证隐私方法里，M4 的 29.7762 和 M5 的 29.7741 最高。

6. 若计入非私有方法，Decision Fidelity 最好的是 Non-private ESA，为 1.0000。在使用隐私预算的方法中，M6 为 0.8710，M1 为 0.8709，与 Modal Winner 的 0.8705 基本相同。

7. 若计入非私有方法，Semantic Regret 最低的是 Non-private ESA，为 0。在隐私方法中，prior-only Semantic MBR、M4、M5 和 M6 的 regret 都约为 0.000104，与 Modal Winner 和 Maximum Expected Utility 相同。原始 One-hot PAC 的 regret 为 0.000790。

8. M1 没有显著超过 Modal Winner。fidelity 差值 0.000456，95% CI [-0.000744, 0.001720]，Holm p=1.0000。M5 的 ROUGE-L 29.7741 高于 Modal Winner 的 29.6881，但这不能单独证明加噪 World 信息有用，因为 prior-only Semantic MBR 的 ROUGE-L 更高。

9. M5 没有超过对应的 prior-only Semantic MBR。M5 ROUGE-L 为 29.7741，prior-only 为 29.8518。C7 的 semantic loss 差值区间跨过 0，Holm p=1.0000。

10. 相对原始 noisy argmax 的 fidelity 改善，几乎全部来自先验和历史后验，而不是当前 Query 的加噪观测。Modal Winner fidelity 为 0.8705，History-only MAP 为 0.8709，Full MAP 为 0.8709。当前观测改变最终选择的频率只有 0.0011，而且改错略多于改对。

11. 在 60% 隐私界限下，新方法没有显示出实际使用当前加噪预算的决策价值。Bayesian decoding 能修复 noisy argmax 的低 fidelity，但修复后的决策与不看当前观测的 Modal Winner 基本重合。

12. 具有统计显著性和实际效应的结果，是 Bayesian MAP 相对原始 One-hot PAC 的 fidelity 提升。Adaptive budget、Semantic MBR 相对 MAP 的 semantic loss、M1 相对 Modal Winner、以及 M5 相对 prior-only Semantic MBR，都没有显示出可用效应。

13. 值得继续的方向，是先解释为什么 60% 预算下的加噪 posterior 几乎不改变 MAP 决策，以及为什么 prior-only Semantic MBR 的 ROUGE-L 高于使用 posterior 的 M5。如果后续预算升高后 posterior 才开始改变决策，应在扫描结果中单独确认。

14. 当前结果不支持把 Bayesian Semantic One-hot PAC 写成 ACL 论文的主要贡献。它没有稳定超过 prior-only 对照，而且本轮仍是已查看样本上的探索。

15. 目前不值得直接在新的独立 SAMSum 测试样本上做确认实验，除非先找到一个在开发分析中稳定超过 prior-only Semantic MBR 和 Modal Winner 的机制。否则确认实验很可能重复“后处理有效、私有观测无效”的结果。

