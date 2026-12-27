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

Uniform 轨迹上，MAP 与 noisy argmax 不一致率均值为 0.3525；当前观测改变 history-only 选择的频率为 0.0011。

## 问题回答

1. Bayesian MAP 是否显著改善原始 One-hot PAC？M0 fidelity=0.6460，M1 fidelity=0.8709。是否显著见 C1。
2. Adaptive Budget 是否真正改善效用？M2a fidelity=0.6483，M2b fidelity=0.6456，M0 fidelity=0.6460。
3. Semantic MBR 是否改善摘要质量？M4 ROUGE-L=29.7762，M1 ROUGE-L=29.7004。语义损失与 teacher-alignment regret 分开报告。
4. 三个方法组合是否优于单独使用？预先固定的主方法 M5 ROUGE-L=29.7741，fidelity=0.8709。若其他方法更好，以下按实测报告，不改主方法定义。
5. ROUGE-L 最好的已报告方法是 prior_semantic_mbr，ROUGE-L=29.8518。
6. Decision Fidelity 最好的已报告方法是 B1_nonprivate_esa，fidelity=1.0000。
7. Semantic Regret 最低的已报告方法是 B1_nonprivate_esa，regret=0.000000。
8. 是否超过 Modal Winner？Modal Winner fidelity=0.8705，ROUGE-L=29.6881。M1 fidelity=0.8709，M5 ROUGE-L=29.7741。
9. 是否超过对应的 prior-only Semantic MBR？prior-only ROUGE-L=29.8518，M5 ROUGE-L=29.7741。
10. 改善来源：History-only MAP fidelity=0.8709，Full MAP fidelity=0.8709，Modal Winner fidelity=0.8705。History 与 Modal 的差距主要来自既往加噪观测；Full 与 History 的差距来自当前观测。
11. 在 60% 隐私界限下，如果 Full MAP 只略高于 History-only 或 Modal Winner，则当前加噪观测的实际决策价值有限。具体数字以上表为准。
12. 统计显著且有效应的比较，以 Holm 校正后区间不含 0、且差值具有实际幅度的条目为准。接近 0 的显著差异不解释为可用收益。
13. 值得继续的方向，是检验加噪 posterior 是否真的超过 prior-only 决策，以及语义损失与 ROUGE 是否一致。
14. 当前结果若不能稳定超过 Modal Winner 和 prior-only Semantic MBR，就不能作为 ACL 论文的主要贡献。本轮仍是已查看样本上的探索。
15. 只有当独立未使用测试样本复现了相对 prior-only 对照的稳定收益时，才值得做确认实验。

