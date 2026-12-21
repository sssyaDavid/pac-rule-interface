# 第 28 轮：Select-first 机制贡献与零信息基线验证

本轮在 Round 27 已经查看过的 100 条 SAMSum Query 上做机制诊断和消融，**不是**新的独立确认性测试。
全部数字由 `outputs/samsum/round28/` 的实测文件生成，不预先假定 PAC 优于 DP。

## 摘要

- Round 27 复现：PASS。
- Select-first PAC ROUGE-L = 29.62；Mean-embedding PAC = 27.30。
- 世界众数 / 均匀支撑 / PAC 边际：29.69 / 29.56 / 29.62。
- Original DP-ESA ε=1 与 Select-first Gaussian DP ε=1：29.67 / 27.10。

## 逐条回答

**1. Round 27 的结果是否能够复现？**

确定性基线与 Round 27 缓存一致；随机方法同时核对了已保存 picks 的 ROUGE，并用 Round 27 原种子重跑了主会话。全部落在预设容差内。

**2. Select-first PAC 是否显著优于 Mean-embedding PAC？**

C1 差值 2.31，Query 95% CI [1.2405735842460492, 3.4162615227831026]，Holm p = 0.0007。判定：PASS。

**3. Select-first PAC 是否优于 Select-first Gaussian DP？**

C7 是跨隐私定义的描述性比较，不能解释为同一保证下的效用差。差值 2.52，CI [1.433203206979986, 3.63983646878737]。判定：PASS。

**4. Select-first PAC 是否优于 DP Exponential Mechanism？**

C8 同样是跨定义描述。差值 2.53，CI [1.4541595562744578, 3.654987633377447]。

**5. 在相同有限 World 隐私校准下，PAC 是否优于 Gaussian？**

C3（PAC − 有限世界支撑高斯）差值 0.05，CI [0.012382995815757795, 0.10517207764910201]，Holm p = 0.0744。判定：INCONCLUSIVE。

**6. PAC covariance adaptation 到底贡献了多少？**

C2（PAC − 同对象同支撑同 MI 校准的各向同性高斯）差值 0.06，CI [0.02223904820374059, 0.11539699082691446]。判定：PASS。

**7. Select-first 和 support restriction 分别贡献了多少？**

Select-first PAC 29.62，Mean PAC 27.30，支撑限制 PAC 29.62，均匀支撑 29.56。

**8. 完全不知道真实 World 时，能否仍然取得 29.62 左右的 ROUGE-L？**

世界众数 29.69，均匀支撑 29.56，频率加权支撑 29.75，PAC 边际 29.62。这些方法不看真实 World，但 B2–B8 访问了全部潜在 World 的教师输出。

**9. 为什么隐私预算变化几乎不影响 ROUGE？**

平均支撑大小 2.23，平均最大候选概率 0.87，PAC 与世界众数一致率 0.64。分组结果见 `phase6_diagnostics.json`。若不同 World 选中的摘要 ROUGE 接近，则提高预算也很难改变下游分数。

**10. PAC 是否真正利用了实际激活的私有教师组？**

PAC 真实 World 选择忠实度 0.64；独立 World 基线 0.82。判定：FAIL。

**11. PAC 是否提高了对真实 World 的选择忠实度？**

C10 忠实度差 -0.17。忠实度是机制诊断，不能直接替代摘要质量。

**12. 当前 SAMSum 实验是否适合验证 World-dependent privacy utility？**

跨 World 的非私有 ROUGE-L 标准差 0.16，Query 内 World 极差均值 3.29。判定：INCONCLUSIVE。

**13. Round 17 的 +9.51 到底来自哪些因素？**

本轮同一批 Query 上，Select-first PAC 相对 Mean PAC 为 2.31，相对 Round 17 口径匹配高斯为 3.23，相对有限世界支撑高斯为 0.05。Round 17 的 +9.51 来自开发集上同时更换发布对象和校准口径，不能直接外推到本轮。

**14. 当前有哪些结论可以直接写入 ACL 论文？**

可以写入已经实测且口径清楚的数字：Round 27 复现结果、零信息基线 ROUGE、预先登记比较的区间，以及 PAC MI 与 DP ε 不可直接互换这一限制。

**15. 哪些结论目前不能声称？**

不能把 PAC MI 与 DP ε 当成同一隐私预算；不能把 B2–B8 称为 public-only 或 record-level DP；不能把不显著解释为没有泄漏；不能把本轮写成新的独立确认测试。

**16. 最值得作为论文核心贡献的是哪一项？**

均匀支撑基线 ROUGE-L 29.56 已接近 Select-first PAC 29.62。本轮更支持把机制拆解和隐私评价方法写成核心贡献，而不是预先宣称 PAC 协方差带来效用优势。

**17. 是否有必要继续 Round 29？**

是否继续取决于 G6/G8/G9：若忠实度随预算上升但 ROUGE 不动，仍需要 World 依赖的下游任务。

**18. 如果需要 Round 29，最小必要实验是什么？**

最小补充是：在 World 会改变参考或任务标签的数据上，重复零信息基线与 Select-first PAC 的忠实度/效用对照。

## 边际效用定理

- Let W be the realized world, Y = M(Q, W, noise) the released candidate, and U(Q, R, Y) the utility.
- If (Q, R) is independent of W, then E[U] = E[ E[U(Q, R, Y) | Q, R] ].
- The inner expectation depends on the mechanism only through the conditional output law P(Y | Q, R).
- If R is unused by the mechanism, P(Y | Q, R) = P(Y | Q).
- A world-independent mechanism that samples Y' from the marginal P(Y | Q) therefore has the same E[U].
- This equality is about expected task utility, not about sequential membership leakage or record-level DP.

## 关卡

- G1: PASS
- G2: PASS
- G3: PASS
- G4: INCONCLUSIVE
- G5: INCONCLUSIVE
- G6: FAIL
- G7: PASS
- G8: PASS
- G9: INCONCLUSIVE

