# 第 23 轮：BANKING77 私有示范与分类效用验证

## 结论

本轮是 BANKING77 意图分类的无噪声实验。默认是固定种子抽出的 10 类 pilot，不是按模型表现挑选的类别。完整 77 类接口保留。不运行 PAC/DP，不打开官方 test split。开发查询只来自 train 的分层划分。

主聚合预先固定为 Majority Voting。8 个 teacher、50% 私有时精确枚举全部 C(8,4)=70 个平衡世界，不通过重复采样伪造 128 个世界。每个 query 先对世界求期望效用，再做 query 级 bootstrap。

```
| Setting | Variant | Zero-shot | Public MV | Private MV | Repl 50% | Priv Gain pp | Repl Gain pp | Consensus | G1 | G2 | G3 | G4 | G5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|
| A | natural | 69.0 | 47.0 | 48.0 | 47.1 | +1.00 | +0.11 | 82.0 | INCONCLUSIVE | INCONCLUSIVE | PASS | INCONCLUSIVE | PASS |
| B | opaque | 16.0 | 48.0 | 47.0 | 47.6 | -1.00 | -0.36 | 61.0 | INCONCLUSIVE | INCONCLUSIVE | PASS | INCONCLUSIVE | PASS |
| C | public_1 | 69.0 | 12.0 | 12.0 | 12.9 | +0.00 | +0.86 | 95.0 | INCONCLUSIVE | INCONCLUSIVE | FAIL | INCONCLUSIVE | PASS |
| C | public_2 | 69.0 | 10.0 | 10.0 | 10.0 | +0.00 | +0.00 | 100.0 | INCONCLUSIVE | INCONCLUSIVE | FAIL | INCONCLUSIVE | PASS |
| C | public_4 | 69.0 | 10.0 | 10.0 | 10.0 | +0.00 | +0.00 | 100.0 | INCONCLUSIVE | INCONCLUSIVE | FAIL | INCONCLUSIVE | PASS |
| D | rule_0.1 | 59.0 | 37.0 | 43.0 | 40.0 | +6.00 | +3.01 | 78.0 | INCONCLUSIVE | INCONCLUSIVE | PASS | INCONCLUSIVE | INCONCLUSIVE |
| D | rule_0.25 | 49.0 | 39.0 | 44.0 | 42.6 | +5.00 | +3.60 | 83.0 | INCONCLUSIVE | INCONCLUSIVE | PASS | INCONCLUSIVE | INCONCLUSIVE |
| D | rule_0.5 | 35.0 | 21.0 | 25.0 | 23.6 | +4.00 | +2.56 | 79.0 | PASS | PASS | PASS | PASS | INCONCLUSIVE |
```

缓存与结果目录：`/home/sleep/tianyu/pac-rule-interface/outputs/banking77/round23`

Pilot=True，类别数=10，缓存 query 数=100，50% 世界数=70。
以下数字来自当前输出目录的完整缓存分析。

## 关卡

- **A:natural**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=PASS, G4=INCONCLUSIVE, G5=PASS; private gain +1.00 pp [-4.00, +6.00]; replacement gain +0.11 pp; consensus 82.0%; disputed 18
- **B:opaque**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=PASS, G4=INCONCLUSIVE, G5=PASS; private gain -1.00 pp [-7.00, +5.00]; replacement gain -0.36 pp; consensus 61.0%; disputed 39
- **C:public_1**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=FAIL, G4=INCONCLUSIVE, G5=PASS; private gain +0.00 pp [-3.00, +3.00]; replacement gain +0.86 pp; consensus 95.0%; disputed 5
- **C:public_2**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=FAIL, G4=INCONCLUSIVE, G5=PASS; private gain +0.00 pp [+0.00, +0.00]; replacement gain +0.00 pp; consensus 100.0%; disputed 0
- **C:public_4**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=FAIL, G4=INCONCLUSIVE, G5=PASS; private gain +0.00 pp [+0.00, +0.00]; replacement gain +0.00 pp; consensus 100.0%; disputed 0
- **D:rule_0.1**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=PASS, G4=INCONCLUSIVE, G5=INCONCLUSIVE; private gain +6.00 pp [-1.00, +12.00]; replacement gain +3.01 pp; consensus 78.0%; disputed 22
- **D:rule_0.25**: G1=INCONCLUSIVE, G2=INCONCLUSIVE, G3=PASS, G4=INCONCLUSIVE, G5=INCONCLUSIVE; private gain +5.00 pp [-1.00, +11.00]; replacement gain +3.60 pp; consensus 83.0%; disputed 17
- **D:rule_0.5**: G1=PASS, G2=PASS, G3=PASS, G4=PASS, G5=INCONCLUSIVE; private gain +4.00 pp [+1.00, +8.00]; replacement gain +2.56 pp; consensus 79.0%; disputed 21

## 阅读说明

- Setting A 是同分布、互斥 public/private 的 natural-label 对照。
- Setting B 使用公开的 opaque CODE 映射；natural-label + lookup 是强基线。
- Setting C 比较有限公开示范、追加公开示范和追加私有示范。数据量增加本身不等于隐私机制贡献。
- Setting D 是 synthetic controlled business-rule adaptation。人为 mapping 优势不能写成真实数据里自然存在的隐私收益。Membership world 不改变 query gold。
- Prior-mean 和 full-information 只作诊断，不是 public-only 基线。
- 保护单位是 teacher shard membership，不声称 record-level privacy。
- Pilot 统计功效不足时标记为 INCONCLUSIVE，不能把跨零区间直接解释为无效。

## 是否进入 Select-first PAC

至少一组 G1 通过筛查阈值。仍需看 G2–G5，以及 disputed queries 上是否真有超出 consensus+public fallback 的收益。本轮不自动运行 PAC/DP。

## 复现

```bash
/home/sleep/miniforge3/envs/tianyu/bin/python -m unittest tests.test_round23_banking77 tests.test_round23_worlds
bash banking77/run_round23.sh --smoke
```

配置摘要：queries=100, teachers=8, seed=42, model=`/home/sleep/Fzshuo/models/Llama-3.1-8B-Instruct`。

