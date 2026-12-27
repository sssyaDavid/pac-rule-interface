# Round 31 Pre-registration

Registered before Round 31 evaluation results.

- Study label: existing-set exploratory study on the Round 27 SAMSum queries.
- Primary new method: M5, VOI-optimized Bayesian PAC with Bayesian MAP decoding.
- Primary metric: Decision Fidelity. Auxiliary metrics: Bayesian decision gain over the matched prior, Semantic Regret, ROUGE-L.
- Budget: B = 0.02013551355068882 nats, membership bound 60%. This is not a DP epsilon.
- Main evaluation: seeds 31001-31005, 400 sessions each, paired world sequences.
- VOI estimation seed 31099 is independent of the evaluation seeds.
- Margin epsilon is fixed at 0.05. It is not selected by test ROUGE.
- Primary comparisons: C1 M1 vs M0, C2 M5 vs M1, C3 M5 vs matched prior modal, C4 M5 vs entropy Bayesian PAC, C5 M6 vs M5, C6 M7 vs M8, C7 M7 vs matched prior semantic MBR.
- MAP is treated as Bayes-optimal for 0-1 winner recovery under a correct posterior. Round 31 does not claim a decoder with higher recovery probability than exact MAP.
- Single-query VOI sums are an approximation to the dynamic session objective, not a globally optimal session policy.
- Cross-query allocation that uses the fixed query list is a fixed-workload analysis.
