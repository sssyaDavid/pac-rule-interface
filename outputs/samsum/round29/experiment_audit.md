# Round 29 Experiment Audit

## Main-result provenance

The user-cited SAMSum numbers are produced by the Round 27 main experiment and the Round 28 2000-session reproduction on the same 100 queries:

| Method | Round 27 (1000 PAC sessions) | Round 28 (2000 PAC sessions) | User-cited |
|---|---:|---:|---:|
| Public Centroid | 28.2411 | 28.2411 | 28.24 |
| Non-private ESA | 29.7548 | 29.7548 | 29.75 |
| Mean-embedding PAC | 27.2915 | 27.3042 | 27.30 |
| Select-first PAC | 29.6186 | 29.6160 | 29.62 |

Round 27 is the paper main experiment: 100 previously unused SAMSum test queries, local Llama-3.1-8B-Instruct, all-MiniLM-L6-v2, 100 public candidates, 200 fixed private 4-shot groups, 128 complementary worlds. Round 28 reused those already-viewed queries. Round 29 therefore reuses the Round 27 caches and is marked as an existing-set exploratory study.

Round 29 did not previously exist. The next unused round number is 29.

## Cache completeness

All 100 Round 27 array files and text caches are present. Shapes:

- candidate embeddings: `[100, 100, 384]`, unit-normalized
- PAC teacher embeddings: `[100, 200, 384]`, unit-normalized
- candidate ROUGE: `[100, 100, 3]`
- world masks: `[128, 200]`, 100 active groups per world, 64 complementary pairs
- world means / picks: `[100, 128, 384]` / `[100, 128]`
- 62 queries have world-dependent ESA winners
- 27 queries contain duplicate candidate texts

Reference and candidate-order hashes match the Round 28 audit. Round 28 `main_sim.npz` contains 2000 sessions with `pac_mean` and `pac_select` picks. Curve caches exist for the Round 28 membership bounds.

No Llama generation is required or permitted.

## Sources deliberately excluded

- 64-query development experiments
- Round 18/19 fixed teacher-slot caches
- official Davinci archived outputs
- BANKING77 experiments
- any incomplete cache used as a full experiment

## Ranking and privacy conventions

Candidate ranking uses the inner product `<m(s), c_j>`, matching Round 27/28. Cosine similarity is computed separately. The session membership-inference bound is 60%. The information budget is `B = ln(2) - h(0.60) = 0.02013551355068882` nats, not a DP epsilon. Per-query uniform allocation is `b = B/100`.

## Reuse plan

Round 29 loads Round 27 embeddings, texts, references and ROUGE caches, rebuilds the Round 27 world masks with seed 27003, and may reuse Round 28 dynamic PAC picks for the original posterior-adaptive Mean-embedding and Select-first methods. New mechanisms are calibrated and simulated in Round 29.
