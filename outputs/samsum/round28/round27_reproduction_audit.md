# Round 27 reproduction audit

Passed: True

Deterministic methods were recomputed from cached embeddings.
Stored Round 27 picks were rescored from the ROUGE cache.
Round 27 main PAC/Gaussian sessions were also re-simulated with the original seeds.
This is a cache-level reproduction, not a new LLM generation.

- public_centroid: recomputed 28.2411, stored 28.2411, diff -4.278778434496644e-05, ok=True
- nonprivate_esa_pac: recomputed 29.7548, stored 29.7548, diff 3.7872957353357606e-05, ok=True
- dp_esa_eps1: recomputed 29.6721, stored 29.6721, diff 2.8404838321449688e-05, ok=True
- pac_select_mia060: recomputed 29.6186, stored 29.6186, diff 3.5781571494197806e-05, ok=True
- pac_mean_mia060: recomputed 27.2915, stored 27.2915, diff -3.6837002070910785e-07, ok=True
- gauss_matched_mia060: recomputed 26.3930, stored 26.393, diff 1.288446445002478e-05, ok=True
- pac_select_mia060_rerun: recomputed 29.6522, stored 29.6186, diff 0.03355504238965423, ok=True
- pac_mean_mia060_rerun: recomputed 27.2821, stored 27.2915, diff -0.009387488077575057, ok=True
- gauss_matched_mia060_rerun: recomputed 26.3667, stored 26.393, diff -0.026266183452669623, ok=True
- session0_picks_match_stored: True, ok=True
