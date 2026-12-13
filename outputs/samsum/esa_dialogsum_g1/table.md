| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Speaker-normalized ROUGE-L |
|---|---:|---:|---:|---:|
| zero_shot | 29.76 | 10.99 | 23.67 | 23.65 |
| format_zero_shot | 32.67 | 11.64 | 25.26 | 25.83 |
| public_fewshot_centroid | 33.78 | 12.07 | 26.23 | 26.75 |
| public_teacher_esa | 33.95 | 12.49 | 26.56 | 27.00 |
| replacement_world_esa | 33.77 | 12.33 | 26.20 | 26.65 |
| full_private_esa | 34.23 | 12.21 | 26.57 | 27.02 |
| consensus_then_public | 33.78 | 12.07 | 26.23 | 26.75 |
| direct_private_4shot | 25.92 | 7.41 | 20.05 | 20.52 |
| pool_oracle_rougeL | 42.96 | 20.49 | 37.81 | 38.35 |
| zero_pool_public_centroid | 32.54 | 11.30 | 24.94 | 25.47 |
| zero_pool_replacement_world_esa | 32.59 | 11.47 | 25.38 | 25.91 |
| zero_pool_oracle_rougeL | 40.60 | 18.70 | 35.18 | 35.70 |

G1 FAIL: replacement_world_esa minus public_fewshot_centroid = -0.03 ROUGE-L (paired query bootstrap 95% CI [-0.71, +0.62]).
Consensus: 0/100 queries.
