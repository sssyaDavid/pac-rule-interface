| Method | Llama ROUGE-1 | Llama ROUGE-2 | Llama ROUGE-L | Davinci paper ROUGE-L |
|---|---:|---:|---:|---:|
| zero_shot | 38.03 | 14.08 | 29.03 | 27.02 |
| dp_esa_eps_1 | 37.06 | 13.06 | 27.83 | 29.85 |
| dp_esa_eps_3 | 37.64 | 13.59 | 28.32 | 30.86 |
| dp_esa_eps_8 | 38.48 | 14.36 | 29.08 | 31.24 |
| nonprivate_esa | 39.90 | 15.39 | 29.90 | 32.29 |
| direct_4shot | 41.27 | 17.08 | 32.11 | 34.78 |
| dp_esa_mia_060 | 36.72 | 12.74 | 27.53 | — |
| pac_mean_esa_mia_060 | 37.92 | 13.90 | 28.68 | — |

Matched PAC − DP ROUGE-L: +1.15
