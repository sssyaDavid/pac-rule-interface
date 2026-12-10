| Method | Llama R-1 | Llama R-2 | Llama R-L | Paper Davinci R-L |
|---|---:|---:|---:|---:|
| zero_shot | 38.03 | 14.08 | 29.03 | 27.02 |
| direct_4shot | 41.27 | 17.08 | 32.11 | 34.78 |
| nonprivate_ksa | 36.16 | 14.70 | 27.13 | 32.60 |
| dp_jem_eps_1 | 34.16 | 13.58 | 25.61 | 30.46 |
| dp_jem_eps_3 | 34.16 | 13.41 | 25.53 | 31.76 |
| dp_jem_eps_8 | 34.22 | 13.54 | 25.55 | 31.84 |
| dp_ptr_eps_1 | 37.69 | 13.96 | 28.85 | 29.58 |
| dp_ptr_eps_3 | 37.69 | 13.96 | 28.85 | 30.18 |
| dp_ptr_eps_8 | 37.69 | 13.96 | 28.85 | 30.56 |
| dp_jem_mia_060 | 34.00 | 13.27 | 25.31 | — |
| pac_count_ksa_mia_060 | 35.20 | 14.06 | 26.36 | — |

Matched PAC minus JEM ROUGE-L: +1.05 (query bootstrap 95% CI [+0.61, +1.53]).
