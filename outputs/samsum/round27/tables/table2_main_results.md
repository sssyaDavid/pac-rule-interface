**Table 2: SAMSum, local Llama-3.1-8B-Instruct, 100 unused test queries, ROUGE x100 (mean ± s.d. over noise repeats / sessions).**

| Method | Privacy budget | R-1 | R-2 | R-L |
|---|---|---|---|---|
| Zero-shot | none | 36.15 | 13.19 | 27.46 |
| Direct 4-shot ICL | none (non-private) | 39.22 | 16.36 | 30.77 |
| Non-private ESA (DP protocol) | none (non-private) | 38.72 | 15.50 | 29.78 |
| Non-private ESA (PAC protocol) | none (non-private) | 38.79 ± 0.15 | 15.56 ± 0.12 | 29.75 ± 0.16 |
| DP-ESA, eps=1 | eps=1, delta=5e-5 (record-level DP) | 38.70 ± 0.28 | 15.43 ± 0.27 | 29.67 ± 0.29 |
| DP-ESA, eps=3 | eps=3, delta=5e-5 (record-level DP) | 38.81 ± 0.21 | 15.49 ± 0.23 | 29.73 ± 0.23 |
| DP-ESA, eps=8 | eps=8, delta=5e-5 (record-level DP) | 38.81 ± 0.18 | 15.50 ± 0.19 | 29.73 ± 0.19 |
| Mean-embedding PAC-ESA | MI=0.0201 nats (60% bound) | 35.83 ± 0.61 | 12.68 ± 0.60 | 27.29 ± 0.59 |
| Select-first PAC-ESA MI=0.0201 (Ours) | MI=0.0201 nats (60% bound) | 38.65 ± 0.24 | 15.63 ± 0.21 | 29.62 ± 0.23 |
| Select-first PAC-ESA MI=0.111 (Ours) | MI=0.111 nats (eps=1 reference) | 38.65 ± 0.23 | 15.62 ± 0.21 | 29.62 ± 0.22 |
| Select-first PAC-ESA MI=0.502 (Ours) | MI=0.502 nats (eps=3 reference) | 38.66 ± 0.24 | 15.62 ± 0.21 | 29.62 ± 0.23 |
| Select-first PAC-ESA MI=0.690 (Ours) | MI=0.690 nats (eps=8 reference) | 38.67 ± 0.23 | 15.61 ± 0.21 | 29.62 ± 0.23 |
