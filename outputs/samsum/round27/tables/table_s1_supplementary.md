**Table S1: diagnostics and supplementary controls; last three columns use the Round 17 stemmed ROUGE setting.**

| Method | R-1 | R-2 | R-L | R-1 (stemmed) | R-2 (stemmed) | R-L (stemmed) |
|---|---|---|---|---|---|---|
| Public centroid (diagnostic) | 36.18 | 13.83 | 28.24 | 37.91 | 14.67 | 29.27 |
| Zero-shot, mean of 100 pool candidates | 35.73 | 12.64 | 27.08 | 37.30 | 13.32 | 28.06 |
| Direct 4-shot (PAC protocol teachers) | 39.09 | 16.32 | 30.67 | 40.62 | 17.05 | 31.66 |
| Non-private ESA (replacement worlds) | 38.81 ± 0.14 | 15.58 ± 0.15 | 29.77 ± 0.15 | 40.32 ± 0.13 | 16.25 ± 0.14 | 30.74 ± 0.15 |
| Matched-Gaussian ESA, 60% bound (Round 17 style) | 34.85 ± 0.60 | 11.81 ± 0.59 | 26.39 ± 0.59 | 36.41 ± 0.60 | 12.46 ± 0.60 | 27.35 ± 0.59 |
| Mean-embedding PAC-ESA MI=0.0201 | 35.83 ± 0.61 | 12.68 ± 0.60 | 27.29 ± 0.59 | 37.34 ± 0.61 | 13.36 ± 0.62 | 28.26 ± 0.60 |
| Matched-Gaussian ESA, eps=1 ref (Round 17 style) | 34.87 ± 0.59 | 11.82 ± 0.57 | 26.39 ± 0.57 | 36.42 ± 0.60 | 12.48 ± 0.58 | 27.35 ± 0.57 |
| Mean-embedding PAC-ESA MI=0.111 | 36.22 ± 0.60 | 13.07 ± 0.60 | 27.64 ± 0.61 | 37.74 ± 0.60 | 13.77 ± 0.62 | 28.63 ± 0.61 |
| Matched-Gaussian ESA, eps=3 ref (Round 17 style) | 34.95 ± 0.59 | 11.89 ± 0.59 | 26.46 ± 0.59 | 36.49 ± 0.59 | 12.53 ± 0.61 | 27.42 ± 0.59 |
| Mean-embedding PAC-ESA MI=0.502 | 36.86 ± 0.57 | 13.68 ± 0.55 | 28.22 ± 0.57 | 38.36 ± 0.56 | 14.41 ± 0.58 | 29.21 ± 0.57 |
| Matched-Gaussian ESA, eps=8 ref (Round 17 style) | 35.07 ± 0.60 | 12.01 ± 0.59 | 26.56 ± 0.60 | 36.62 ± 0.60 | 12.66 ± 0.61 | 27.51 ± 0.60 |
| Mean-embedding PAC-ESA MI=0.690 | 36.98 ± 0.56 | 13.85 ± 0.54 | 28.34 ± 0.56 | 38.48 ± 0.56 | 14.60 ± 0.55 | 29.33 ± 0.57 |
| Replacement-world Select-first MI=0.0201 | 38.72 ± 0.24 | 15.63 ± 0.22 | 29.75 ± 0.24 | 40.24 ± 0.24 | 16.35 ± 0.23 | 30.75 ± 0.25 |
| Replacement-world Matched-Gaussian, 60% bound | 34.83 ± 0.59 | 11.79 ± 0.58 | 26.36 ± 0.59 | 36.39 ± 0.59 | 12.44 ± 0.59 | 27.33 ± 0.59 |
| Replacement-world Select-first MI=0.111 | 38.74 ± 0.24 | 15.63 ± 0.21 | 29.76 ± 0.24 | 40.25 ± 0.25 | 16.35 ± 0.23 | 30.75 ± 0.25 |
| Replacement-world Matched-Gaussian, eps=1 ref | 34.87 ± 0.61 | 11.84 ± 0.60 | 26.40 ± 0.60 | 36.42 ± 0.61 | 12.48 ± 0.60 | 27.36 ± 0.60 |
| Replacement-world Select-first MI=0.502 | 38.74 ± 0.23 | 15.63 ± 0.22 | 29.74 ± 0.23 | 40.25 ± 0.24 | 16.33 ± 0.22 | 30.73 ± 0.24 |
| Replacement-world Matched-Gaussian, eps=3 ref | 34.88 ± 0.62 | 11.87 ± 0.61 | 26.42 ± 0.61 | 36.44 ± 0.62 | 12.52 ± 0.63 | 27.39 ± 0.61 |
| Replacement-world Select-first MI=0.690 | 38.73 ± 0.24 | 15.62 ± 0.22 | 29.73 ± 0.24 | 40.24 ± 0.24 | 16.32 ± 0.22 | 30.72 ± 0.24 |
| Replacement-world Matched-Gaussian, eps=8 ref | 35.06 ± 0.60 | 12.00 ± 0.60 | 26.56 ± 0.59 | 36.62 ± 0.61 | 12.65 ± 0.62 | 27.53 ± 0.60 |
