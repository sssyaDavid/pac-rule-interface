| Setting | Zero-shot R-L | Public centroid R-L | Dense+MV private | Dense+MV public | Delta | 95% CI | Gate | Oracle |
|---|---:|---:|---:|---:|---:|---|---|---:|
| A | 28.87 | 15.76 | 26.64 | 27.42 | -0.78 | [-4.22, +2.13] | FAIL | 36.86 |
| B | 26.14 | 30.08 | 26.18 | 28.18 | -2.00 | [-4.86, +0.67] | FAIL | 40.69 |
| C | 28.95 | 27.40 | 28.18 | 29.78 | -1.61 | [-4.64, +1.17] | FAIL | 41.50 |

Primary pre-registered comparison: dense retrieval + majority voting, private minus public, query-level paired bootstrap. Gate requires CI low > 0. Candidate oracle uses the reference and is diagnostic only.
