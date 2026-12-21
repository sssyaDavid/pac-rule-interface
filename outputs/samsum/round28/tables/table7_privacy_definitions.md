| Method | Protected unit | Guarantee | Notes |
|---|---|---|---|
| D1 DP-ESA | training record | nominal (eps, delta)-DP | Poisson accountant; fixed-size sampling |
| D2 Select-first Gaussian DP | 4-shot teacher group | (eps, delta)-DP | no subsampling amplification |
| D3 Exponential mechanism | 4-shot teacher group | pure eps-DP | basic composition certified |
| D4 Score-vector Gaussian DP | 4-shot teacher group | (eps, delta)-DP | vector L2 sensitivity |
| D5 Mean-embedding Gaussian DP | 4-shot teacher group | (eps, delta)-DP | Delta=2/100 |
| PAC select-first | group membership in finite worlds | session MI / MIA bound | not equivalent to DP |
| G1-G6 | finite-world membership | coupling MIA bound | not formal DP |
| G7/P3 isotropic PAC | group membership in finite worlds | same PAC MI budget | isotropic covariance; not DP |
| B2-B8 | none for realized world | MI about realized world = 0 | not public-only; uses all worlds |
