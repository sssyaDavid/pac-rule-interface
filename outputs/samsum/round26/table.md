# Round 26 tables (status: SUCCESS)

Main cell: L=64, target=0.6, sessions=2000, disputed=60.

sigma: r17 10.7256, mean-fw 1.2349, select-fw 12.0888; PAC session MI 0.02014 nat.

| Method | ROUGE-L all | ROUGE-L disputed | Attack mean | Attack worst teacher |
|---|---:|---:|---:|---:|
| public_centroid | 32.64 | 33.18 | nan% | nan% |
| nonprivate_world_esa | 34.10 | 34.37 | nan% | nan% |
| consensus_then_public | 32.98 | 33.18 | nan% | nan% |
| world_majority_select | 34.17 | 34.45 | nan% | nan% |
| support_random_select | 34.82 | 35.14 | nan% | nan% |
| dp_mean_r17 | 25.11 | 25.19 | 50.4% | 50.6% |
| dp_mean_fw | 26.58 | 26.69 | 53.7% | 55.3% |
| dp_mean_fw_span | 28.90 | 29.04 | 53.8% | 55.4% |
| dp_select_fw_all | 29.64 | 29.88 | 52.6% | 53.4% |
| dp_select_fw_support | 34.76 | 35.08 | 52.6% | 53.5% |
| pac_mean | 27.26 | 27.32 | 51.7% | 52.1% |
| pac_select | 34.65 | 34.96 | 51.1% | 51.4% |

| Comparison | Subset | Diff (pp) | Session CI | Query CI | Two-way CI |
|---|---|---:|---|---|---|
| pac_select_minus_dp_select_fw_support | all | -0.11 | [-0.15, -0.07] | [-0.28, +0.05] | [-0.30, +0.06] |
| pac_select_minus_dp_select_fw_support | disputed | -0.12 | [-0.16, -0.08] | [-0.30, +0.05] | [-0.31, +0.07] |
| pac_mean_minus_dp_mean_fw_span | all | -1.64 | [-1.74, -1.55] | [-2.06, -1.23] | [-2.08, -1.21] |
| pac_mean_minus_dp_mean_fw_span | disputed | -1.72 | [-1.82, -1.62] | [-2.14, -1.28] | [-2.16, -1.27] |
| pac_select_minus_dp_mean_r17 | all | +9.54 | [+9.47, +9.61] | [+7.27, +11.92] | [+7.24, +11.89] |
| pac_select_minus_dp_mean_r17 | disputed | +9.77 | [+9.70, +9.84] | [+7.52, +12.20] | [+7.53, +12.17] |
| pac_select_minus_consensus_then_public | all | +1.67 | [+1.64, +1.70] | [-0.23, +3.57] | [-0.16, +3.57] |
| pac_select_minus_consensus_then_public | disputed | +1.78 | [+1.75, +1.81] | [-0.23, +3.77] | [-0.26, +3.81] |
| pac_select_minus_public_centroid | all | +2.01 | [+1.98, +2.04] | [-0.10, +4.25] | [-0.17, +4.19] |
| pac_select_minus_public_centroid | disputed | +1.78 | [+1.75, +1.81] | [-0.25, +3.82] | [-0.24, +3.84] |
| pac_select_minus_dp_select_fw_all | all | +5.01 | [+4.95, +5.07] | [+3.17, +6.98] | [+3.15, +6.92] |
| pac_select_minus_dp_select_fw_all | disputed | +5.07 | [+5.01, +5.14] | [+3.28, +6.95] | [+3.31, +6.94] |
| pac_mean_minus_dp_mean_fw | all | +0.68 | [+0.59, +0.78] | [+0.25, +1.11] | [+0.23, +1.12] |
| pac_mean_minus_dp_mean_fw | disputed | +0.64 | [+0.54, +0.74] | [+0.19, +1.07] | [+0.18, +1.10] |
| pac_mean_minus_dp_mean_r17 | all | +2.15 | [+2.05, +2.25] | [+1.58, +2.74] | [+1.55, +2.75] |
| pac_mean_minus_dp_mean_r17 | disputed | +2.13 | [+2.03, +2.24] | [+1.53, +2.75] | [+1.51, +2.78] |
| dp_mean_fw_minus_dp_mean_r17 | all | +1.47 | [+1.38, +1.56] | [+1.15, +1.81] | [+1.13, +1.83] |
| dp_mean_fw_minus_dp_mean_r17 | disputed | +1.49 | [+1.40, +1.59] | [+1.16, +1.84] | [+1.14, +1.88] |
| dp_select_fw_support_minus_dp_mean_r17 | all | +9.65 | [+9.58, +9.72] | [+7.37, +12.08] | [+7.35, +12.03] |
| dp_select_fw_support_minus_dp_mean_r17 | disputed | +9.89 | [+9.82, +9.96] | [+7.62, +12.29] | [+7.61, +12.31] |
| dp_select_fw_support_minus_public_centroid | all | +2.12 | [+2.09, +2.15] | [+0.04, +4.34] | [-0.02, +4.33] |
| dp_select_fw_support_minus_public_centroid | disputed | +1.90 | [+1.87, +1.94] | [-0.16, +3.95] | [-0.11, +3.91] |
| pac_select_minus_pac_mean | all | +7.39 | [+7.31, +7.46] | [+5.51, +9.37] | [+5.45, +9.43] |
| pac_select_minus_pac_mean | disputed | +7.64 | [+7.56, +7.72] | [+5.78, +9.65] | [+5.78, +9.64] |
| nonprivate_world_esa_minus_public_centroid | all | +1.46 | [+1.44, +1.47] | [-0.73, +3.73] | [-0.69, +3.73] |
| nonprivate_world_esa_minus_public_centroid | disputed | +1.19 | [+1.17, +1.21] | [-0.91, +3.27] | [-0.92, +3.29] |
| nonprivate_world_esa_minus_consensus_then_public | all | +1.12 | [+1.10, +1.14] | [-0.87, +3.02] | [-0.85, +3.08] |
| nonprivate_world_esa_minus_consensus_then_public | disputed | +1.19 | [+1.17, +1.21] | [-0.87, +3.28] | [-0.88, +3.26] |
| pac_select_minus_world_majority_select | all | +0.48 | [+0.45, +0.51] | [-0.51, +1.47] | [-0.52, +1.49] |
| pac_select_minus_world_majority_select | disputed | +0.51 | [+0.48, +0.54] | [-0.54, +1.59] | [-0.52, +1.56] |
| dp_select_fw_support_minus_world_majority_select | all | +0.59 | [+0.56, +0.62] | [-0.43, +1.64] | [-0.43, +1.65] |
| dp_select_fw_support_minus_world_majority_select | disputed | +0.63 | [+0.60, +0.66] | [-0.46, +1.77] | [-0.48, +1.79] |
| world_majority_select_minus_public_centroid | all | +1.53 | [+1.53, +1.53] | [-0.77, +3.93] | [-0.78, +3.85] |
| world_majority_select_minus_public_centroid | disputed | +1.27 | [+1.27, +1.27] | [-0.95, +3.50] | [-0.99, +3.47] |
| world_majority_select_minus_nonprivate_world_esa | all | +0.07 | [+0.06, +0.09] | [-0.50, +0.66] | [-0.51, +0.67] |
| world_majority_select_minus_nonprivate_world_esa | disputed | +0.08 | [+0.06, +0.10] | [-0.53, +0.71] | [-0.55, +0.70] |
| support_random_select_minus_public_centroid | all | +2.18 | [+2.15, +2.21] | [+0.01, +4.41] | [+0.05, +4.43] |
| support_random_select_minus_public_centroid | disputed | +1.96 | [+1.93, +1.99] | [-0.08, +3.99] | [-0.08, +4.02] |

| Gate | Result | Evidence |
|---|---|---|
| G1 | PASS | legacy rerun max|diff|=0.0, rebuilt max|diff|=0.0, simulator consistency ok=6/6 |
| G2 | FAIL | C1 -0.11 pp, two-way CI [-0.30, +0.06] |
| G3 | FAIL | C2 -1.64 pp, two-way CI [-2.08, -1.21] |
| G4 | FAIL | 0.550: -0.15; 0.575: -0.15; 0.600: -0.14; 0.625: -0.13; 0.650: -0.14; 0.700: -0.12; 0.750: -0.12; 0.800: -0.14 |
| G5 | FAIL | C5 +2.01 pp, two-way CI [-0.17, +4.19] |
| G6 | FAIL | L=8: +0.02 [-0.16, +0.19]; L=16: -0.08 [-0.20, +0.06]; L=32: -0.17 [-0.28, -0.06]; L=64: -0.17 [-0.21, -0.12] |
| G7 | PASS | 0 problems, missing={'main': 0, 'curve': 0, 'scaling': 0}, max attack z=2.46 (critical 5.09) |
