| Dataset | Best public | R-L | Best private | R-L | Best replacement | R-L | Oracle | Regret | Case |
|---|---|---:|---|---:|---|---:|---:|---:|---|
| dialogsum_dev | public_rougeL_mbr | 27.05 | private_majority_voting | 26.75 | replacement_rougeL_mbr | 26.97 | 37.81 | 10.76 | B |

dialogsum_dev best-private matched gain: +0.13 [-1.24, +1.53], W/T/L 45/6/49.
| samsum_dev | public_bertscore_mbr | 35.83 | private_bertscore_mbr | 35.08 | replacement_bertscore_mbr | 35.48 | 53.58 | 17.75 | B |

samsum_dev best-private matched gain: -0.75 [-2.13, +0.61], W/T/L 9/38/17.

Cosine MBR is mathematically identical to mean embedding for normalized embeddings and is not counted as a separate method.
