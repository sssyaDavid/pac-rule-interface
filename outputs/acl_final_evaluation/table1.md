## Downstream utility, percentage or ROUGE points. Conditional query intervals.

| task          | metric   | a         | b               |   effect |     qlo |     qhi |   qp_holm |
|:--------------|:---------|:----------|:----------------|---------:|--------:|--------:|----------:|
| AG News       | Accuracy | Uniform   | Original        |  19.1698 | 13.6742 | 24.5781 |    0.0014 |
| AG News       | Accuracy | Uniform   | Prior           |   0.1870 | -0.5730 |  1.0275 |    1.0000 |
| AG News       | Accuracy | Uniform   | Public          |  -1.8130 | -7.9883 |  4.3686 |    1.0000 |
| AG News       | Accuracy | Optimized | Original        |  19.1397 | 13.6276 | 24.5431 |    0.0014 |
| AG News       | Accuracy | Optimized | Prior           |   0.1570 | -0.8310 |  1.2200 |    1.0000 |
| AG News       | Accuracy | Optimized | Top3            |   0.0483 | -0.0518 |  0.1665 |    1.0000 |
| AG News       | Accuracy | Optimized | Nonprivate      |   4.4538 |  1.8630 |  7.1175 |    0.0070 |
| AG News       | Macro-F1 | Uniform   | Original        |  19.1682 | 13.8328 | 24.3338 |    0.0014 |
| AG News       | Macro-F1 | Uniform   | Prior           |   0.1317 | -0.5816 |  0.9198 |    1.0000 |
| AG News       | Macro-F1 | Uniform   | Public          |  -1.0342 | -7.1130 |  5.0970 |    1.0000 |
| AG News       | Macro-F1 | Optimized | Original        |  19.1367 | 13.7880 | 24.2847 |    0.0014 |
| AG News       | Macro-F1 | Optimized | Prior           |   0.1003 | -0.8494 |  1.1130 |    1.0000 |
| AG News       | Macro-F1 | Optimized | Top3            |   0.0463 | -0.0529 |  0.1636 |    1.0000 |
| AG News       | Macro-F1 | Optimized | Nonprivate      |   4.4161 |  1.8404 |  7.0478 |    0.0070 |
| SST-2         | Accuracy | Uniform   | Original        |   3.7835 |  0.8791 |  6.7916 |    0.0784 |
| SST-2         | Accuracy | Uniform   | Prior           |   0.4975 |  0.0000 |  1.2500 |    1.0000 |
| SST-2         | Accuracy | Uniform   | Public          |  -1.5025 | -5.9900 |  2.7550 |    1.0000 |
| SST-2         | Accuracy | Optimized | Original        |   3.7713 |  0.8582 |  6.7860 |    0.0784 |
| SST-2         | Accuracy | Optimized | Prior           |   0.4853 |  0.0000 |  1.2165 |    1.0000 |
| SST-2         | Accuracy | Optimized | Top3            |  -0.0532 | -0.1355 | -0.0032 |    0.1620 |
| SST-2         | Accuracy | Optimized | Nonprivate      |   0.2550 | -0.9503 |  1.4248 |    1.0000 |
| SST-2         | Macro-F1 | Uniform   | Original        |   3.7864 |  0.8700 |  6.8397 |    0.0798 |
| SST-2         | Macro-F1 | Uniform   | Prior           |   0.5010 |  0.0000 |  1.2757 |    1.0000 |
| SST-2         | Macro-F1 | Uniform   | Public          |  -1.4682 | -5.8869 |  2.8497 |    1.0000 |
| SST-2         | Macro-F1 | Optimized | Original        |   3.7740 |  0.8617 |  6.8305 |    0.0798 |
| SST-2         | Macro-F1 | Optimized | Prior           |   0.4887 |  0.0000 |  1.2410 |    1.0000 |
| SST-2         | Macro-F1 | Optimized | Top3            |  -0.0536 | -0.1364 | -0.0033 |    0.1620 |
| SST-2         | Macro-F1 | Optimized | Nonprivate      |   0.2510 | -0.9757 |  1.4337 |    1.0000 |
| CommonsenseQA | Accuracy | Uniform   | Original        |  -1.7095 | -3.6935 |  0.2528 |    0.6355 |
| CommonsenseQA | Accuracy | Uniform   | Prior           |  -0.2465 | -0.7395 |  0.0000 |    1.0000 |
| CommonsenseQA | Accuracy | Uniform   | Public          |  -1.7465 | -4.2465 |  0.5070 |    0.8739 |
| CommonsenseQA | Accuracy | Optimized | Original        |  -1.6513 | -3.6113 |  0.2845 |    0.6355 |
| CommonsenseQA | Accuracy | Optimized | Prior           |  -0.1883 | -0.7582 |  0.1425 |    1.0000 |
| CommonsenseQA | Accuracy | Optimized | Top3            |  -0.0213 | -0.1108 |  0.0580 |    1.0000 |
| CommonsenseQA | Accuracy | Optimized | Nonprivate      |  -0.4168 | -1.1255 |  0.2300 |    0.9143 |
| BANKING77-10  | Accuracy | Uniform   | Original        |   2.3940 | -0.3295 |  5.1295 |    0.5081 |
| BANKING77-10  | Accuracy | Uniform   | Prior           |   0.0000 |  0.0000 |  0.0000 |    1.0000 |
| BANKING77-10  | Accuracy | Uniform   | Public          |   3.5000 | -0.5000 |  7.5000 |    0.5190 |
| BANKING77-10  | Accuracy | Optimized | Original        |   2.4115 | -0.2109 |  5.0931 |    0.5081 |
| BANKING77-10  | Accuracy | Optimized | Prior           |   0.0175 | -0.3832 |  0.4125 |    1.0000 |
| BANKING77-10  | Accuracy | Optimized | Top3            |  -0.0200 | -0.1730 |  0.1472 |    1.0000 |
| BANKING77-10  | Accuracy | Optimized | Nonprivate      |   0.1535 | -0.9843 |  1.3003 |    1.0000 |
| BANKING77-10  | Macro-F1 | Uniform   | Original        |   2.4956 | -0.6713 |  5.6295 |    0.7433 |
| BANKING77-10  | Macro-F1 | Uniform   | Prior           |   0.0000 |  0.0000 |  0.0000 |    1.0000 |
| BANKING77-10  | Macro-F1 | Uniform   | Public          |   3.5137 | -0.7932 |  7.9669 |    0.7433 |
| BANKING77-10  | Macro-F1 | Optimized | Original        |   2.5051 | -0.5688 |  5.5544 |    0.7433 |
| BANKING77-10  | Macro-F1 | Optimized | Prior           |   0.0095 | -0.3424 |  0.3586 |    1.0000 |
| BANKING77-10  | Macro-F1 | Optimized | Top3            |  -0.0206 | -0.1753 |  0.1459 |    1.0000 |
| BANKING77-10  | Macro-F1 | Optimized | Nonprivate      |   0.2238 | -1.1479 |  1.5750 |    1.0000 |
| SAMSum        | rouge1   | Uniform   | Original        |   0.2509 | -0.2852 |  0.8012 |    1.0000 |
| SAMSum        | rouge1   | Uniform   | Prior           |   0.0318 | -0.0060 |  0.1020 |    1.0000 |
| SAMSum        | rouge1   | Uniform   | Public centroid |   1.8670 |  0.3741 |  3.3516 |    0.0756 |
| SAMSum        | rouge1   | Optimized | Original        |   0.2619 | -0.2713 |  0.8099 |    1.0000 |
| SAMSum        | rouge1   | Optimized | Prior           |   0.0428 | -0.0308 |  0.1732 |    1.0000 |
| SAMSum        | rouge1   | Optimized | Top3            |  -0.0141 | -0.0360 |  0.0001 |    0.6323 |
| SAMSum        | rouge1   | Optimized | Nonprivate      |   0.1053 | -0.0770 |  0.3031 |    1.0000 |
| SAMSum        | rouge2   | Uniform   | Original        |   0.3777 | -0.1246 |  0.8931 |    0.7649 |
| SAMSum        | rouge2   | Uniform   | Prior           |   0.0474 | -0.0010 |  0.1431 |    1.0000 |
| SAMSum        | rouge2   | Uniform   | Public centroid |   1.7427 |  0.3826 |  3.1597 |    0.0826 |
| SAMSum        | rouge2   | Optimized | Original        |   0.4289 | -0.0638 |  0.9369 |    0.5795 |
| SAMSum        | rouge2   | Optimized | Prior           |   0.0985 | -0.0034 |  0.2808 |    1.0000 |
| SAMSum        | rouge2   | Optimized | Top3            |   0.0170 | -0.0073 |  0.0595 |    1.0000 |
| SAMSum        | rouge2   | Optimized | Nonprivate      |   0.0178 | -0.1905 |  0.2361 |    1.0000 |
| SAMSum        | rougeL   | Uniform   | Original        |   0.1832 | -0.2739 |  0.6446 |    1.0000 |
| SAMSum        | rougeL   | Uniform   | Prior           |   0.0169 | -0.0167 |  0.0680 |    1.0000 |
| SAMSum        | rougeL   | Uniform   | Public centroid |   2.2554 |  0.8858 |  3.6535 |    0.0084 |
| SAMSum        | rougeL   | Optimized | Original        |   0.1773 | -0.2758 |  0.6301 |    1.0000 |
| SAMSum        | rougeL   | Optimized | Prior           |   0.0110 | -0.0629 |  0.1076 |    1.0000 |
| SAMSum        | rougeL   | Optimized | Top3            |  -0.0190 | -0.0497 |  0.0005 |    1.0000 |
| SAMSum        | rougeL   | Optimized | Nonprivate      |   0.0147 | -0.1472 |  0.1840 |    1.0000 |