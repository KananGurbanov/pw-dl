Test set: 23 real images. Primary seed 42.

| Metric | Run A (real only) | Run B (real + cVAE) | B - A |
|---|---|---|---|
| Accuracy | 1.000 | 0.957 | -0.043 |
| Macro F1 | 1.000 | 0.953 | -0.047 |
| circle precision | 1.000 | 1.000 | +0.000 |
| circle recall | 1.000 | 1.000 | +0.000 |
| circle f1 | 1.000 | 1.000 | +0.000 |
| square precision | 1.000 | 1.000 | +0.000 |
| square recall | 1.000 | 1.000 | +0.000 |
| square f1 | 1.000 | 1.000 | +0.000 |
| triangle precision | 1.000 | 0.857 | -0.143 |
| triangle recall | 1.000 | 1.000 | +0.000 |
| triangle f1 | 1.000 | 0.923 | -0.077 |
| star precision | 1.000 | 1.000 | +0.000 |
| star recall | 1.000 | 0.800 | -0.200 |
| star f1 | 1.000 | 0.889 | -0.111 |

Over 5 seeds (42, 43, 44, 45, 46): 

| | Run A | Run B | B - A (paired) |
|---|---|---|---|
| Accuracy | 0.983 ± 0.024 | 0.983 ± 0.024 | +0.000 ± 0.031 (B better in 1, equal 3, A better 1) |
| Macro F1 | 0.981 ± 0.026 | 0.981 ± 0.026 | +0.000 ± 0.033 (B better in 1, equal 3, A better 1) |

McNemar exact test (seed 42): A right/B wrong = 1, A wrong/B right = 0, p = 1.000
One test image = 4.3 accuracy points.
