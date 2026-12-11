Test set: 58 real images. Primary seed 42.

| Metric | Run A (real only) | Run B (real + cVAE) | B - A |
|---|---|---|---|
| Accuracy | 0.966 | 0.948 | -0.017 |
| Macro F1 | 0.966 | 0.949 | -0.017 |
| circle precision | 1.000 | 1.000 | +0.000 |
| circle recall | 0.938 | 0.875 | -0.062 |
| circle f1 | 0.968 | 0.933 | -0.034 |
| square precision | 1.000 | 0.929 | -0.071 |
| square recall | 0.929 | 0.929 | +0.000 |
| square f1 | 0.963 | 0.929 | -0.034 |
| triangle precision | 0.875 | 0.875 | +0.000 |
| triangle recall | 1.000 | 1.000 | +0.000 |
| triangle f1 | 0.933 | 0.933 | +0.000 |
| star precision | 1.000 | 1.000 | +0.000 |
| star recall | 1.000 | 1.000 | +0.000 |
| star f1 | 1.000 | 1.000 | +0.000 |

Over 5 seeds (42, 43, 44, 45, 46): 

| | Run A | Run B | B - A (paired) |
|---|---|---|---|
| Accuracy | 0.959 ± 0.009 | 0.948 ± 0.017 | -0.010 ± 0.020 (B better in 1, equal 1, A better 3) |
| Macro F1 | 0.959 ± 0.010 | 0.949 ± 0.017 | -0.010 ± 0.020 (B better in 1, equal 1, A better 3) |

McNemar exact test (seed 42): A right/B wrong = 2, A wrong/B right = 1, p = 1.000
One test image = 1.7 accuracy points.
