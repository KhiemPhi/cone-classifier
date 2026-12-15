# Reference results

Mean ± sample standard deviation over class orders (seeds 1993-1997), in percent. A_last is the accuracy after the last task, A_avg the
mean of the accuracies after every task. Per-seed and per-task values are in `reference.json`.

| config | tasks | seeds | SoftHull A_last | SoftHull A_avg | no rescoring A_last | no rescoring A_avg |
|---|---|---|---|---|---|---|
| `imageneta` | 10 | 5 | 66.11 ± 0.71 | 73.93 ± 1.35 | 66.52 ± 0.21 | 74.37 ± 1.12 |
| `imageneta_t20` | 20 | 5 | 64.73 ± 0.64 | 73.19 ± 1.45 | 64.65 ± 0.45 | 73.46 ± 1.03 |
| `imageneta_t50` | 50 | 5 | 62.92 ± 0.98 | 71.68 ± 1.60 | 63.80 ± 0.81 | 72.81 ± 1.56 |
| `imagenetr` | 10 | 5 | 83.07 ± 0.32 | 87.59 ± 0.26 | 82.92 ± 0.15 | 87.46 ± 0.19 |
| `imagenetr_t20` | 20 | 5 | 81.78 ± 0.25 | 86.65 ± 0.29 | 81.86 ± 0.25 | 86.64 ± 0.28 |
| `imagenetr_t50` | 50 | 5 | 80.19 ± 0.34 | 85.29 ± 0.30 | 80.20 ± 0.29 | 85.49 ± 0.27 |
| `cub200` | 10 | 5 | 91.03 ± 0.19 | 93.94 ± 0.87 | 89.68 ± 0.29 | 93.23 ± 0.91 |
| `cub200_t20` | 20 | 5 | 90.67 ± 0.41 | 93.96 ± 0.80 | 88.94 ± 0.15 | 93.00 ± 0.67 |
| `cub200_t50` | 50 | 5 | 90.52 ± 0.40 | 94.00 ± 1.02 | 88.97 ± 0.71 | 93.14 ± 1.13 |
| `cifar100` | 10 | 4 | 92.90 ± 0.13 | 95.39 ± 0.74 | 92.56 ± 0.08 | 95.23 ± 0.77 |
| `cifar100_t20` | 20 | 5 | 92.66 ± 0.14 | 95.40 ± 0.58 | 92.32 ± 0.35 | 95.20 ± 0.62 |
| `cifar100_t50` | 50 | 5 | 92.00 ± 0.30 | 95.11 ± 0.63 | 91.81 ± 0.23 | 94.92 ± 0.59 |
| `vtab` | 5 | 5 | 95.28 ± 0.12 | 95.83 ± 0.09 | 95.47 ± 0.21 | 96.05 ± 0.12 |
