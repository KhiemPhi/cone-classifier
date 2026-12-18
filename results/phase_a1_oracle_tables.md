# Experiment 2: oracle geometry recovery, 100 tasks

Oracle memories use re-encoded old training images, for evaluation only. ± is the SD over seeds, brackets are 95% class-cluster bootstrap intervals, **S** / ns = supported / not supported under the fixed rule (needs 3 seeds).

Seeds finished: ImageNet-A 3, ImageNet-R 3, CUB-200 3


## Accuracy, last session (%)

| geometry | memory | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| class mean | static | 60.76 ± 1.57 | 76.02 ± 0.38 | 85.81 ± 1.16 |
| class mean | transported | 61.40 ± 1.89 | 76.94 ± 0.27 | 87.35 ± 1.03 |
| class mean | oracle | 61.90 ± 2.07 | 76.88 ± 0.43 | 88.21 ± 0.38 |
| class mean | native | 60.90 ± 1.61 | 76.24 ± 0.35 | 85.88 ± 1.21 |
| class mean | full | 61.77 ± 2.36 | 77.06 ± 0.42 | 88.34 ± 0.33 |
| cone, 12 rays | static | 58.85 ± 2.30 | 77.54 ± 0.32 | 86.74 ± 1.18 |
| cone, 12 rays | transported | 59.56 ± 2.55 | 78.55 ± 0.30 | 88.51 ± 0.89 |
| cone, 12 rays | oracle | 60.15 ± 2.26 | 79.17 ± 0.37 | 89.84 ± 0.20 |
| cone, 12 rays | matched | 60.26 ± 2.64 | 78.97 ± 0.46 | 90.10 ± 0.02 |
| cone, 12 rays | native | 59.07 ± 2.19 | 77.70 ± 0.32 | 86.73 ± 1.15 |
| cone, 12 rays | full | 60.19 ± 2.47 | 79.30 ± 0.39 | 89.84 ± 0.23 |
| soft multi-mean, 12 rays | static | 57.89 ± 2.29 | 77.72 ± 0.09 | 86.63 ± 1.25 |
| soft multi-mean, 12 rays | transported | 58.48 ± 2.36 | 78.78 ± 0.39 | 88.03 ± 1.25 |
| soft multi-mean, 12 rays | oracle | 58.83 ± 2.43 | 79.14 ± 0.42 | 89.92 ± 0.09 |
| soft multi-mean, 12 rays | matched | 59.23 ± 2.15 | 79.02 ± 0.46 | 89.69 ± 0.28 |
| soft multi-mean, 12 rays | native | 57.67 ± 2.19 | 77.81 ± 0.19 | 86.61 ± 1.28 |
| soft multi-mean, 12 rays | full | 58.96 ± 2.27 | 79.25 ± 0.55 | 89.72 ± 0.42 |
| cone, 2 rays (exploratory) | static | 60.46 ± 1.79 | 76.92 ± 0.45 | 86.50 ± 1.12 |
| cone, 2 rays (exploratory) | transported | 61.27 ± 2.22 | 78.19 ± 0.55 | 87.98 ± 1.01 |
| cone, 2 rays (exploratory) | oracle | 61.66 ± 1.58 | 78.36 ± 0.63 | 89.67 ± 0.11 |
| cone, 2 rays (exploratory) | native | 60.65 ± 1.56 | 77.13 ± 0.44 | 86.47 ± 1.10 |
| cone, 2 rays (exploratory) | full | 61.73 ± 1.81 | 78.59 ± 0.63 | 89.58 ± 0.02 |

static / transported / oracle / matched share the transported metric; native = static vectors and scatter; full = oracle vectors and scatter.


## Gaps (points) and recovered fraction, last

| geometry | oracle | dataset | oracle minus static | transported minus static | oracle minus transported | gap recovered |
|---|---|---|---|---|---|---|
| class mean | oracle | ImageNet-A | +1.14 [+0.20, +2.20] **S** | +0.64 [+0.00, +1.35] **S** | +0.50 [-0.06, +1.11] ns | 56% [6, 107] |
| class mean | oracle | ImageNet-R | +0.86 [+0.25, +1.50] **S** | +0.92 [+0.45, +1.45] **S** | -0.06 [-0.34, +0.25] ns | 107% [79, 200] |
| class mean | oracle | CUB-200 | +2.40 [+1.33, +3.58] **S** | +1.54 [+0.93, +2.21] **S** | +0.86 [+0.14, +1.63] **S** | 64% [48, 90] |
| cone, 12 rays | oracle | ImageNet-A | +1.29 [+0.31, +2.33] **S** | +0.70 [+0.12, +1.29] **S** | +0.59 [-0.07, +1.34] ns | 54% [19, 110] |
| cone, 12 rays | oracle | ImageNet-R | +1.62 [+0.91, +2.35] **S** | +1.01 [+0.64, +1.41] **S** | +0.62 [+0.16, +1.10] **S** | 62% [48, 83] |
| cone, 12 rays | oracle | CUB-200 | +3.10 [+1.87, +4.44] **S** | +1.77 [+1.08, +2.54] **S** | +1.33 [+0.55, +2.23] **S** | 57% [42, 75] |
| cone, 12 rays | matched | ImageNet-A | +1.40 [+0.42, +2.43] **S** | +0.70 [+0.12, +1.29] **S** | +0.70 [+0.02, +1.43] **S** | 50% [15, 96] |
| cone, 12 rays | matched | ImageNet-R | +1.42 [+0.77, +2.12] **S** | +1.01 [+0.64, +1.41] **S** | +0.42 [+0.03, +0.81] **S** | 71% [56, 97] |
| cone, 12 rays | matched | CUB-200 | +3.36 [+2.16, +4.69] **S** | +1.77 [+1.08, +2.54] **S** | +1.60 [+0.83, +2.46] **S** | 53% [40, 67] |
| soft multi-mean, 12 rays | oracle | ImageNet-A | +0.94 [-0.07, +1.99] ns | +0.59 [+0.02, +1.16] **S** | +0.35 [-0.43, +1.16] ns | undefined |
| soft multi-mean, 12 rays | oracle | ImageNet-R | +1.42 [+0.71, +2.17] **S** | +1.06 [+0.66, +1.49] **S** | +0.36 [-0.07, +0.83] ns | 75% [57, 110] |
| soft multi-mean, 12 rays | oracle | CUB-200 | +3.29 [+2.08, +4.61] **S** | +1.40 [+0.86, +2.05] **S** | +1.89 [+1.00, +2.87] **S** | 42% [31, 58] |
| soft multi-mean, 12 rays | matched | ImageNet-A | +1.34 [+0.33, +2.32] **S** | +0.59 [+0.02, +1.16] **S** | +0.75 [+0.08, +1.43] **S** | 44% [4, 84] |
| soft multi-mean, 12 rays | matched | ImageNet-R | +1.30 [+0.64, +2.05] **S** | +1.06 [+0.66, +1.49] **S** | +0.24 [-0.16, +0.71] ns | 82% [62, 124] |
| soft multi-mean, 12 rays | matched | CUB-200 | +3.07 [+1.82, +4.39] **S** | +1.40 [+0.86, +2.05] **S** | +1.67 [+0.75, +2.67] **S** | 46% [33, 63] |
| cone, 2 rays (exploratory) | oracle | ImageNet-A | +1.21 [+0.16, +2.36] **S** | +0.81 [+0.15, +1.57] **S** | +0.39 [-0.29, +1.13] ns | 67% [23, 169] |
| cone, 2 rays (exploratory) | oracle | ImageNet-R | +1.44 [+0.79, +2.14] **S** | +1.28 [+0.81, +1.76] **S** | +0.17 [-0.14, +0.50] ns | 88% [73, 116] |
| cone, 2 rays (exploratory) | oracle | CUB-200 | +3.17 [+1.93, +4.50] **S** | +1.48 [+0.87, +2.19] **S** | +1.68 [+0.85, +2.60] **S** | 47% [33, 62] |


## Does transport leave cones further from their oracle than means? last

| remaining gap (oracle minus transported) | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| cone12 minus mean | +0.09 [-0.67, +0.87] ns | +0.68 [+0.33, +1.03] **S** | +0.47 [-0.10, +1.15] ns |
| soft12 minus mean | -0.15 [-0.97, +0.72] ns | +0.42 [+0.07, +0.78] **S** | +1.03 [+0.39, +1.75] **S** |
| cone12 minus soft12 | +0.24 [-0.58, +1.07] ns | +0.26 [-0.02, +0.54] ns | -0.57 [-1.05, -0.09] **S** |


## Accuracy, mean of five sessions (%)

| geometry | memory | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| class mean | static | 67.74 ± 2.75 | 80.41 ± 0.61 | 89.41 ± 1.91 |
| class mean | transported | 68.35 ± 3.02 | 81.32 ± 0.62 | 90.77 ± 1.44 |
| class mean | oracle | 68.82 ± 3.09 | 81.24 ± 0.75 | 91.50 ± 0.97 |
| class mean | native | 67.78 ± 2.75 | 80.59 ± 0.62 | 89.45 ± 1.91 |
| class mean | full | 68.73 ± 3.07 | 81.46 ± 0.70 | 91.58 ± 0.90 |
| cone, 12 rays | static | 65.72 ± 3.05 | 81.17 ± 0.47 | 89.73 ± 1.87 |
| cone, 12 rays | transported | 66.37 ± 3.45 | 82.28 ± 0.39 | 91.24 ± 1.28 |
| cone, 12 rays | oracle | 66.87 ± 3.25 | 82.87 ± 0.53 | 92.36 ± 0.53 |
| cone, 12 rays | matched | 66.96 ± 3.38 | 82.67 ± 0.40 | 92.41 ± 0.48 |
| cone, 12 rays | native | 65.93 ± 2.97 | 81.31 ± 0.42 | 89.68 ± 1.88 |
| cone, 12 rays | full | 66.81 ± 3.53 | 82.96 ± 0.53 | 92.35 ± 0.48 |
| soft multi-mean, 12 rays | static | 64.54 ± 3.40 | 81.52 ± 0.18 | 89.59 ± 2.10 |
| soft multi-mean, 12 rays | transported | 65.37 ± 3.80 | 82.64 ± 0.27 | 90.95 ± 1.65 |
| soft multi-mean, 12 rays | oracle | 66.00 ± 3.41 | 82.99 ± 0.42 | 92.41 ± 0.50 |
| soft multi-mean, 12 rays | matched | 65.99 ± 3.56 | 82.93 ± 0.39 | 92.43 ± 0.67 |
| soft multi-mean, 12 rays | native | 64.57 ± 3.37 | 81.70 ± 0.21 | 89.62 ± 2.07 |
| soft multi-mean, 12 rays | full | 65.88 ± 3.52 | 83.01 ± 0.45 | 92.42 ± 0.37 |
| cone, 2 rays (exploratory) | static | 67.34 ± 2.84 | 80.94 ± 0.55 | 89.87 ± 1.87 |
| cone, 2 rays (exploratory) | transported | 68.10 ± 2.98 | 82.20 ± 0.53 | 91.27 ± 1.32 |
| cone, 2 rays (exploratory) | oracle | 68.37 ± 2.77 | 82.32 ± 0.56 | 92.41 ± 0.63 |
| cone, 2 rays (exploratory) | native | 67.44 ± 2.58 | 81.08 ± 0.50 | 89.89 ± 1.85 |
| cone, 2 rays (exploratory) | full | 68.33 ± 2.71 | 82.57 ± 0.52 | 92.45 ± 0.57 |

static / transported / oracle / matched share the transported metric; native = static vectors and scatter; full = oracle vectors and scatter.


## Gaps (points) and recovered fraction, avg5

| geometry | oracle | dataset | oracle minus static | transported minus static | oracle minus transported | gap recovered |
|---|---|---|---|---|---|---|
| class mean | oracle | ImageNet-A | +1.08 [+0.39, +1.80] **S** | +0.61 [+0.08, +1.15] **S** | +0.47 [+0.11, +0.87] **S** | 56% [15, 85] |
| class mean | oracle | ImageNet-R | +0.83 [+0.21, +1.52] **S** | +0.90 [+0.38, +1.51] **S** | -0.08 [-0.32, +0.17] ns | 110% [83, 197] |
| class mean | oracle | CUB-200 | +2.09 [+1.01, +3.34] **S** | +1.36 [+0.75, +2.09] **S** | +0.73 [+0.11, +1.42] **S** | 65% [52, 89] |
| cone, 12 rays | oracle | ImageNet-A | +1.15 [+0.39, +1.93] **S** | +0.64 [+0.11, +1.20] **S** | +0.50 [-0.03, +1.05] ns | 56% [18, 104] |
| cone, 12 rays | oracle | ImageNet-R | +1.70 [+0.95, +2.50] **S** | +1.11 [+0.67, +1.59] **S** | +0.59 [+0.21, +1.01] **S** | 65% [54, 80] |
| cone, 12 rays | oracle | CUB-200 | +2.64 [+1.42, +3.99] **S** | +1.51 [+0.94, +2.19] **S** | +1.12 [+0.40, +1.98] **S** | 57% [45, 76] |
| cone, 12 rays | matched | ImageNet-A | +1.24 [+0.49, +1.99] **S** | +0.64 [+0.11, +1.20] **S** | +0.59 [+0.08, +1.10] **S** | 52% [15, 88] |
| cone, 12 rays | matched | ImageNet-R | +1.49 [+0.80, +2.24] **S** | +1.11 [+0.67, +1.59] **S** | +0.38 [+0.05, +0.75] **S** | 74% [62, 95] |
| cone, 12 rays | matched | CUB-200 | +2.68 [+1.52, +4.02] **S** | +1.51 [+0.94, +2.19] **S** | +1.16 [+0.48, +2.01] **S** | 56% [45, 72] |
| soft multi-mean, 12 rays | oracle | ImageNet-A | +1.46 [+0.69, +2.22] **S** | +0.83 [+0.29, +1.42] **S** | +0.63 [+0.02, +1.29] **S** | 57% [24, 98] |
| soft multi-mean, 12 rays | oracle | ImageNet-R | +1.47 [+0.74, +2.27] **S** | +1.12 [+0.65, +1.63] **S** | +0.35 [-0.03, +0.76] ns | 76% [61, 103] |
| soft multi-mean, 12 rays | oracle | CUB-200 | +2.82 [+1.59, +4.26] **S** | +1.36 [+0.81, +2.07] **S** | +1.47 [+0.68, +2.37] **S** | 48% [36, 63] |
| soft multi-mean, 12 rays | matched | ImageNet-A | +1.45 [+0.66, +2.26] **S** | +0.83 [+0.29, +1.42] **S** | +0.62 [+0.07, +1.18] **S** | 57% [27, 92] |
| soft multi-mean, 12 rays | matched | ImageNet-R | +1.42 [+0.68, +2.22] **S** | +1.12 [+0.65, +1.63] **S** | +0.29 [-0.07, +0.70] ns | 79% [62, 108] |
| soft multi-mean, 12 rays | matched | CUB-200 | +2.83 [+1.60, +4.30] **S** | +1.36 [+0.81, +2.07] **S** | +1.48 [+0.70, +2.41] **S** | 48% [36, 63] |
| cone, 2 rays (exploratory) | oracle | ImageNet-A | +1.03 [+0.16, +2.01] **S** | +0.76 [+0.04, +1.55] **S** | +0.27 [-0.17, +0.74] ns | 74% [16, 141] |
| cone, 2 rays (exploratory) | oracle | ImageNet-R | +1.39 [+0.70, +2.12] **S** | +1.26 [+0.73, +1.84] **S** | +0.13 [-0.14, +0.41] ns | 91% [77, 116] |
| cone, 2 rays (exploratory) | oracle | CUB-200 | +2.54 [+1.43, +3.86] **S** | +1.40 [+0.81, +2.05] **S** | +1.14 [+0.46, +1.91] **S** | 55% [44, 71] |


## Does transport leave cones further from their oracle than means? avg5

| remaining gap (oracle minus transported) | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| cone12 minus mean | +0.03 [-0.51, +0.58] ns | +0.67 [+0.30, +1.06] **S** | +0.39 [-0.07, +0.89] ns |
| soft12 minus mean | +0.15 [-0.46, +0.79] ns | +0.43 [+0.10, +0.78] **S** | +0.73 [+0.19, +1.28] **S** |
| cone12 minus soft12 | -0.12 [-0.69, +0.48] ns | +0.24 [+0.00, +0.49] **S** | -0.34 [-0.72, -0.00] ns |


## Geometric error at the last session (mean over classes, then mean ± SD over seeds)

| quantity | ImageNet-A static | ImageNet-A transported | ImageNet-A re-clustering alone | ImageNet-R static | ImageNet-R transported | ImageNet-R re-clustering alone | CUB-200 static | CUB-200 transported | CUB-200 re-clustering alone |
|---|---|---|---|---|---|---|---|---|---|
| mean error (lower is better) | 0.080 ± 0.013 | 0.051 ± 0.008 |  | 0.084 ± 0.015 | 0.061 ± 0.004 |  | 0.082 ± 0.010 | 0.063 ± 0.008 |  |
| whitened cosine of means | 0.980 ± 0.006 | 0.991 ± 0.003 |  | 0.977 ± 0.003 | 0.991 ± 0.001 |  | 0.988 ± 0.002 | 0.994 ± 0.001 |  |
| ray cosine, matched rays | 0.971 ± 0.006 | 0.977 ± 0.004 |  | 0.970 ± 0.004 | 0.981 ± 0.002 |  | 0.983 ± 0.003 | 0.988 ± 0.002 |  |
| ray cosine, best one-to-one match | 0.938 ± 0.005 | 0.944 ± 0.003 | 0.965 ± 0.000 | 0.926 ± 0.002 | 0.936 ± 0.001 | 0.953 ± 0.001 | 0.963 ± 0.002 | 0.968 ± 0.001 | 0.980 ± 0.001 |
| cone error (lower is better) | 0.061 ± 0.009 | 0.051 ± 0.006 | 0.019 ± 0.000 | 0.072 ± 0.005 | 0.054 ± 0.003 | 0.028 ± 0.001 | 0.039 ± 0.004 | 0.030 ± 0.002 | 0.013 ± 0.001 |
| scatter error (lower is better) | 0.130 ± 0.038 | 0.096 ± 0.022 |  | 0.145 ± 0.018 | 0.143 ± 0.006 |  | 0.138 ± 0.009 | 0.101 ± 0.012 |  |

Re-clustering alone compares the matched oracle with a fresh k-means oracle: no transport method can be expected to do better on those two rows.


## By session: mean drift, mean-error reduction, ray cosine (static, transported)

| tasks seen | ImageNet-A drift | ImageNet-A error reduction | ImageNet-A ray cos static | ImageNet-A ray cos transported | ImageNet-R drift | ImageNet-R error reduction | ImageNet-R ray cos static | ImageNet-R ray cos transported | CUB-200 drift | CUB-200 error reduction | CUB-200 ray cos static | CUB-200 ray cos transported |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20% | 0.026 ± 0.011 | 0.363 ± 0.030 | 0.960 ± 0.007 | 0.966 ± 0.005 | 0.078 ± 0.009 | 0.392 ± 0.009 | 0.946 ± 0.003 | 0.966 ± 0.003 | 0.032 ± 0.004 | 0.268 ± 0.005 | 0.976 ± 0.002 | 0.982 ± 0.001 |
| 40% | 0.031 ± 0.011 | 0.371 ± 0.040 | 0.965 ± 0.007 | 0.971 ± 0.005 | 0.064 ± 0.014 | 0.355 ± 0.051 | 0.957 ± 0.005 | 0.974 ± 0.003 | 0.028 ± 0.004 | 0.242 ± 0.002 | 0.979 ± 0.002 | 0.985 ± 0.001 |
| 60% | 0.030 ± 0.010 | 0.364 ± 0.033 | 0.968 ± 0.005 | 0.974 ± 0.003 | 0.055 ± 0.012 | 0.327 ± 0.055 | 0.963 ± 0.004 | 0.977 ± 0.002 | 0.026 ± 0.005 | 0.235 ± 0.004 | 0.981 ± 0.003 | 0.986 ± 0.002 |
| 80% | 0.030 ± 0.009 | 0.365 ± 0.037 | 0.970 ± 0.005 | 0.976 ± 0.003 | 0.049 ± 0.011 | 0.288 ± 0.071 | 0.968 ± 0.005 | 0.980 ± 0.002 | 0.024 ± 0.004 | 0.232 ± 0.000 | 0.982 ± 0.003 | 0.987 ± 0.002 |
| 100% | 0.030 ± 0.010 | 0.363 ± 0.041 | 0.971 ± 0.006 | 0.977 ± 0.004 | 0.045 ± 0.010 | 0.269 ± 0.089 | 0.970 ± 0.004 | 0.981 ± 0.002 | 0.023 ± 0.004 | 0.232 ± 0.009 | 0.983 ± 0.003 | 0.988 ± 0.002 |


## Drift and transport effectiveness, last session (Spearman over classes that arrived before the last task, per seed)

| dataset | pair | Spearman by seed | within age terciles, by seed |
|---|---|---|---|
| ImageNet-A | drift vs age | +0.99 / +0.99 / +0.99 |  |
| ImageNet-A | drift vs fraction of mean error removed | +0.28 / +0.43 / +0.19 | +0.30 / +0.38 / +0.13 |
| ImageNet-A | drift vs absolute mean error removed | +0.98 / +0.99 / +0.99 | +0.90 / +0.94 / +0.92 |
| ImageNet-A | drift vs ray cosine gained | +0.98 / +0.98 / +0.97 | +0.88 / +0.90 / +0.87 |
| ImageNet-A | drift vs class-mean accuracy gained | +0.31 / +0.33 / +0.26 | +0.00 / +0.01 / +0.05 |
| ImageNet-A | drift vs cone accuracy gained | +0.38 / +0.19 / +0.33 | +0.16 / -0.01 / +0.11 |
| ImageNet-R | drift vs age | +1.00 / +1.00 / +1.00 |  |
| ImageNet-R | drift vs fraction of mean error removed | +0.53 / +0.24 / +0.53 | +0.41 / +0.17 / +0.37 |
| ImageNet-R | drift vs absolute mean error removed | +0.96 / +0.57 / +0.92 | +0.85 / +0.46 / +0.73 |
| ImageNet-R | drift vs ray cosine gained | +0.99 / +0.96 / +0.99 | +0.94 / +0.86 / +0.92 |
| ImageNet-R | drift vs class-mean accuracy gained | +0.43 / +0.31 / +0.32 | +0.28 / +0.15 / +0.21 |
| ImageNet-R | drift vs cone accuracy gained | +0.54 / +0.38 / +0.37 | +0.29 / +0.09 / +0.11 |
| CUB-200 | drift vs age | +0.99 / +0.99 / +1.00 |  |
| CUB-200 | drift vs fraction of mean error removed | +0.43 / +0.38 / +0.47 | +0.37 / +0.29 / +0.30 |
| CUB-200 | drift vs absolute mean error removed | +0.92 / +0.95 / +0.95 | +0.75 / +0.78 / +0.75 |
| CUB-200 | drift vs ray cosine gained | +0.98 / +0.99 / +0.99 | +0.91 / +0.91 / +0.91 |
| CUB-200 | drift vs class-mean accuracy gained | +0.37 / +0.34 / +0.42 | +0.25 / +0.05 / +0.24 |
| CUB-200 | drift vs cone accuracy gained | +0.35 / +0.50 / +0.44 | +0.13 / +0.19 / +0.17 |

Associations over classes, not causal effects.
