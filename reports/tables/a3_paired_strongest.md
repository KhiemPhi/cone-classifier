# Phase A3: paired comparisons against the strongest matched alternative

Post hoc (PROTOCOL.md, Changes 2). Last test accuracy, points, class intervals; **+**/**−** = all seeds agree and the interval excludes 0, uncorrected. Every rival is tuned on its own dataset's training CV; SoftHull keeps its registered settings.

## 100 tasks: SoftHull minus the strongest rival by training CV (1 positive, 0 negative of 12)

| dataset | rays | SoftHull rule | strongest rival | rival accuracy | SoftHull accuracy | difference (class interval) | per seed | image interval | t interval over seeds | p | Holm p | cell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | class mean | 61.40 | 61.27 | -0.13 [-1.11, +0.84] | +0.00 / +0.13 / -0.53 | [-0.99, +0.68] | [-1.00, +0.73] | 0.7756 | 1.0000 | - |
| ImageNet-A | 2 | evidence-weighted SoftHull | class mean | 61.40 | 61.55 | +0.15 [-0.62, +0.96] | +0.20 / +0.39 / -0.13 | [-0.55, +0.88] | [-0.51, +0.81] | 0.7136 | 1.0000 | - |
| ImageNet-R | 2 | original SoftHull | linear subspace (l2 0.1) | 78.12 | 78.19 | +0.07 [-0.09, +0.23] | +0.07 / +0.17 / -0.02 | [-0.08, +0.22] | [-0.16, +0.30] | 0.3938 | 1.0000 | - |
| ImageNet-R | 2 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 78.12 | 78.31 | +0.19 [-0.04, +0.41] | +0.20 / +0.17 / +0.20 | [+0.00, +0.37] | [+0.14, +0.24] | 0.1169 | 1.0000 | - |
| CUB-200 | 2 | original SoftHull | linear subspace (none 0) | 87.84 | 87.98 | +0.14 [-0.07, +0.37] | +0.00 / +0.17 / +0.25 | [-0.06, +0.37] | [-0.18, +0.46] | 0.2259 | 1.0000 | - |
| CUB-200 | 2 | evidence-weighted SoftHull | linear subspace (none 0) | 87.84 | 87.97 | +0.13 [-0.44, +0.72] | -0.30 / +0.76 / -0.08 | [-0.38, +0.61] | [-1.27, +1.52] | 0.6467 | 1.0000 | - |
| ImageNet-A | 12 | original SoftHull | class mean | 61.40 | 59.56 | -1.84 [-3.44, -0.28] | -1.65 / -1.25 / -2.63 | [-3.18, -0.50] | [-3.61, -0.07] | 0.0250 | 0.2749 | - |
| ImageNet-A | 12 | evidence-weighted SoftHull | class mean | 61.40 | 61.64 | +0.24 [-1.05, +1.53] | -0.46 / +0.46 / +0.72 | [-0.79, +1.32] | [-1.30, +1.79] | 0.6947 | 1.0000 | - |
| ImageNet-R | 12 | original SoftHull | linear subspace (l2 1) | 78.86 | 78.55 | -0.31 [-0.63, +0.01] | -0.28 / -0.30 / -0.35 | [-0.58, -0.01] | [-0.40, -0.22] | 0.0530 | 0.5297 | - |
| ImageNet-R | 12 | evidence-weighted SoftHull | linear subspace (l2 1) | 78.86 | 79.22 | +0.36 [+0.14, +0.59] | +0.53 / +0.43 / +0.10 | [+0.15, +0.56] | [-0.21, +0.92] | 0.0020 | 0.0240 | positive |
| CUB-200 | 12 | original SoftHull | linear subspace (l2 0.1) | 88.58 | 88.51 | -0.07 [-0.32, +0.16] | -0.04 / -0.17 / +0.00 | [-0.30, +0.14] | [-0.29, +0.15] | 0.5967 | 1.0000 | - |
| CUB-200 | 12 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 88.58 | 88.11 | -0.47 [-1.06, +0.14] | -0.55 / -0.21 / -0.64 | [-0.99, +0.06] | [-1.02, +0.09] | 0.1249 | 1.0000 | - |

## 100 tasks: SoftHull minus every own-tuned rival

| dataset | rays | SoftHull rule | class mean | nearest ray | soft multi-prototype | linear subspace | affine hull | convex hull |
|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | -0.13 [-1.11, +0.84] | +0.94 [+0.27, +1.66] **+** | +0.29 [-0.44, +1.01] | -0.07 [-0.37, +0.22] | +3.42 [+2.03, +4.75] **+** | +3.42 [+2.03, +4.75] **+** |
| ImageNet-A | 2 | evidence-weighted SoftHull | +0.15 [-0.62, +0.96] | +1.23 [+0.56, +1.98] **+** | +0.57 [-0.18, +1.35] | +0.22 [-0.27, +0.70] | +3.71 [+2.31, +5.11] **+** | +3.71 [+2.31, +5.11] **+** |
| ImageNet-R | 2 | original SoftHull | +1.26 [+0.66, +1.82] **+** | +0.32 [+0.08, +0.56] **+** | +0.14 [-0.03, +0.31] | +0.07 [-0.09, +0.23] | +1.03 [+0.58, +1.43] **+** | +1.03 [+0.58, +1.44] **+** |
| ImageNet-R | 2 | evidence-weighted SoftHull | +1.37 [+0.85, +1.87] **+** | +0.43 [+0.10, +0.77] **+** | +0.26 [-0.01, +0.52] | +0.19 [-0.04, +0.41] | +1.14 [+0.70, +1.55] **+** | +1.15 [+0.70, +1.56] **+** |
| CUB-200 | 2 | original SoftHull | +0.64 [-0.10, +1.49] | +0.23 [-0.16, +0.64] | +0.10 [-0.24, +0.45] | +0.14 [-0.07, +0.37] | +0.24 [-0.18, +0.66] | +0.30 [-0.13, +0.72] |
| CUB-200 | 2 | evidence-weighted SoftHull | +0.62 [+0.25, +1.07] **+** | +0.21 [-0.42, +0.83] | +0.08 [-0.52, +0.71] | +0.13 [-0.44, +0.72] | +0.23 [-0.36, +0.76] | +0.28 [-0.30, +0.81] |
| ImageNet-A | 12 | original SoftHull | -1.84 [-3.44, -0.28] **−** | +2.85 [+1.86, +4.01] **+** | -0.18 [-1.82, +1.58] | -1.65 [-2.49, -0.80] **−** | +0.86 [+0.20, +1.55] **+** | +4.24 [+1.86, +6.28] **+** |
| ImageNet-A | 12 | evidence-weighted SoftHull | +0.24 [-1.05, +1.53] | +4.94 [+3.84, +6.16] **+** | +1.91 [+0.59, +3.38] **+** | +0.44 [-0.13, +1.03] | +2.94 [+1.83, +4.09] **+** | +6.32 [+3.86, +8.51] **+** |
| ImageNet-R | 12 | original SoftHull | +1.61 [+0.91, +2.31] **+** | +0.66 [+0.26, +1.09] **+** | -0.23 [-0.66, +0.21] | -0.31 [-0.63, +0.01] | +0.70 [+0.33, +1.08] **+** | +3.68 [+2.75, +4.58] **+** |
| ImageNet-R | 12 | evidence-weighted SoftHull | +2.28 [+1.75, +2.81] **+** | +1.32 [+0.78, +1.89] **+** | +0.43 [-0.08, +0.95] | +0.36 [+0.14, +0.59] **+** | +1.37 [+0.87, +1.89] **+** | +4.35 [+3.39, +5.30] **+** |
| CUB-200 | 12 | original SoftHull | +1.16 [+0.23, +2.14] **+** | +1.39 [+0.81, +1.96] **+** | +0.48 [-0.17, +1.12] | -0.07 [-0.32, +0.16] | +0.41 [-0.01, +0.81] | +0.48 [+0.11, +0.87] **+** |
| CUB-200 | 12 | evidence-weighted SoftHull | +0.76 [+0.35, +1.24] **+** | +0.99 [+0.27, +1.75] **+** | +0.08 [-0.53, +0.69] | -0.47 [-1.06, +0.14] | +0.01 [-0.62, +0.70] | +0.08 [-0.60, +0.81] |

## 100 tasks: bound, rival with the best test accuracy (chosen on test data, biased against SoftHull)

| dataset | rays | SoftHull rule | rival | rival accuracy | difference |
|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | class mean | 61.40 | -0.13 [-1.11, +0.84] |
| ImageNet-A | 2 | evidence-weighted SoftHull | class mean | 61.40 | +0.15 [-0.62, +0.96] |
| ImageNet-R | 2 | original SoftHull | linear subspace (l2 0.1) | 78.12 | +0.07 [-0.09, +0.23] |
| ImageNet-R | 2 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 78.12 | +0.19 [-0.04, +0.41] |
| CUB-200 | 2 | original SoftHull | soft multi-prototype (temperature 0.01) | 87.89 | +0.10 [-0.24, +0.45] |
| CUB-200 | 2 | evidence-weighted SoftHull | soft multi-prototype (temperature 0.01) | 87.89 | +0.08 [-0.52, +0.71] |
| ImageNet-A | 12 | original SoftHull | class mean | 61.40 | -1.84 [-3.44, -0.28] **−** |
| ImageNet-A | 12 | evidence-weighted SoftHull | class mean | 61.40 | +0.24 [-1.05, +1.53] |
| ImageNet-R | 12 | original SoftHull | linear subspace (l2 1) | 78.86 | -0.31 [-0.63, +0.01] |
| ImageNet-R | 12 | evidence-weighted SoftHull | linear subspace (l2 1) | 78.86 | +0.36 [+0.14, +0.59] **+** |
| CUB-200 | 12 | original SoftHull | linear subspace (l2 0.1) | 88.58 | -0.07 [-0.32, +0.16] |
| CUB-200 | 12 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 88.58 | -0.47 [-1.06, +0.14] |

## 50 tasks: SoftHull minus the strongest rival by training CV (0 positive, 0 negative of 12)

| dataset | rays | SoftHull rule | strongest rival | rival accuracy | SoftHull accuracy | difference (class interval) | per seed | image interval | t interval over seeds | p | Holm p | cell |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | class mean | 62.43 | 62.15 | -0.29 [-1.15, +0.58] | +0.39 / -0.99 / -0.26 | [-1.05, +0.51] | [-2.00, +1.43] | 0.5437 | 1.0000 | - |
| ImageNet-A | 2 | evidence-weighted SoftHull | class mean | 62.43 | 62.63 | +0.20 [-0.48, +0.88] | +0.99 / -0.13 / -0.26 | [-0.44, +0.88] | [-1.51, +1.90] | 0.5897 | 1.0000 | - |
| ImageNet-R | 2 | original SoftHull | linear subspace (l2 0.1) | 78.93 | 78.86 | -0.08 [-0.21, +0.05] | -0.03 / -0.20 / +0.00 | [-0.21, +0.05] | [-0.34, +0.19] | 0.2339 | 1.0000 | - |
| ImageNet-R | 2 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 78.93 | 78.98 | +0.04 [-0.12, +0.21] | +0.15 / +0.10 / -0.12 | [-0.12, +0.21] | [-0.31, +0.40] | 0.6587 | 1.0000 | - |
| CUB-200 | 2 | original SoftHull | linear subspace (none 0) | 86.16 | 86.37 | +0.21 [-0.07, +0.50] | +0.17 / +0.42 / +0.04 | [-0.03, +0.44] | [-0.27, +0.69] | 0.1509 | 1.0000 | - |
| CUB-200 | 2 | evidence-weighted SoftHull | linear subspace (none 0) | 86.16 | 86.53 | +0.37 [-0.30, +1.02] | +0.34 / +0.68 / +0.08 | [-0.13, +0.88] | [-0.37, +1.11] | 0.2829 | 1.0000 | - |
| ImageNet-A | 12 | original SoftHull | class mean | 62.43 | 61.97 | -0.46 [-2.01, +1.00] | +0.59 / -1.12 / -0.86 | [-1.71, +0.77] | [-2.75, +1.83] | 0.5377 | 1.0000 | - |
| ImageNet-A | 12 | evidence-weighted SoftHull | class mean | 62.43 | 62.54 | +0.11 [-0.92, +1.13] | +0.39 / +0.00 / -0.07 | [-0.79, +1.03] | [-0.51, +0.73] | 0.8426 | 1.0000 | - |
| ImageNet-R | 12 | original SoftHull | linear subspace (l2 1) | 79.49 | 79.18 | -0.32 [-0.67, +0.01] | -0.52 / -0.20 / -0.23 | [-0.57, -0.04] | [-0.75, +0.12] | 0.0540 | 0.6477 | - |
| ImageNet-R | 12 | evidence-weighted SoftHull | linear subspace (l2 1) | 79.49 | 79.54 | +0.04 [-0.20, +0.27] | +0.18 / +0.02 / -0.07 | [-0.17, +0.26] | [-0.27, +0.36] | 0.7416 | 1.0000 | - |
| CUB-200 | 12 | original SoftHull | linear subspace (l2 0.1) | 87.08 | 87.09 | +0.01 [-0.28, +0.33] | +0.08 / -0.17 / +0.13 | [-0.25, +0.28] | [-0.38, +0.41] | 0.9645 | 1.0000 | - |
| CUB-200 | 12 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 87.08 | 86.71 | -0.37 [-0.93, +0.20] | -0.59 / -0.08 / -0.42 | [-0.88, +0.14] | [-1.01, +0.28] | 0.1969 | 1.0000 | - |

## 50 tasks: SoftHull minus every own-tuned rival

| dataset | rays | SoftHull rule | class mean | nearest ray | soft multi-prototype | linear subspace | affine hull | convex hull |
|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | -0.29 [-1.15, +0.58] | +0.72 [+0.15, +1.35] **+** | -0.07 [-0.73, +0.63] | -0.02 [-0.31, +0.29] | +1.80 [+0.57, +3.09] **+** | +1.80 [+0.57, +3.09] **+** |
| ImageNet-A | 2 | evidence-weighted SoftHull | +0.20 [-0.48, +0.88] | +1.21 [+0.52, +1.97] **+** | +0.42 [-0.29, +1.12] | +0.46 [+0.08, +0.87] **+** | +2.28 [+1.09, +3.56] **+** | +2.28 [+1.09, +3.56] **+** |
| ImageNet-R | 2 | original SoftHull | +0.88 [+0.37, +1.36] **+** | +0.09 [-0.11, +0.31] | -0.08 [-0.22, +0.07] | -0.08 [-0.21, +0.05] | +0.82 [+0.39, +1.22] **+** | +0.82 [+0.39, +1.22] **+** |
| ImageNet-R | 2 | evidence-weighted SoftHull | +1.00 [+0.54, +1.48] **+** | +0.21 [-0.06, +0.49] | +0.04 [-0.16, +0.27] | +0.04 [-0.12, +0.21] | +0.94 [+0.50, +1.36] **+** | +0.94 [+0.51, +1.35] **+** |
| CUB-200 | 2 | original SoftHull | +0.42 [-0.33, +1.19] | +0.37 [+0.04, +0.70] **+** | +0.30 [+0.00, +0.57] | +0.21 [-0.07, +0.50] | +0.27 [-0.08, +0.60] | +0.30 [-0.06, +0.63] |
| CUB-200 | 2 | evidence-weighted SoftHull | +0.58 [+0.19, +1.03] **+** | +0.52 [-0.10, +1.17] | +0.45 [-0.17, +1.07] | +0.37 [-0.30, +1.02] | +0.42 [-0.08, +0.93] | +0.45 [-0.06, +0.95] |
| ImageNet-A | 12 | original SoftHull | -0.46 [-2.01, +1.00] | +2.90 [+1.78, +4.19] **+** | +0.70 [-0.95, +2.34] | -0.64 [-1.52, +0.16] | +0.66 [-0.04, +1.39] | +3.18 [+1.09, +5.15] **+** |
| ImageNet-A | 12 | evidence-weighted SoftHull | +0.11 [-0.92, +1.13] | +3.47 [+2.14, +5.04] **+** | +1.27 [-0.08, +2.69] | -0.07 [-0.74, +0.55] | +1.23 [+0.29, +2.24] **+** | +3.75 [+1.65, +5.79] **+** |
| ImageNet-R | 12 | original SoftHull | +1.20 [+0.48, +1.88] **+** | +0.72 [+0.37, +1.15] **+** | -0.04 [-0.37, +0.34] | -0.32 [-0.67, +0.01] | +0.51 [+0.16, +0.88] **+** | +2.98 [+2.21, +3.73] **+** |
| ImageNet-R | 12 | evidence-weighted SoftHull | +1.56 [+1.09, +2.02] **+** | +1.08 [+0.54, +1.73] **+** | +0.32 [-0.13, +0.82] | +0.04 [-0.20, +0.27] | +0.87 [+0.33, +1.46] **+** | +3.34 [+2.47, +4.21] **+** |
| CUB-200 | 12 | original SoftHull | +1.15 [+0.29, +2.01] **+** | +1.36 [+0.77, +1.97] **+** | +0.57 [-0.03, +1.20] | +0.01 [-0.28, +0.33] | +0.04 [-0.38, +0.46] | +0.17 [-0.11, +0.47] |
| CUB-200 | 12 | evidence-weighted SoftHull | +0.76 [+0.30, +1.27] **+** | +0.98 [+0.28, +1.71] **+** | +0.18 [-0.41, +0.78] | -0.37 [-0.93, +0.20] | -0.34 [-0.94, +0.21] | -0.21 [-0.86, +0.39] |

## 50 tasks: bound, rival with the best test accuracy (chosen on test data, biased against SoftHull)

| dataset | rays | SoftHull rule | rival | rival accuracy | difference |
|---|---|---|---|---|---|
| ImageNet-A | 2 | original SoftHull | class mean | 62.43 | -0.29 [-1.15, +0.58] |
| ImageNet-A | 2 | evidence-weighted SoftHull | class mean | 62.43 | +0.20 [-0.48, +0.88] |
| ImageNet-R | 2 | original SoftHull | soft multi-prototype (temperature 0.03) | 78.93 | -0.08 [-0.22, +0.07] |
| ImageNet-R | 2 | evidence-weighted SoftHull | soft multi-prototype (temperature 0.03) | 78.93 | +0.04 [-0.16, +0.27] |
| CUB-200 | 2 | original SoftHull | linear subspace (none 0) | 86.16 | +0.21 [-0.07, +0.50] |
| CUB-200 | 2 | evidence-weighted SoftHull | linear subspace (none 0) | 86.16 | +0.37 [-0.30, +1.02] |
| ImageNet-A | 12 | original SoftHull | linear subspace (l2 1) | 62.61 | -0.64 [-1.52, +0.16] |
| ImageNet-A | 12 | evidence-weighted SoftHull | linear subspace (l2 1) | 62.61 | -0.07 [-0.74, +0.55] |
| ImageNet-R | 12 | original SoftHull | linear subspace (l2 1) | 79.49 | -0.32 [-0.67, +0.01] |
| ImageNet-R | 12 | evidence-weighted SoftHull | linear subspace (l2 1) | 79.49 | +0.04 [-0.20, +0.27] |
| CUB-200 | 12 | original SoftHull | linear subspace (l2 0.1) | 87.08 | +0.01 [-0.28, +0.33] |
| CUB-200 | 12 | evidence-weighted SoftHull | linear subspace (l2 0.1) | 87.08 | -0.37 [-0.93, +0.20] |
