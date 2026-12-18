# SoftHull attribution: generated tables

± is the SD over class-order seeds. Brackets are 95% class-cluster bootstrap intervals. **S** = supported and ns = not supported under the rule in PROTOCOL.md. Points = percentage points of accuracy.

## 1. Audit

| run | tasks intact | all training images | map error | predictions | resumed |
|---|---|---|---|---|---|
| cub200:1993:100 | 100 | True | 3e-09 | True | False |
| cub200:1993:50 | 50 | True | 2e-09 | True | False |
| cub200:1994:100 | 100 | True | 3e-09 | True | False |
| cub200:1994:50 | 50 | True | 2e-09 | True | False |
| cub200:1995:100 | 100 | True | 3e-09 | True | False |
| cub200:1995:50 | 50 | True | 2e-09 | True | False |
| imageneta:1993:100 | 100 | True | 3e-09 | True | True |
| imageneta:1993:50 | 50 | True | 7e-10 | True | False |
| imageneta:1994:100 | 100 | True | 4e-09 | True | False |
| imageneta:1994:50 | 50 | True | 1e-09 | True | False |
| imageneta:1995:100 | 100 | True | 8e-10 | True | False |
| imageneta:1995:50 | 50 | True | 2e-09 | True | False |
| imagenetr:1993:100 | 100 | True | 2e-09 | True | False |
| imagenetr:1993:50 | 50 | True | 4e-09 | True | False |
| imagenetr:1994:100 | 100 | True | 3e-09 | True | False |
| imagenetr:1994:50 | 50 | True | 2e-09 | True | False |
| imagenetr:1995:100 | 100 | True | 4e-09 | True | False |
| imagenetr:1995:50 | 50 | True | 2e-09 | True | False |


## 100 tasks (seeds finished: ImageNet-A 3, ImageNet-R 3, CUB-200 3)


### 2. Matched geometries, K = 12, lam 0.01, last accuracy (%) and SoftHull minus geometry (points)

| geometry | ImageNet-A | SoftHull minus it | ImageNet-R | SoftHull minus it | CUB-200 | SoftHull minus it |
|---|---|---|---|---|---|---|
| class mean | 61.40 ± 1.89 | -1.84 [-3.44, -0.28] **S** | 76.94 ± 0.27 | +1.61 [+0.91, +2.31] **S** | 87.35 ± 1.03 | +1.16 [+0.23, +2.14] **S** |
| nearest ray | 56.70 ± 2.24 | +2.85 [+1.86, +4.01] **S** | 77.89 ± 0.16 | +0.66 [+0.26, +1.09] **S** | 87.12 ± 0.44 | +1.39 [+0.81, +1.96] **S** |
| soft multi-mean (tau 0.03, CV) | 58.48 ± 2.36 | +1.08 [-0.14, +2.37] ns | 78.78 ± 0.39 | -0.23 [-0.66, +0.21] ns | 88.03 ± 1.25 | +0.48 [-0.17, +1.12] ns |
| linear subspace | 59.10 ± 2.52 | +0.46 [+0.09, +0.84] ns | 77.99 ± 0.36 | +0.56 [+0.21, +0.92] **S** | 88.41 ± 0.96 | +0.10 [-0.20, +0.42] ns |
| affine hull | 57.25 ± 2.46 | +2.30 [+0.98, +3.59] **S** | 73.81 ± 0.14 | +4.74 [+3.65, +5.86] **S** | 88.21 ± 1.02 | +0.30 [-0.13, +0.70] ns |
| convex hull | 55.65 ± 3.22 | +3.91 [+2.07, +5.61] **S** | 74.86 ± 0.53 | +3.69 [+2.75, +4.59] **S** | 88.10 ± 0.87 | +0.41 [+0.04, +0.80] **S** |
| cone (SoftHull) | 59.56 ± 2.55 |  | 78.55 ± 0.30 |  | 88.51 ± 0.89 |  |


### 2. Matched geometries, K = 12, lam 0.01, avg5 accuracy (%) and SoftHull minus geometry (points)

| geometry | ImageNet-A | SoftHull minus it | ImageNet-R | SoftHull minus it | CUB-200 | SoftHull minus it |
|---|---|---|---|---|---|---|
| class mean | 68.35 ± 3.02 | -1.98 [-3.29, -0.72] **S** | 81.32 ± 0.62 | +0.97 [+0.32, +1.62] **S** | 90.77 ± 1.44 | +0.47 [-0.30, +1.20] ns |
| nearest ray | 63.21 ± 3.39 | +3.16 [+2.06, +4.34] **S** | 81.74 ± 0.18 | +0.54 [+0.20, +0.96] **S** | 90.42 ± 1.46 | +0.82 [+0.40, +1.27] **S** |
| soft multi-mean (tau 0.03, CV) | 65.37 ± 3.80 | +0.99 [-0.11, +2.22] ns | 82.64 ± 0.27 | -0.36 [-0.82, +0.11] ns | 90.95 ± 1.65 | +0.29 [-0.19, +0.74] ns |
| linear subspace | 66.09 ± 3.62 | +0.28 [-0.11, +0.70] ns | 81.82 ± 0.16 | +0.46 [+0.15, +0.77] **S** | 91.16 ± 1.58 | +0.09 [-0.14, +0.33] ns |
| affine hull | 62.00 ± 3.43 | +4.36 [+2.37, +6.32] **S** | 76.13 ± 1.07 | +6.15 [+4.69, +7.54] **S** | 91.13 ± 1.57 | +0.11 [-0.17, +0.39] ns |
| convex hull | 60.45 ± 3.92 | +5.92 [+3.25, +8.25] **S** | 77.63 ± 1.12 | +4.65 [+3.60, +5.67] **S** | 90.91 ± 1.39 | +0.33 [+0.01, +0.66] **S** |
| cone (SoftHull) | 66.37 ± 3.45 |  | 82.28 ± 0.39 |  | 91.24 ± 1.28 |  |


### 2b. The same four hulls without a penalty (lam 0), last accuracy

| geometry | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| linear subspace | 58.94 ± 2.61 | 77.85 ± 0.25 | 88.27 ± 0.98 |
| affine hull | 58.70 ± 2.69 | 77.85 ± 0.25 | 88.27 ± 0.98 |
| convex hull | 55.65 ± 3.22 | 74.87 ± 0.51 | 88.03 ± 0.84 |
| cone | 59.58 ± 2.63 | 78.53 ± 0.33 | 88.54 ± 0.98 |


### 2c. What each constraint does, K = 12, lam 0.01, last accuracy (points)

| constraint | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| nonnegativity (a >= 0) | -0.57 [-1.38, +0.23] ns | +0.81 [+0.44, +1.21] **S** | -0.01 [-0.33, +0.31] ns |
| sum to one | -2.87 [-4.25, -1.41] **S** | -3.94 [-4.92, -2.93] **S** | -0.30 [-0.66, +0.04] ns |
| interaction | -2.06 [-3.42, -0.68] **S** | +0.49 [-0.29, +1.27] ns | -0.21 [-0.59, +0.14] ns |


### 3. Stored-vector transport and scatter transport, separated (points)

| memory | transported part | metric | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|---|
| class mean | vectors | last | +0.56 [-0.05, +1.25] ns | +0.89 [+0.43, +1.39] **S** | +1.49 [+0.88, +2.14] **S** |
| class mean | vectors | avg5 | +0.62 [+0.10, +1.16] **S** | +0.83 [+0.31, +1.43] **S** | +1.34 [+0.74, +2.05] **S** |
| class mean | scatter | last | -0.05 [-0.18, +0.07] ns | -0.19 [-0.29, -0.10] **S** | -0.02 [-0.07, +0.03] ns |
| class mean | scatter | avg5 | -0.05 [-0.15, +0.04] ns | -0.10 [-0.17, -0.04] **S** | -0.02 [-0.07, +0.02] ns |
| class mean | vectors x scatter | last | +0.15 [-0.04, +0.35] ns | +0.07 [-0.07, +0.20] ns | +0.10 [+0.00, +0.20] ns |
| class mean | vectors x scatter | avg5 | -0.02 [-0.17, +0.14] ns | +0.14 [+0.03, +0.26] **S** | +0.05 [-0.04, +0.14] ns |
| cone | vectors | last | +0.52 [-0.06, +1.07] ns | +1.09 [+0.72, +1.49] **S** | +1.77 [+1.08, +2.53] **S** |
| cone | vectors | avg5 | +0.66 [+0.15, +1.20] **S** | +1.20 [+0.76, +1.68] **S** | +1.48 [+0.90, +2.16] **S** |
| cone | scatter | last | -0.19 [-0.45, +0.06] ns | -0.27 [-0.42, -0.11] **S** | +0.05 [-0.11, +0.21] ns |
| cone | scatter | avg5 | -0.01 [-0.25, +0.24] ns | -0.16 [-0.30, -0.03] **S** | +0.03 [-0.08, +0.14] ns |
| cone | vectors x scatter | last | +0.37 [+0.06, +0.70] **S** | -0.18 [-0.35, +0.00] ns | -0.01 [-0.25, +0.21] ns |
| cone | vectors x scatter | avg5 | -0.03 [-0.31, +0.25] ns | -0.17 [-0.35, -0.01] **S** | +0.07 [-0.08, +0.22] ns |
| cone | build scatter only | last | -0.13 [-0.36, +0.09] ns | -0.17 [-0.31, -0.04] **S** | +0.01 [-0.14, +0.17] ns |
| cone | scoring scatter only | last | -0.06 [-0.17, +0.04] ns | -0.09 [-0.16, -0.02] **S** | +0.04 [-0.01, +0.08] ns |

| memory | vectors | scatter | ImageNet-A last (%) | ImageNet-R last (%) | CUB-200 last (%) |
|---|---|---|---|---|---|
| class mean | st | st | 60.90 ± 1.61 | 76.24 ± 0.35 | 85.88 ± 1.21 |
| class mean | st | tr | 60.76 ± 1.57 | 76.02 ± 0.38 | 85.81 ± 1.16 |
| class mean | tr | st | 61.38 ± 1.81 | 77.10 ± 0.22 | 87.32 ± 1.01 |
| class mean | tr | tr | 61.40 ± 1.89 | 76.94 ± 0.27 | 87.35 ± 1.03 |
| cone | st | st | 59.23 ± 2.15 | 77.72 ± 0.21 | 86.68 ± 1.02 |
| cone | st | tr | 58.85 ± 2.30 | 77.54 ± 0.32 | 86.74 ± 1.18 |
| cone | tr | st | 59.56 ± 2.49 | 78.91 ± 0.17 | 88.46 ± 1.02 |
| cone | tr | tr | 59.56 ± 2.55 | 78.55 ± 0.30 | 88.51 ± 0.89 |


### 5. Ray count, cone, lam 0.01 (2 rays: exploratory, first chosen on test data)

| K | ImageNet-A last | minus class mean | rays/class | active | MB | ImageNet-R last | minus class mean | rays/class | active | MB | CUB-200 last | minus class mean | rays/class | active | MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 61.33 ± 2.04 | -0.07 [-0.34, +0.21] ns | 1.0 | 1.00 | 0.61 | 76.91 ± 0.20 | -0.03 [-0.12, +0.07] ns | 1.0 | 1.00 | 0.61 | 87.32 ± 0.91 | -0.03 [-0.14, +0.09] ns | 1.0 | 1.00 | 0.61 |
| 2 | 61.27 ± 2.22 | -0.13 [-1.11, +0.84] ns | 2.0 | 1.79 | 1.23 | 78.19 ± 0.55 | +1.26 [+0.66, +1.82] **S** | 2.0 | 1.60 | 1.23 | 87.98 ± 1.01 | +0.64 [-0.10, +1.49] ns | 2.0 | 1.74 | 1.23 |
| 4 | 60.48 ± 1.29 | -0.92 [-2.23, +0.36] ns | 4.0 | 3.06 | 2.44 | 78.19 ± 0.65 | +1.26 [+0.68, +1.81] **S** | 4.0 | 2.51 | 2.46 | 88.15 ± 1.32 | +0.81 [-0.08, +1.72] ns | 4.0 | 2.90 | 2.46 |
| 8 | 59.64 ± 2.51 | -1.76 [-3.28, -0.25] **S** | 7.7 | 4.99 | 4.72 | 78.52 ± 0.48 | +1.58 [+0.94, +2.22] **S** | 8.0 | 3.77 | 4.92 | 88.31 ± 0.91 | +0.96 [+0.04, +1.87] **S** | 8.0 | 4.63 | 4.92 |
| 12 | 59.56 ± 2.55 | -1.84 [-3.44, -0.28] **S** | 10.9 | 6.27 | 6.68 | 78.55 ± 0.30 | +1.61 [+0.91, +2.31] **S** | 12.0 | 4.58 | 7.37 | 88.51 ± 0.89 | +1.16 [+0.23, +2.14] **S** | 12.0 | 5.99 | 7.37 |
| 24 | 59.69 ± 2.55 | -1.71 [-3.31, -0.08] **S** | 17.7 | 9.63 | 10.88 | 78.71 ± 0.25 | +1.77 [+1.05, +2.51] **S** | 24.0 | 6.52 | 14.75 | 88.49 ± 0.75 | +1.15 [+0.14, +2.21] **S** | 24.0 | 9.89 | 14.75 |

One class mean per class: 0.61 MB; shared metric: 2.36 MB (float32).


### CV-selected settings (training images only), last accuracy

| method | setting (kind, K, penalty, lam or tau) | CV mean (%) | ImageNet-A | minus class mean | ImageNet-R | minus class mean | CUB-200 | minus class mean |
|---|---|---|---|---|---|---|---|---|
| class mean | mean, vec-tr, met-tr | 76.18 | 61.40 ± 1.89 |  | 76.94 ± 0.27 |  | 87.35 ± 1.03 |  |
| nearest ray | nearest, 1, -, 0 | 76.17 | 61.33 ± 2.04 | -0.07 [-0.34, +0.21] ns | 76.91 ± 0.20 | -0.03 [-0.12, +0.07] ns | 87.32 ± 0.91 | -0.03 [-0.14, +0.09] ns |
| nearest ray (K = 12) | nearest, 12, -, 0 | 74.62 | 56.70 ± 2.24 | -4.70 [-6.74, -2.81] **S** | 77.89 ± 0.16 | +0.96 [+0.10, +1.71] **S** | 87.12 ± 0.44 | -0.23 [-1.17, +0.71] ns |
| soft multi-mean | soft, 2, -, 0.03 | 76.32 | 60.98 ± 1.56 | -0.42 [-1.48, +0.66] ns | 78.06 ± 0.58 | +1.12 [+0.46, +1.73] **S** | 87.74 ± 0.99 | +0.40 [-0.42, +1.22] ns |
| soft multi-mean (K = 12) | soft, 12, -, 0.03 | 75.63 | 58.48 ± 2.36 | -2.92 [-5.01, -1.03] **S** | 78.78 ± 0.39 | +1.84 [+1.06, +2.60] **S** | 88.03 ± 1.25 | +0.68 [-0.09, +1.49] ns |
| subspace | subspace, 24, l2, 1 | 76.69 | 60.72 ± 1.85 | -0.68 [-2.25, +0.85] ns | 78.97 ± 0.33 | +2.03 [+1.38, +2.67] **S** | 88.24 ± 0.87 | +0.89 [+0.21, +1.55] **S** |
| subspace (K = 12) | subspace, 12, l2, 1 | 76.57 | 61.20 ± 1.82 | -0.20 [-1.60, +1.17] ns | 78.86 ± 0.27 | +1.92 [+1.37, +2.52] **S** | 87.22 ± 0.73 | -0.13 [-1.01, +0.69] ns |
| affine hull | affine, 1, none, 0 | 76.17 | 61.33 ± 2.04 | -0.07 [-0.34, +0.21] ns | 76.91 ± 0.20 | -0.03 [-0.12, +0.07] ns | 87.32 ± 0.91 | -0.03 [-0.14, +0.09] ns |
| affine hull (K = 12) | affine, 12, none, 0 | 75.86 | 58.70 ± 2.69 | -2.70 [-4.58, -0.90] **S** | 77.85 ± 0.25 | +0.91 [+0.06, +1.72] **S** | 88.27 ± 0.98 | +0.92 [-0.14, +1.99] ns |
| convex hull | convex, 1, none, 0 | 76.17 | 61.33 ± 2.04 | -0.07 [-0.34, +0.21] ns | 76.91 ± 0.20 | -0.03 [-0.12, +0.07] ns | 87.32 ± 0.91 | -0.03 [-0.14, +0.09] ns |
| convex hull (K = 12) | convex, 12, none, 0 | 73.62 | 55.65 ± 3.22 | -5.75 [-7.68, -3.72] **S** | 74.87 ± 0.51 | -2.07 [-3.12, -1.07] **S** | 88.03 ± 0.84 | +0.68 [-0.27, +1.63] ns |
| cone, l2 or none | cone, 24, l2, 1 | 76.81 | 60.65 ± 1.53 | -0.75 [-2.26, +0.68] ns | 79.09 ± 0.29 | +2.15 [+1.55, +2.76] **S** | 88.11 ± 0.81 | +0.76 [+0.11, +1.41] **S** |
| cone, l2 or none (K = 12) | cone, 12, l2, 1 | 76.62 | 61.33 ± 2.07 | -0.07 [-1.45, +1.30] ns | 78.87 ± 0.30 | +1.93 [+1.38, +2.50] **S** | 87.18 ± 0.73 | -0.17 [-1.05, +0.65] ns |
| cone, any penalty | cone, 24, kl2, 1 | 76.84 | 61.29 ± 2.24 | -0.11 [-1.47, +1.23] ns | 79.07 ± 0.27 | +2.13 [+1.58, +2.68] **S** | 87.87 ± 0.93 | +0.52 [-0.11, +1.12] ns |
| cone, any penalty (K = 12) | cone, 12, l2, 1 | 76.62 | 61.33 ± 2.07 | -0.07 [-1.45, +1.30] ns | 78.87 ± 0.30 | +1.93 [+1.38, +2.50] **S** | 87.18 ± 0.73 | -0.17 [-1.05, +0.65] ns |


## 50 tasks (seeds finished: ImageNet-A 3, ImageNet-R 3, CUB-200 3)


### 2. Matched geometries, K = 12, lam 0.01, last accuracy (%) and SoftHull minus geometry (points)

| geometry | ImageNet-A | SoftHull minus it | ImageNet-R | SoftHull minus it | CUB-200 | SoftHull minus it |
|---|---|---|---|---|---|---|
| class mean | 62.43 ± 1.17 | -0.46 [-2.01, +1.00] ns | 77.98 ± 0.25 | +1.20 [+0.48, +1.88] **S** | 85.95 ± 0.20 | +1.15 [+0.29, +2.01] **S** |
| nearest ray | 59.07 ± 0.56 | +2.90 [+1.78, +4.19] **S** | 78.46 ± 0.16 | +0.72 [+0.37, +1.15] **S** | 85.74 ± 0.31 | +1.36 [+0.77, +1.97] **S** |
| soft multi-mean (tau 0.03, CV) | 60.24 ± 0.56 | +1.73 [+0.63, +3.00] **S** | 79.22 ± 0.22 | -0.04 [-0.37, +0.34] ns | 86.53 ± 0.34 | +0.57 [-0.03, +1.20] ns |
| linear subspace | 61.47 ± 0.89 | +0.50 [-0.05, +1.06] ns | 78.68 ± 0.49 | +0.49 [+0.15, +0.83] **S** | 86.75 ± 0.61 | +0.34 [-0.04, +0.71] ns |
| affine hull | 59.80 ± 0.46 | +2.17 [+0.75, +3.69] **S** | 75.24 ± 0.77 | +3.93 [+3.04, +4.83] **S** | 86.77 ± 0.26 | +0.33 [-0.04, +0.69] ns |
| convex hull | 59.16 ± 0.32 | +2.81 [+1.04, +4.44] **S** | 76.22 ± 0.25 | +2.96 [+2.18, +3.70] **S** | 86.91 ± 0.30 | +0.18 [-0.10, +0.48] ns |
| cone (SoftHull) | 61.97 ± 0.32 |  | 79.18 ± 0.22 |  | 87.09 ± 0.43 |  |


### 2. Matched geometries, K = 12, lam 0.01, avg5 accuracy (%) and SoftHull minus geometry (points)

| geometry | ImageNet-A | SoftHull minus it | ImageNet-R | SoftHull minus it | CUB-200 | SoftHull minus it |
|---|---|---|---|---|---|---|
| class mean | 70.16 ± 1.01 | -1.15 [-2.34, -0.05] **S** | 82.30 ± 0.24 | +0.91 [+0.33, +1.45] **S** | 89.63 ± 0.87 | +0.41 [-0.33, +1.13] ns |
| nearest ray | 66.14 ± 1.87 | +2.86 [+1.91, +3.99] **S** | 82.62 ± 0.31 | +0.59 [+0.24, +0.96] **S** | 89.21 ± 0.97 | +0.82 [+0.40, +1.27] **S** |
| soft multi-mean (tau 0.03, CV) | 67.58 ± 1.79 | +1.42 [+0.44, +2.54] **S** | 83.24 ± 0.31 | -0.03 [-0.40, +0.39] ns | 89.79 ± 0.99 | +0.25 [-0.26, +0.76] ns |
| linear subspace | 68.34 ± 1.62 | +0.66 [+0.36, +1.01] **S** | 82.72 ± 0.44 | +0.48 [+0.22, +0.79] **S** | 89.79 ± 0.91 | +0.25 [+0.02, +0.48] **S** |
| affine hull | 65.18 ± 1.17 | +3.83 [+2.12, +5.54] **S** | 78.19 ± 0.50 | +5.02 [+3.78, +6.18] **S** | 89.74 ± 1.05 | +0.30 [+0.03, +0.58] **S** |
| convex hull | 64.41 ± 1.71 | +4.60 [+2.46, +6.64] **S** | 79.57 ± 0.22 | +3.64 [+2.76, +4.48] **S** | 89.86 ± 0.94 | +0.18 [-0.02, +0.39] ns |
| cone (SoftHull) | 69.01 ± 1.33 |  | 83.21 ± 0.31 |  | 90.04 ± 0.85 |  |


### 2b. The same four hulls without a penalty (lam 0), last accuracy

| geometry | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| linear subspace | 61.40 ± 0.82 | 78.67 ± 0.52 | 86.57 ± 0.49 |
| affine hull | 61.31 ± 0.99 | 78.67 ± 0.52 | 86.57 ± 0.49 |
| convex hull | 59.23 ± 0.38 | 76.19 ± 0.26 | 86.92 ± 0.28 |
| cone | 61.95 ± 0.35 | 79.15 ± 0.24 | 87.12 ± 0.52 |


### 2c. What each constraint does, K = 12, lam 0.01, last accuracy (points)

| constraint | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| nonnegativity (a >= 0) | -0.07 [-0.84, +0.75] ns | +0.74 [+0.40, +1.08] **S** | +0.24 [-0.10, +0.56] ns |
| sum to one | -2.24 [-3.70, -0.76] **S** | -3.20 [-4.04, -2.35] **S** | -0.08 [-0.36, +0.20] ns |
| interaction | -1.14 [-2.41, +0.13] ns | +0.48 [-0.05, +1.01] ns | -0.20 [-0.53, +0.13] ns |


### 3. Stored-vector transport and scatter transport, separated (points)

| memory | transported part | metric | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|---|
| class mean | vectors | last | +2.66 [+1.28, +4.20] **S** | +0.72 [+0.32, +1.14] **S** | +2.21 [+1.50, +3.03] **S** |
| class mean | vectors | avg5 | +2.67 [+1.23, +4.32] **S** | +0.75 [+0.36, +1.18] **S** | +2.34 [+1.48, +3.35] **S** |
| class mean | scatter | last | +0.24 [+0.06, +0.43] **S** | -0.02 [-0.12, +0.07] ns | +0.10 [+0.03, +0.17] ns |
| class mean | scatter | avg5 | +0.10 [-0.03, +0.23] ns | +0.01 [-0.07, +0.10] ns | +0.06 [+0.00, +0.13] **S** |
| class mean | vectors x scatter | last | +0.04 [-0.28, +0.37] ns | +0.17 [+0.01, +0.34] **S** | -0.11 [-0.24, +0.01] ns |
| class mean | vectors x scatter | avg5 | +0.18 [-0.05, +0.43] ns | -0.02 [-0.11, +0.07] ns | -0.16 [-0.28, -0.06] **S** |
| cone | vectors | last | +2.22 [+1.07, +3.47] **S** | +1.01 [+0.67, +1.36] **S** | +2.81 [+2.01, +3.61] **S** |
| cone | vectors | avg5 | +2.40 [+1.06, +4.00] **S** | +1.14 [+0.70, +1.59] **S** | +2.55 [+1.73, +3.51] **S** |
| cone | scatter | last | -0.07 [-0.34, +0.22] ns | -0.06 [-0.21, +0.09] ns | -0.08 [-0.26, +0.11] ns |
| cone | scatter | avg5 | +0.08 [-0.16, +0.31] ns | -0.04 [-0.15, +0.09] ns | +0.04 [-0.07, +0.17] ns |
| cone | vectors x scatter | last | -0.26 [-0.74, +0.20] ns | -0.06 [-0.24, +0.12] ns | -0.01 [-0.21, +0.18] ns |
| cone | vectors x scatter | avg5 | +0.11 [-0.14, +0.36] ns | -0.07 [-0.21, +0.07] ns | -0.06 [-0.22, +0.10] ns |
| cone | build scatter only | last | -0.03 [-0.29, +0.21] ns | +0.03 [-0.09, +0.17] ns | -0.12 [-0.29, +0.05] ns |
| cone | scoring scatter only | last | -0.03 [-0.18, +0.11] ns | -0.10 [-0.18, -0.01] ns | +0.05 [-0.00, +0.09] ns |

| memory | vectors | scatter | ImageNet-A last (%) | ImageNet-R last (%) | CUB-200 last (%) |
|---|---|---|---|---|---|
| class mean | st | st | 59.53 ± 0.89 | 77.28 ± 0.33 | 83.64 ± 0.47 |
| class mean | st | tr | 59.75 ± 1.05 | 77.17 ± 0.39 | 83.80 ± 0.43 |
| class mean | tr | st | 62.17 ± 1.06 | 77.92 ± 0.33 | 85.91 ± 0.20 |
| class mean | tr | tr | 62.43 ± 1.17 | 77.98 ± 0.25 | 85.95 ± 0.20 |
| cone | st | st | 59.82 ± 0.76 | 78.23 ± 0.55 | 84.37 ± 0.87 |
| cone | st | tr | 59.89 ± 0.88 | 78.20 ± 0.43 | 84.29 ± 1.05 |
| cone | tr | st | 62.17 ± 0.55 | 79.27 ± 0.53 | 87.18 ± 0.30 |
| cone | tr | tr | 61.97 ± 0.32 | 79.18 ± 0.22 | 87.09 ± 0.43 |


### 5. Ray count, cone, lam 0.01 (2 rays: exploratory, first chosen on test data)

| K | ImageNet-A last | minus class mean | rays/class | active | MB | ImageNet-R last | minus class mean | rays/class | active | MB | CUB-200 last | minus class mean | rays/class | active | MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 62.34 ± 0.73 | -0.09 [-0.38, +0.20] ns | 1.0 | 1.00 | 0.61 | 77.94 ± 0.27 | -0.04 [-0.13, +0.05] ns | 1.0 | 1.00 | 0.61 | 86.01 ± 0.22 | +0.06 [-0.06, +0.19] ns | 1.0 | 1.00 | 0.61 |
| 2 | 62.15 ± 0.51 | -0.29 [-1.15, +0.58] ns | 2.0 | 1.78 | 1.23 | 78.86 ± 0.06 | +0.88 [+0.37, +1.36] **S** | 2.0 | 1.61 | 1.23 | 86.37 ± 0.31 | +0.42 [-0.33, +1.19] ns | 2.0 | 1.72 | 1.23 |
| 4 | 61.88 ± 0.59 | -0.55 [-1.82, +0.67] ns | 4.0 | 3.03 | 2.44 | 78.87 ± 0.28 | +0.89 [+0.26, +1.47] **S** | 4.0 | 2.50 | 2.46 | 86.53 ± 0.47 | +0.58 [-0.27, +1.47] ns | 4.0 | 2.87 | 2.46 |
| 8 | 61.80 ± 0.65 | -0.64 [-2.09, +0.77] ns | 7.7 | 4.92 | 4.72 | 79.13 ± 0.28 | +1.15 [+0.50, +1.78] **S** | 8.0 | 3.74 | 4.92 | 86.74 ± 0.25 | +0.79 [-0.06, +1.64] ns | 8.0 | 4.54 | 4.92 |
| 12 | 61.97 ± 0.32 | -0.46 [-2.01, +1.00] ns | 10.9 | 6.21 | 6.68 | 79.18 ± 0.22 | +1.20 [+0.48, +1.88] **S** | 12.0 | 4.56 | 7.37 | 87.09 ± 0.43 | +1.15 [+0.29, +2.01] **S** | 12.0 | 5.84 | 7.37 |
| 24 | 61.69 ± 0.69 | -0.75 [-2.37, +0.71] ns | 17.7 | 9.39 | 10.88 | 79.02 ± 0.27 | +1.04 [+0.28, +1.76] **S** | 24.0 | 6.47 | 14.75 | 87.05 ± 0.21 | +1.10 [+0.16, +2.04] **S** | 24.0 | 9.48 | 14.75 |

One class mean per class: 0.61 MB; shared metric: 2.36 MB (float32).


### CV-selected settings (training images only), last accuracy

| method | setting (kind, K, penalty, lam or tau) | CV mean (%) | ImageNet-A | minus class mean | ImageNet-R | minus class mean | CUB-200 | minus class mean |
|---|---|---|---|---|---|---|---|---|
| class mean | mean, vec-tr, met-tr | 76.18 | 62.43 ± 1.17 |  | 77.98 ± 0.25 |  | 85.95 ± 0.20 |  |
| nearest ray | nearest, 1, -, 0 | 76.17 | 62.34 ± 0.73 | -0.09 [-0.38, +0.20] ns | 77.94 ± 0.27 | -0.04 [-0.13, +0.05] ns | 86.01 ± 0.22 | +0.06 [-0.06, +0.19] ns |
| nearest ray (K = 12) | nearest, 12, -, 0 | 74.62 | 59.07 ± 0.56 | -3.36 [-5.56, -1.43] **S** | 78.46 ± 0.16 | +0.48 [-0.39, +1.25] ns | 85.74 ± 0.31 | -0.21 [-1.12, +0.73] ns |
| soft multi-mean | soft, 2, -, 0.03 | 76.32 | 61.53 ± 0.53 | -0.90 [-2.03, +0.11] ns | 78.93 ± 0.10 | +0.96 [+0.40, +1.48] **S** | 85.88 ± 0.52 | -0.07 [-0.97, +0.88] ns |
| soft multi-mean (K = 12) | soft, 12, -, 0.03 | 75.63 | 60.24 ± 0.56 | -2.19 [-4.18, -0.40] **S** | 79.22 ± 0.22 | +1.24 [+0.51, +1.93] **S** | 86.53 ± 0.34 | +0.58 [-0.21, +1.42] ns |
| subspace | subspace, 24, l2, 1 | 76.69 | 62.10 ± 0.79 | -0.33 [-1.80, +1.03] ns | 79.28 ± 0.36 | +1.31 [+0.69, +1.92] **S** | 87.07 ± 0.19 | +1.12 [+0.57, +1.69] **S** |
| subspace (K = 12) | subspace, 12, l2, 1 | 76.57 | 62.61 ± 0.69 | +0.18 [-0.95, +1.26] ns | 79.49 ± 0.08 | +1.52 [+0.97, +2.07] **S** | 86.13 ± 0.62 | +0.18 [-0.80, +1.04] ns |
| affine hull | affine, 1, none, 0 | 76.17 | 62.34 ± 0.73 | -0.09 [-0.38, +0.20] ns | 77.94 ± 0.27 | -0.04 [-0.13, +0.05] ns | 86.01 ± 0.22 | +0.06 [-0.06, +0.19] ns |
| affine hull (K = 12) | affine, 12, none, 0 | 75.86 | 61.31 ± 0.99 | -1.12 [-2.80, +0.40] ns | 78.67 ± 0.52 | +0.69 [-0.12, +1.45] ns | 86.57 ± 0.49 | +0.62 [-0.39, +1.62] ns |
| convex hull | convex, 1, none, 0 | 76.17 | 62.34 ± 0.73 | -0.09 [-0.38, +0.20] ns | 77.94 ± 0.27 | -0.04 [-0.13, +0.05] ns | 86.01 ± 0.22 | +0.06 [-0.06, +0.19] ns |
| convex hull (K = 12) | convex, 12, none, 0 | 73.62 | 59.23 ± 0.38 | -3.20 [-5.04, -1.23] **S** | 76.19 ± 0.26 | -1.78 [-2.70, -0.87] **S** | 86.92 ± 0.28 | +0.98 [+0.16, +1.85] **S** |
| cone, l2 or none | cone, 24, l2, 1 | 76.81 | 62.15 ± 0.91 | -0.29 [-1.66, +1.04] ns | 79.36 ± 0.30 | +1.38 [+0.79, +1.95] **S** | 87.01 ± 0.17 | +1.06 [+0.52, +1.62] **S** |
| cone, l2 or none (K = 12) | cone, 12, l2, 1 | 76.62 | 62.56 ± 0.73 | +0.13 [-0.95, +1.19] ns | 79.47 ± 0.03 | +1.49 [+0.93, +2.06] **S** | 86.12 ± 0.61 | +0.17 [-0.82, +1.03] ns |
| cone, any penalty | cone, 24, kl2, 1 | 76.84 | 62.76 ± 0.80 | +0.33 [-0.77, +1.36] ns | 79.46 ± 0.06 | +1.48 [+0.94, +2.03] **S** | 86.50 ± 0.13 | +0.55 [+0.06, +1.02] **S** |
| cone, any penalty (K = 12) | cone, 12, l2, 1 | 76.62 | 62.56 ± 0.73 | +0.13 [-0.95, +1.19] ns | 79.47 ± 0.03 | +1.49 [+0.93, +2.06] **S** | 86.12 ± 0.61 | +0.17 [-0.82, +1.03] ns |


## 4. Class-size interventions, ImageNet-R, 5 draws per seed (seeds 1993, 1994, 1995)

| images per class memory | class mean (%) | cone K 12, lam 0.01, minus mean | SD over draws | cone K 12, lam 1, minus mean | cone K 2, lam 0.01, minus mean (exploratory) | nearest of 12 minus mean |
|---|---|---|---|---|---|---|
| full | 76.94 ± 0.27 | +1.61 [+0.91, +2.31] **S** | 0.00 | +1.93 [+1.38, +2.50] **S** | +1.26 [+0.66, +1.82] **S** | +0.96 [+0.10, +1.71] **S** |
| max40 | 76.21 ± 0.35 | -0.17 [-0.73, +0.34] ns | 0.23 | +0.54 [+0.07, +0.97] **S** | +0.15 [-0.25, +0.54] ns | -2.12 [-2.77, -1.49] **S** |
| max20 | 75.01 ± 0.14 | -1.08 [-1.51, -0.68] **S** | 0.29 | -0.33 [-0.69, +0.01] ns | -0.58 [-0.82, -0.34] **S** | -3.47 [-4.08, -2.91] **S** |
| max10 | 72.78 ± 0.10 | -1.78 [-2.18, -1.41] **S** | 0.34 | -0.61 [-0.88, -0.34] **S** | -0.78 [-0.97, -0.61] **S** | -5.76 [-6.45, -5.13] **S** |
| Asizes | 73.52 ± 0.14 | -1.66 [-2.16, -1.19] **S** | 0.46 | -2.17 [-2.69, -1.63] **S** | -0.66 [-1.01, -0.34] **S** | -5.82 [-6.65, -5.03] **S** |


## 6. Penalty and ray duplication, K = 12, last accuracy (seeds finished: ImageNet-A 3, ImageNet-R 3, CUB-200 3)


**ImageNet-A**

| penalty | lam | accuracy (%) | % predictions changed, all rays x4 | accuracy change, all rays x4 | change on classes whose rays alone are x4 | change on 47 classes cut to 2-11 rays |
|---|---|---|---|---|---|---|
| none | 0 | 59.58 ± 2.63 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.78 [-3.85, -1.84] **S** |
| l2 | 0.01 | 59.56 ± 2.55 | 0.3 | +0.07 [-0.04, +0.18] ns | +0.17 [-0.01, +0.36] ns | -2.66 [-3.76, -1.69] **S** |
| l2 | 0.1 | 59.95 ± 2.29 | 1.5 | -0.33 [-0.61, -0.08] ns | +1.24 [+0.83, +1.69] **S** | -3.30 [-4.42, -2.23] **S** |
| l2 | 1 | 61.33 ± 2.07 | 6.3 | -0.90 [-1.42, -0.31] **S** | +4.58 [+3.62, +5.63] **S** | -7.87 [-9.68, -6.12] **S** |
| kl2 | 0.01 | 59.56 ± 2.55 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.54 [-3.59, -1.60] **S** |
| kl2 | 0.1 | 59.89 ± 2.29 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.06 [-2.93, -1.24] **S** |
| kl2 | 1 | 61.27 ± 2.09 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -0.54 [-1.24, +0.16] ns |
| l1 | 0.01 | 59.56 ± 2.61 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.56 [-3.61, -1.60] **S** |
| l1 | 0.1 | 59.18 ± 2.28 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.99 [-2.84, -1.13] **S** |
| l1 | 1 | 19.99 ± 3.08 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -0.67 [-1.35, -0.04] **S** |
| l1sq | 0.01 | 59.56 ± 2.61 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.58 [-3.64, -1.62] **S** |
| l1sq | 0.1 | 59.29 ± 2.43 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.18 [-3.08, -1.33] **S** |
| l1sq | 1 | 58.24 ± 2.21 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.68 [-2.57, -0.81] **S** |


**ImageNet-R**

| penalty | lam | accuracy (%) | % predictions changed, all rays x4 | accuracy change, all rays x4 | change on classes whose rays alone are x4 | change on 47 classes cut to 2-11 rays |
|---|---|---|---|---|---|---|
| none | 0 | 78.53 ± 0.33 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.40 [-3.25, -1.64] **S** |
| l2 | 0.01 | 78.55 ± 0.30 | 0.1 | -0.01 [-0.04, +0.03] ns | +0.07 [+0.03, +0.12] **S** | -2.43 [-3.29, -1.67] **S** |
| l2 | 0.1 | 78.64 ± 0.25 | 1.0 | -0.08 [-0.19, +0.02] ns | +0.72 [+0.55, +0.91] **S** | -2.89 [-3.73, -2.08] **S** |
| l2 | 1 | 78.87 ± 0.30 | 3.3 | -0.01 [-0.23, +0.22] ns | +2.84 [+2.44, +3.26] **S** | -6.65 [-8.54, -5.07] **S** |
| kl2 | 0.01 | 78.55 ± 0.30 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.34 [-3.17, -1.59] **S** |
| kl2 | 0.1 | 78.64 ± 0.25 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.82 [-2.49, -1.21] **S** |
| kl2 | 1 | 78.87 ± 0.30 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -0.69 [-0.97, -0.41] **S** |
| l1 | 0.01 | 78.54 ± 0.36 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.33 [-3.16, -1.59] **S** |
| l1 | 0.1 | 78.67 ± 0.45 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.11 [-2.79, -1.48] **S** |
| l1 | 1 | 58.67 ± 1.23 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.62 [-2.15, -1.10] **S** |
| l1sq | 0.01 | 78.54 ± 0.36 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.35 [-3.19, -1.61] **S** |
| l1sq | 0.1 | 78.65 ± 0.40 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -2.09 [-2.77, -1.46] **S** |
| l1sq | 1 | 78.43 ± 0.41 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.71 [-2.27, -1.16] **S** |


**CUB-200**

| penalty | lam | accuracy (%) | % predictions changed, all rays x4 | accuracy change, all rays x4 | change on classes whose rays alone are x4 | change on 47 classes cut to 2-11 rays |
|---|---|---|---|---|---|---|
| none | 0 | 88.54 ± 0.98 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.97 [-2.83, -1.23] **S** |
| l2 | 0.01 | 88.51 ± 0.89 | 0.1 | +0.03 [-0.06, +0.12] ns | +0.20 [+0.08, +0.35] **S** | -2.11 [-3.02, -1.34] **S** |
| l2 | 0.1 | 88.55 ± 0.93 | 0.9 | -0.03 [-0.26, +0.19] ns | +0.96 [+0.57, +1.43] **S** | -3.49 [-5.02, -2.24] **S** |
| l2 | 1 | 87.18 ± 0.73 | 2.8 | +0.98 [+0.43, +1.58] **S** | +4.08 [+3.04, +5.38] **S** | -12.16 [-15.03, -9.58] **S** |
| kl2 | 0.01 | 88.51 ± 0.89 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.76 [-2.51, -1.13] **S** |
| kl2 | 0.1 | 88.55 ± 0.93 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.53 [-2.43, -0.83] **S** |
| kl2 | 1 | 87.18 ± 0.73 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -0.67 [-1.31, -0.16] **S** |
| l1 | 0.01 | 88.54 ± 0.95 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.92 [-2.76, -1.18] **S** |
| l1 | 0.1 | 88.59 ± 0.96 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.64 [-2.35, -1.02] **S** |
| l1 | 1 | 87.07 ± 0.78 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -0.70 [-1.16, -0.25] **S** |
| l1sq | 0.01 | 88.52 ± 0.98 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.90 [-2.72, -1.17] **S** |
| l1sq | 0.1 | 88.58 ± 0.93 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.62 [-2.38, -0.97] **S** |
| l1sq | 1 | 87.77 ± 0.70 | 0.0 | +0.00 [+0.00, +0.00] ns | +0.00 [+0.00, +0.00] ns | -1.04 [-1.57, -0.58] **S** |


## 5b. Latency, ImageNet-R, 200 classes, float64, NVIDIA L4

Milliseconds per query: every class distance / prediction only (with exact pruning where it applies).

| memory | scoring | vectors | GPU, batch 1024 | GPU, batch 1 | CPU, batch 1 |
|---|---|---|---|---|---|
| mean | nearest - 0 | 200 | 0.00113 / 0.00113 | 0.276 / 0.276 | 0.305 / 0.305 |
| r1 | nearest - 0 | 200 | 0.00106 / 0.00106 | 0.279 / 0.279 | 0.292 / 0.292 |
| r1 | soft - 0.1 | 200 | 0.00116 / 0.00116 | 0.492 / 0.492 | 0.468 / 0.468 |
| r1 | subspace l2 0.01 | 200 | 0.00166 / 0.00166 | 1.04 / 1.04 | 0.706 / 0.706 |
| r1 | affine l2 0.01 | 200 | 0.00116 / 0.00116 | 0.818 / 0.818 | 0.542 / 0.542 |
| r1 | convex l2 0.01 | 200 | 0.146 / 0.0206 | 13 / 14.8 | 6.27 / 5.66 |
| r1 | cone none 0 | 200 | 0.00904 / 0.00967 | 7.76 / 9.04 | 3.75 / 3.89 |
| r1 | cone l2 0.01 | 200 | 0.00934 / 0.00958 | 7.58 / 9.11 | 3.74 / 3.92 |
| r1 | cone l2 1 | 200 | 0.00927 / 0.00967 | 7.61 / 9.15 | 3.78 / 3.91 |
| r2 | nearest - 0 | 400 | 0.00274 / 0.00274 | 0.995 / 0.995 | 0.398 / 0.398 |
| r2 | soft - 0.1 | 400 | 0.00284 / 0.00284 | 1.02 / 1.02 | 0.513 / 0.513 |
| r2 | subspace l2 0.01 | 400 | 0.006 / 0.006 | 1.68 / 1.68 | 1.03 / 1.03 |
| r2 | affine l2 0.01 | 400 | 0.00392 / 0.00392 | 1.68 / 1.68 | 0.884 / 0.884 |
| r2 | convex l2 0.01 | 400 | 0.348 / 0.0521 | 39.6 / 16.1 | 17.5 / 6.2 |
| r2 | cone none 0 | 400 | 0.0411 / 0.0294 | 15.7 / 10.1 | 7.2 / 4.4 |
| r2 | cone l2 0.01 | 400 | 0.0421 / 0.0289 | 23.1 / 10.1 | 9.96 / 4.41 |
| r2 | cone l2 1 | 400 | 0.0194 / 0.0149 | 8.41 / 10 | 4.3 / 4.42 |
| r4 | nearest - 0 | 800 | 0.00408 / 0.00408 | 0.989 / 0.989 | 1.73 / 1.73 |
| r4 | soft - 0.1 | 800 | 0.00427 / 0.00427 | 1.02 / 1.02 | 1.85 / 1.85 |
| r4 | subspace l2 0.01 | 800 | 0.00753 / 0.00753 | 1.76 / 1.76 | 2.93 / 2.93 |
| r4 | affine l2 0.01 | 800 | 0.00761 / 0.00761 | 1.82 / 1.82 | 2.74 / 2.74 |
| r4 | convex l2 0.01 | 800 | 0.668 / 0.0938 | 64.3 / 28.6 | 30 / 12.5 |
| r4 | cone none 0 | 800 | 0.0704 / 0.0458 | 23.1 / 16.8 | 12.3 / 8.84 |
| r4 | cone l2 0.01 | 800 | 0.0824 / 0.0533 | 30.3 / 17.1 | 15.3 / 8.94 |
| r4 | cone l2 1 | 800 | 0.0395 / 0.0239 | 15.9 / 10.2 | 8.75 / 6.5 |
| r8 | nearest - 0 | 1600 | 0.00714 / 0.00714 | 0.993 / 0.993 | 1.92 / 1.92 |
| r8 | soft - 0.1 | 1600 | 0.00746 / 0.00746 | 1.04 / 1.04 | 2.03 / 2.03 |
| r8 | subspace l2 0.01 | 1600 | 0.0108 / 0.0108 | 1.96 / 1.96 | 4.2 / 4.2 |
| r8 | affine l2 0.01 | 1600 | 0.011 / 0.011 | 2.02 / 2.02 | 4.13 / 4.13 |
| r8 | convex l2 0.01 | 1600 | 1.29 / 0.162 | 103 / 53.5 | 51.4 / 22.9 |
| r8 | cone none 0 | 1600 | 0.209 / 0.0777 | 37.2 / 24.2 | 20.7 / 13.2 |
| r8 | cone l2 0.01 | 1600 | 0.188 / 0.0847 | 52.7 / 31.3 | 26.8 / 15.6 |
| r8 | cone l2 1 | 1600 | 0.0617 / 0.0266 | 16.1 / 17.4 | 11.3 / 10.7 |
| r12 | nearest - 0 | 2400 | 0.0107 / 0.0107 | 1.01 / 1.01 | 3.32 / 3.32 |
| r12 | soft - 0.1 | 2400 | 0.0111 / 0.0111 | 1.04 / 1.04 | 3.4 / 3.4 |
| r12 | subspace l2 0.01 | 2400 | 0.015 / 0.015 | 2.4 / 2.4 | 7.64 / 7.64 |
| r12 | affine l2 0.01 | 2400 | 0.0152 / 0.0152 | 2.59 / 2.59 | 7.57 / 7.57 |
| r12 | convex l2 0.01 | 2400 | 2.46 / 0.324 | 178 / 91.6 | 95.4 / 38.7 |
| r12 | cone none 0 | 2400 | 1.1 / 0.373 | 81.2 / 45.3 | 44.7 / 24.6 |
| r12 | cone l2 0.01 | 2400 | 0.578 / 0.154 | 89 / 52.1 | 49.5 / 26.8 |
| r12 | cone l2 1 | 2400 | 0.121 / 0.039 | 23.2 / 25 | 17.6 / 17.5 |
| r24 | nearest - 0 | 4800 | 0.0195 / 0.0195 | 1.01 / 1.01 | 5.93 / 5.93 |
| r24 | soft - 0.1 | 4800 | 0.0205 / 0.0205 | 1.05 / 1.05 | 5.9 / 5.9 |
| r24 | subspace l2 0.01 | 4800 | 0.0283 / 0.0283 | 2.94 / 2.94 | 15 / 15 |
| r24 | affine l2 0.01 | 4800 | 0.0285 / 0.0285 | 3.24 / 3.24 | 16.2 / 16.2 |
| r24 | convex l2 0.01 | 4800 | 6.78 / 0.608 | 278 / 191 | 189 / 85.2 |
| r24 | cone none 0 | 4800 | 8.05 / 0.686 | 392 / 135 | 197 / 73.2 |
| r24 | cone l2 0.01 | 4800 | 2.69 / 0.278 | 169 / 144 | 104 / 75.1 |
| r24 | cone l2 1 | 4800 | 0.419 / 0.0629 | 31.5 / 25.9 | 27 / 26.3 |


## 7. Claims under the fixed rule

NOT SUPPORTED means the rule was not met. It is not evidence that there is no effect.

| claim | dataset | verdict | effect (points) |
|---|---|---|---|
| SoftHull (K = 12, lam 0.01) and class mean differ in last accuracy (positive: SoftHull better) | ImageNet-A | SUPPORTED | -1.84 [-3.44, -0.28] |
| SoftHull (K = 12, lam 0.01) and class mean differ in last accuracy (positive: SoftHull better) | ImageNet-R | SUPPORTED | +1.61 [+0.91, +2.31] |
| SoftHull (K = 12, lam 0.01) and class mean differ in last accuracy (positive: SoftHull better) | CUB-200 | SUPPORTED | +1.16 [+0.23, +2.14] |
| SoftHull (K = 12, lam 0.01) and nearest ray differ in last accuracy (positive: SoftHull better) | ImageNet-A | SUPPORTED | +2.85 [+1.86, +4.01] |
| SoftHull (K = 12, lam 0.01) and nearest ray differ in last accuracy (positive: SoftHull better) | ImageNet-R | SUPPORTED | +0.66 [+0.26, +1.09] |
| SoftHull (K = 12, lam 0.01) and nearest ray differ in last accuracy (positive: SoftHull better) | CUB-200 | SUPPORTED | +1.39 [+0.81, +1.96] |
| SoftHull (K = 12, lam 0.01) and soft multi-mean (tau 0.03, CV) differ in last accuracy (positive: SoftHull better) | ImageNet-A | NOT SUPPORTED | +1.08 [-0.14, +2.37] |
| SoftHull (K = 12, lam 0.01) and soft multi-mean (tau 0.03, CV) differ in last accuracy (positive: SoftHull better) | ImageNet-R | NOT SUPPORTED | -0.23 [-0.66, +0.21] |
| SoftHull (K = 12, lam 0.01) and soft multi-mean (tau 0.03, CV) differ in last accuracy (positive: SoftHull better) | CUB-200 | NOT SUPPORTED | +0.48 [-0.17, +1.12] |
| SoftHull (K = 12, lam 0.01) and linear subspace differ in last accuracy (positive: SoftHull better) | ImageNet-A | NOT SUPPORTED | +0.46 [+0.09, +0.84] |
| SoftHull (K = 12, lam 0.01) and linear subspace differ in last accuracy (positive: SoftHull better) | ImageNet-R | SUPPORTED | +0.56 [+0.21, +0.92] |
| SoftHull (K = 12, lam 0.01) and linear subspace differ in last accuracy (positive: SoftHull better) | CUB-200 | NOT SUPPORTED | +0.10 [-0.20, +0.42] |
| SoftHull (K = 12, lam 0.01) and affine hull differ in last accuracy (positive: SoftHull better) | ImageNet-A | SUPPORTED | +2.30 [+0.98, +3.59] |
| SoftHull (K = 12, lam 0.01) and affine hull differ in last accuracy (positive: SoftHull better) | ImageNet-R | SUPPORTED | +4.74 [+3.65, +5.86] |
| SoftHull (K = 12, lam 0.01) and affine hull differ in last accuracy (positive: SoftHull better) | CUB-200 | NOT SUPPORTED | +0.30 [-0.13, +0.70] |
| SoftHull (K = 12, lam 0.01) and convex hull differ in last accuracy (positive: SoftHull better) | ImageNet-A | SUPPORTED | +3.91 [+2.07, +5.61] |
| SoftHull (K = 12, lam 0.01) and convex hull differ in last accuracy (positive: SoftHull better) | ImageNet-R | SUPPORTED | +3.69 [+2.75, +4.59] |
| SoftHull (K = 12, lam 0.01) and convex hull differ in last accuracy (positive: SoftHull better) | CUB-200 | SUPPORTED | +0.41 [+0.04, +0.80] |
| Constraint effect, nonnegativity (a >= 0), on last accuracy | ImageNet-A | NOT SUPPORTED | -0.57 [-1.38, +0.23] |
| Constraint effect, nonnegativity (a >= 0), on last accuracy | ImageNet-R | SUPPORTED | +0.81 [+0.44, +1.21] |
| Constraint effect, nonnegativity (a >= 0), on last accuracy | CUB-200 | NOT SUPPORTED | -0.01 [-0.33, +0.31] |
| Constraint effect, sum to one, on last accuracy | ImageNet-A | SUPPORTED | -2.87 [-4.25, -1.41] |
| Constraint effect, sum to one, on last accuracy | ImageNet-R | SUPPORTED | -3.94 [-4.92, -2.93] |
| Constraint effect, sum to one, on last accuracy | CUB-200 | NOT SUPPORTED | -0.30 [-0.66, +0.04] |
| Constraint effect, interaction, on last accuracy | ImageNet-A | SUPPORTED | -2.06 [-3.42, -0.68] |
| Constraint effect, interaction, on last accuracy | ImageNet-R | NOT SUPPORTED | +0.49 [-0.29, +1.27] |
| Constraint effect, interaction, on last accuracy | CUB-200 | NOT SUPPORTED | -0.21 [-0.59, +0.14] |
| Transport of vectors changes class mean last accuracy | ImageNet-A | NOT SUPPORTED | +0.56 [-0.05, +1.25] |
| Transport of vectors changes class mean last accuracy | ImageNet-R | SUPPORTED | +0.89 [+0.43, +1.39] |
| Transport of vectors changes class mean last accuracy | CUB-200 | SUPPORTED | +1.49 [+0.88, +2.14] |
| Transport of scatter changes class mean last accuracy | ImageNet-A | NOT SUPPORTED | -0.05 [-0.18, +0.07] |
| Transport of scatter changes class mean last accuracy | ImageNet-R | SUPPORTED | -0.19 [-0.29, -0.10] |
| Transport of scatter changes class mean last accuracy | CUB-200 | NOT SUPPORTED | -0.02 [-0.07, +0.03] |
| Transport of vectors x scatter changes class mean last accuracy | ImageNet-A | NOT SUPPORTED | +0.15 [-0.04, +0.35] |
| Transport of vectors x scatter changes class mean last accuracy | ImageNet-R | NOT SUPPORTED | +0.07 [-0.07, +0.20] |
| Transport of vectors x scatter changes class mean last accuracy | CUB-200 | NOT SUPPORTED | +0.10 [+0.00, +0.20] |
| Transport of vectors changes cone last accuracy | ImageNet-A | NOT SUPPORTED | +0.52 [-0.06, +1.07] |
| Transport of vectors changes cone last accuracy | ImageNet-R | SUPPORTED | +1.09 [+0.72, +1.49] |
| Transport of vectors changes cone last accuracy | CUB-200 | SUPPORTED | +1.77 [+1.08, +2.53] |
| Transport of scatter changes cone last accuracy | ImageNet-A | NOT SUPPORTED | -0.19 [-0.45, +0.06] |
| Transport of scatter changes cone last accuracy | ImageNet-R | SUPPORTED | -0.27 [-0.42, -0.11] |
| Transport of scatter changes cone last accuracy | CUB-200 | NOT SUPPORTED | +0.05 [-0.11, +0.21] |
| Transport of vectors x scatter changes cone last accuracy | ImageNet-A | SUPPORTED | +0.37 [+0.06, +0.70] |
| Transport of vectors x scatter changes cone last accuracy | ImageNet-R | NOT SUPPORTED | -0.18 [-0.35, +0.00] |
| Transport of vectors x scatter changes cone last accuracy | CUB-200 | NOT SUPPORTED | -0.01 [-0.25, +0.21] |
| Cone with 2 rays (lam 0.01) and class mean differ in last accuracy [exploratory setting] | ImageNet-A | NOT SUPPORTED | -0.13 [-1.11, +0.84] |
| Cone with 2 rays (lam 0.01) and class mean differ in last accuracy [exploratory setting] | ImageNet-R | SUPPORTED | +1.26 [+0.66, +1.82] |
| Cone with 2 rays (lam 0.01) and class mean differ in last accuracy [exploratory setting] | CUB-200 | NOT SUPPORTED | +0.64 [-0.10, +1.49] |
| Cone with 4 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-A | NOT SUPPORTED | -0.92 [-2.23, +0.36] |
| Cone with 4 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +1.26 [+0.68, +1.81] |
| Cone with 4 rays (lam 0.01) and class mean differ in last accuracy | CUB-200 | NOT SUPPORTED | +0.81 [-0.08, +1.72] |
| Cone with 8 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-A | SUPPORTED | -1.76 [-3.28, -0.25] |
| Cone with 8 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +1.58 [+0.94, +2.22] |
| Cone with 8 rays (lam 0.01) and class mean differ in last accuracy | CUB-200 | SUPPORTED | +0.96 [+0.04, +1.87] |
| Cone with 12 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-A | SUPPORTED | -1.84 [-3.44, -0.28] |
| Cone with 12 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +1.61 [+0.91, +2.31] |
| Cone with 12 rays (lam 0.01) and class mean differ in last accuracy | CUB-200 | SUPPORTED | +1.16 [+0.23, +2.14] |
| Cone with 24 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-A | SUPPORTED | -1.71 [-3.31, -0.08] |
| Cone with 24 rays (lam 0.01) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +1.77 [+1.05, +2.51] |
| Cone with 24 rays (lam 0.01) and class mean differ in last accuracy | CUB-200 | SUPPORTED | +1.15 [+0.14, +2.21] |
| CV-selected cone (g cone 24 l2 1) and class mean differ in last accuracy | ImageNet-A | NOT SUPPORTED | -0.75 [-2.26, +0.68] |
| CV-selected cone (g cone 24 l2 1) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +2.15 [+1.55, +2.76] |
| CV-selected cone (g cone 24 l2 1) and class mean differ in last accuracy | CUB-200 | SUPPORTED | +0.76 [+0.11, +1.41] |
| CV-selected cone with K = 12 (g cone 12 l2 1) and class mean differ in last accuracy | ImageNet-A | NOT SUPPORTED | -0.07 [-1.45, +1.30] |
| CV-selected cone with K = 12 (g cone 12 l2 1) and class mean differ in last accuracy | ImageNet-R | SUPPORTED | +1.93 [+1.38, +2.50] |
| CV-selected cone with K = 12 (g cone 12 l2 1) and class mean differ in last accuracy | CUB-200 | NOT SUPPORTED | -0.17 [-1.05, +0.65] |
| ImageNet-R memories built from full: cone K = 12, lam 0.01 minus class mean | ImageNet-R | SUPPORTED | +1.61 [+0.91, +2.31] |
| ImageNet-R memories built from full: cone K = 12, lam 1 minus class mean | ImageNet-R | SUPPORTED | +1.93 [+1.38, +2.50] |
| ImageNet-R memories built from max40: cone K = 12, lam 0.01 minus class mean | ImageNet-R | NOT SUPPORTED | -0.17 [-0.73, +0.34] |
| ImageNet-R memories built from max40: cone K = 12, lam 1 minus class mean | ImageNet-R | SUPPORTED | +0.54 [+0.07, +0.97] |
| ImageNet-R memories built from max20: cone K = 12, lam 0.01 minus class mean | ImageNet-R | SUPPORTED | -1.08 [-1.51, -0.68] |
| ImageNet-R memories built from max20: cone K = 12, lam 1 minus class mean | ImageNet-R | NOT SUPPORTED | -0.33 [-0.69, +0.01] |
| ImageNet-R memories built from max10: cone K = 12, lam 0.01 minus class mean | ImageNet-R | SUPPORTED | -1.78 [-2.18, -1.41] |
| ImageNet-R memories built from max10: cone K = 12, lam 1 minus class mean | ImageNet-R | SUPPORTED | -0.61 [-0.88, -0.34] |
| ImageNet-R memories built from Asizes: cone K = 12, lam 0.01 minus class mean | ImageNet-R | SUPPORTED | -1.66 [-2.16, -1.19] |
| ImageNet-R memories built from Asizes: cone K = 12, lam 1 minus class mean | ImageNet-R | SUPPORTED | -2.17 [-2.69, -1.63] |
| ImageNet-A class sizes change the cone-minus-mean gap on ImageNet-R, cone12, lam 0.01 | ImageNet-R | SUPPORTED | -3.27 [-3.83, -2.71] |
| ImageNet-A class sizes change the cone-minus-mean gap on ImageNet-R, cone12, lam 1 | ImageNet-R | SUPPORTED | -4.10 [-4.71, -3.49] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty none 0 | ImageNet-A | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty none 0 | ImageNet-R | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty none 0 | CUB-200 | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty none 0 | ImageNet-A | SUPPORTED | -2.78 [-3.85, -1.84] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty none 0 | ImageNet-R | SUPPORTED | -2.40 [-3.25, -1.64] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty none 0 | CUB-200 | SUPPORTED | -1.97 [-2.83, -1.23] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 0.01 | ImageNet-A | NOT SUPPORTED | +0.17 [-0.01, +0.36] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 0.01 | ImageNet-R | SUPPORTED | +0.07 [+0.03, +0.12] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 0.01 | CUB-200 | SUPPORTED | +0.20 [+0.08, +0.35] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 0.01 | ImageNet-A | SUPPORTED | -2.66 [-3.76, -1.69] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 0.01 | ImageNet-R | SUPPORTED | -2.43 [-3.29, -1.67] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 0.01 | CUB-200 | SUPPORTED | -2.11 [-3.02, -1.34] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 1 | ImageNet-A | SUPPORTED | +4.58 [+3.62, +5.63] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 1 | ImageNet-R | SUPPORTED | +2.84 [+2.44, +3.26] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l2 1 | CUB-200 | SUPPORTED | +4.08 [+3.04, +5.38] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 1 | ImageNet-A | SUPPORTED | -7.87 [-9.68, -6.12] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 1 | ImageNet-R | SUPPORTED | -6.65 [-8.54, -5.07] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l2 1 | CUB-200 | SUPPORTED | -12.16 [-15.03, -9.58] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty kl2 1 | ImageNet-A | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty kl2 1 | ImageNet-R | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty kl2 1 | CUB-200 | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty kl2 1 | ImageNet-A | NOT SUPPORTED | -0.54 [-1.24, +0.16] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty kl2 1 | ImageNet-R | SUPPORTED | -0.69 [-0.97, -0.41] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty kl2 1 | CUB-200 | SUPPORTED | -0.67 [-1.31, -0.16] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 0.01 | ImageNet-A | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 0.01 | ImageNet-R | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 0.01 | CUB-200 | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 0.01 | ImageNet-A | SUPPORTED | -2.56 [-3.61, -1.60] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 0.01 | ImageNet-R | SUPPORTED | -2.33 [-3.16, -1.59] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 0.01 | CUB-200 | SUPPORTED | -1.92 [-2.76, -1.18] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 1 | ImageNet-A | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 1 | ImageNet-R | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1 1 | CUB-200 | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 1 | ImageNet-A | SUPPORTED | -0.67 [-1.35, -0.04] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 1 | ImageNet-R | SUPPORTED | -1.62 [-2.15, -1.10] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1 1 | CUB-200 | SUPPORTED | -0.70 [-1.16, -0.25] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1sq 1 | ImageNet-A | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1sq 1 | ImageNet-R | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Repeating the rays of half the classes x4 changes accuracy on those classes, penalty l1sq 1 | CUB-200 | NOT SUPPORTED | +0.00 [+0.00, +0.00] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1sq 1 | ImageNet-A | SUPPORTED | -1.68 [-2.57, -0.81] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1sq 1 | ImageNet-R | SUPPORTED | -1.71 [-2.27, -1.16] |
| Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty l1sq 1 | CUB-200 | SUPPORTED | -1.04 [-1.57, -0.58] |
| Penalty kl2 1 and the released l2 0.01 differ in last accuracy | ImageNet-A | SUPPORTED | +1.71 [+0.90, +2.53] |
| Penalty kl2 1 and the released l2 0.01 differ in last accuracy | ImageNet-R | SUPPORTED | +0.32 [+0.01, +0.63] |
| Penalty kl2 1 and the released l2 0.01 differ in last accuracy | CUB-200 | SUPPORTED | -1.33 [-2.23, -0.50] |
| Penalty l1 0.01 and the released l2 0.01 differ in last accuracy | ImageNet-A | NOT SUPPORTED | +0.00 [-0.14, +0.14] |
| Penalty l1 0.01 and the released l2 0.01 differ in last accuracy | ImageNet-R | NOT SUPPORTED | -0.01 [-0.06, +0.05] |
| Penalty l1 0.01 and the released l2 0.01 differ in last accuracy | CUB-200 | NOT SUPPORTED | +0.03 [-0.08, +0.14] |
| Penalty l1 1 and the released l2 0.01 differ in last accuracy | ImageNet-A | SUPPORTED | -39.57 [-42.32, -36.74] |
| Penalty l1 1 and the released l2 0.01 differ in last accuracy | ImageNet-R | SUPPORTED | -19.88 [-21.60, -18.12] |
| Penalty l1 1 and the released l2 0.01 differ in last accuracy | CUB-200 | SUPPORTED | -1.44 [-2.00, -0.86] |
| Penalty l1sq 1 and the released l2 0.01 differ in last accuracy | ImageNet-A | SUPPORTED | -1.32 [-2.37, -0.38] |
| Penalty l1sq 1 and the released l2 0.01 differ in last accuracy | ImageNet-R | NOT SUPPORTED | -0.12 [-0.45, +0.21] |
| Penalty l1sq 1 and the released l2 0.01 differ in last accuracy | CUB-200 | SUPPORTED | -0.74 [-1.19, -0.29] |
| Penalty none 0 and the released l2 0.01 differ in last accuracy | ImageNet-A | NOT SUPPORTED | +0.02 [-0.11, +0.15] |
| Penalty none 0 and the released l2 0.01 differ in last accuracy | ImageNet-R | NOT SUPPORTED | -0.02 [-0.06, +0.02] |
| Penalty none 0 and the released l2 0.01 differ in last accuracy | CUB-200 | NOT SUPPORTED | +0.03 [-0.07, +0.13] |
