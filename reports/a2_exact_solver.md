# A2 Phase 3: exact SoftHull for one and two rays

Status: complete, 2026-12-18. Code: `experiments/a2/engine.py` (class `Exact`), checks `experiments/a2/validate.py` and
`experiments/a2/exact_check.py`, benchmark `experiments/a2/latency.py`. Raw results in `~/research/logs/phaseA2/`.

## Method

With P = H + D (H = GG^T, D the diagonal penalty; D = 0 for none and l1) and c = Gq (minus `lam`/2 for l1), the problem is
min_{a >= 0} a'Pa - 2c'a, a convex quadratic, so the smallest objective among the feasible stationary points of its active sets is
the optimum. For two rays the active sets are:

1. a = 0: value 0.
2. Only ray 1: a_1 = max(c_1, 0) / P_11, value -max(c_1, 0)^2 / P_11 (covers 1 when c_1 <= 0). Ray 2 likewise.
3. Both rays: a = P^-1 c, feasible if both coefficients are positive, value -c'P^-1 c.

For one ray only case 2 exists.

Numerical stability: precomputation is in float64 and gives the Cholesky factor P = R'R and E = R^-T G, so the interior value is
-|z|^2 with z = Eq computed directly from the query (for l1, minus a precomputed shift). Computing z from c instead would subtract
nearly equal numbers when the rays are nearly collinear. If det P <= 1e-14 P_11 P_22 (only possible without a penalty, for identical
or opposite rays) the interior candidate is skipped; the cone is then a ray or a line and the one-ray candidates are exact. Scoring
can run in float32 or float64 with the same precomputed tensors cast down.


## Agreement

### Synthetic problems (200 problems of 40 queries, K = 1, 2, 3, 6, 12; all penalties)

| comparison | largest score difference | largest coefficient difference (identifiable problems) |
|---|---|---|
| iterative solver (KKT 1e-9) vs NNLS | 5e-16 | 2e-9 |
| exact, float64, vs NNLS | 4e-16 | 4e-16 |
| exact, float32, vs NNLS | 8e-8 | 8e-8 |

l1 is compared with the iterative solver run to 1e-13, because the NNLS form needs c in the range of P.

### Degenerate pairs of rays

| rays | penalty | exact float64 | exact float32 | NNLS vs analytic |
|---|---|---|---|---|
| identical | none | 1e-15 | 3e-7 | 3e-16 |
| identical | l2 0.01 | 1e-15 | 4e-7 |  |
| identical | ew 0.01/12 | 2e-15 | 3e-7 |  |
| opposite | none | 2e-16 | 5e-8 | 3e-16 |
| opposite | l2 0.01 | 4e-16 | 6e-8 |  |
| opposite | ew 0.01/12 | 4e-16 | 4e-8 |  |
| angle 1e-8 | none | 2e-15 | 3e-7 | 6e-16 |
| angle 1e-8 | l2 0.01 | 9e-16 | 3e-7 |  |
| angle 1e-8 | ew 0.01/12 | 9e-16 | 4e-7 |  |
| angle 1e-6 | none | 1e-15 | 3e-7 | 7e-16 |
| angle 1e-6 | l2 0.01 | 8e-16 | 4e-7 |  |
| angle 1e-6 | ew 0.01/12 | 1e-15 | 3e-7 |  |
| angle 1e-4 | none | 1e-15 | 4e-7 | 3e-16 |
| angle 1e-4 | l2 0.01 | 1e-15 | 4e-7 |  |
| angle 1e-4 | ew 0.01/12 | 1e-15 | 4e-7 |  |
| angle 1e-2 | none | 9e-16 | 3e-7 | 6e-16 |
| angle 1e-2 | l2 0.01 | 1e-15 | 4e-7 |  |
| angle 1e-2 | ew 0.01/12 | 1e-15 | 5e-7 |  |
| angle 0.5 | none | 1e-15 | 3e-7 | 6e-16 |
| angle 0.5 | l2 0.01 | 8e-16 | 4e-7 |  |
| angle 0.5 | ew 0.01/12 | 9e-16 | 4e-7 |  |

Without a penalty the reference is the analytic distance to the planar wedge.


### Real memories (seed 1993, final session, every test image against every class)

| dataset | K | penalty | score vs iterative | score vs NNLS | coef. vs NNLS | float32 vs float64 | predictions differing: iterative / NNLS / A1 saved | float32 vs float64 | accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 1 | none | 9e-16 | 2e-15 | - | 3e-7 | 0 / 0 / 0 | 0 | 62.61 |
| ImageNet-A | 1 | l2 0.01 | 9e-16 | 2e-15 | 1e-15 | 3e-7 | 0 / 0 / 0 | 0 | 62.61 |
| ImageNet-A | 1 | l2 1 | 4e-16 | 9e-16 | 7e-16 | 2e-7 | 0 / 0 / 0 | 0 | 62.61 |
| ImageNet-A | 1 | kl2 0.01 | 9e-16 | 2e-15 | 1e-15 | 3e-7 | 0 / 0 / 0 | 0 | 62.61 |
| ImageNet-A | 1 | kl2 1 | 8e-16 | 1e-15 | 1e-15 | 3e-7 | 0 / 0 / 0 | 0 | 62.61 |
| ImageNet-A | 1 | ew 0.01/12 | 9e-16 | 2e-15 | 1e-15 | 3e-7 | 0 / 0 / - | 0 | 62.61 |
| ImageNet-A | 1 | ew 1/12 | 8e-16 | 1e-15 | 1e-15 | 3e-7 | 0 / 0 / - | 0 | 62.61 |
| ImageNet-A | 1 | l1 0.01 | 9e-16 | - | - | 3e-7 | 0 / - / 0 | 0 | 62.61 |
| ImageNet-A | 2 | none | 1e-15 | 2e-15 | - | 2e-7 | 0 / 0 / 0 | 0 | 62.80 |
| ImageNet-A | 2 | l2 0.01 | 2e-15 | 1e-15 | 3e-15 | 2e-7 | 0 / 0 / 0 | 0 | 62.80 |
| ImageNet-A | 2 | l2 1 | 1e-15 | 1e-15 | 6e-16 | 7e-8 | 0 / 0 / 0 | 0 | 61.88 |
| ImageNet-A | 2 | kl2 0.01 | 2e-15 | 2e-15 | 2e-15 | 2e-7 | 0 / 0 / 0 | 0 | 62.80 |
| ImageNet-A | 2 | kl2 1 | 2e-15 | 2e-15 | 2e-15 | 2e-7 | 0 / 0 / 0 | 0 | 62.94 |
| ImageNet-A | 2 | ew 0.01/12 | 2e-15 | 2e-15 | 3e-15 | 2e-7 | 0 / 0 / - | 0 | 62.80 |
| ImageNet-A | 2 | ew 1/12 | 2e-15 | 1e-15 | 2e-15 | 1e-7 | 0 / 0 / - | 0 | 63.00 |
| ImageNet-A | 2 | l1 0.01 | 1e-15 | - | - | 3e-7 | 0 / - / 0 | 0 | 62.67 |
| ImageNet-R | 1 | none | 3e-15 | 1e-15 | - | 8e-7 | 0 / 0 / 0 | 0 | 77.07 |
| ImageNet-R | 1 | l2 0.01 | 3e-15 | 2e-15 | 1e-15 | 8e-7 | 0 / 0 / 0 | 0 | 77.07 |
| ImageNet-R | 1 | l2 1 | 2e-15 | 8e-16 | 6e-16 | 4e-7 | 0 / 0 / 0 | 0 | 77.07 |
| ImageNet-R | 1 | kl2 0.01 | 3e-15 | 1e-15 | 1e-15 | 7e-7 | 0 / 0 / 0 | 0 | 77.07 |
| ImageNet-R | 1 | kl2 1 | 3e-15 | 1e-15 | 1e-15 | 7e-7 | 0 / 0 / 0 | 0 | 77.07 |
| ImageNet-R | 1 | ew 0.01/12 | 3e-15 | 1e-15 | 1e-15 | 7e-7 | 0 / 0 / - | 0 | 77.07 |
| ImageNet-R | 1 | ew 1/12 | 3e-15 | 1e-15 | 1e-15 | 7e-7 | 0 / 0 / - | 0 | 77.07 |
| ImageNet-R | 1 | l1 0.01 | 3e-15 | - | - | 8e-7 | 0 / - / 0 | 0 | 77.07 |
| ImageNet-R | 2 | none | 2e-15 | 3e-15 | - | 2e-6 | 0 / 0 / 0 | 0 | 78.52 |
| ImageNet-R | 2 | l2 0.01 | 3e-15 | 3e-15 | 4e-15 | 2e-6 | 0 / 0 / 0 | 0 | 78.58 |
| ImageNet-R | 2 | l2 1 | 2e-15 | 1e-15 | 1e-15 | 2e-7 | 0 / 0 / 0 | 0 | 78.45 |
| ImageNet-R | 2 | kl2 0.01 | 3e-15 | 3e-15 | 4e-15 | 2e-6 | 0 / 0 / 0 | 0 | 78.53 |
| ImageNet-R | 2 | kl2 1 | 3e-15 | 3e-15 | 4e-15 | 2e-6 | 0 / 0 / 0 | 0 | 78.73 |
| ImageNet-R | 2 | ew 0.01/12 | 3e-15 | 3e-15 | 5e-15 | 2e-6 | 0 / 0 / - | 0 | 78.52 |
| ImageNet-R | 2 | ew 1/12 | 3e-15 | 3e-15 | 3e-15 | 1e-6 | 0 / 0 / - | 0 | 78.72 |
| ImageNet-R | 2 | l1 0.01 | 2e-15 | - | - | 2e-6 | 0 / - / 0 | 0 | 78.52 |
| CUB-200 | 1 | none | 1e-16 | 5e-15 | - | 7e-7 | 0 / 0 / 0 | 0 | 88.21 |
| CUB-200 | 1 | l2 0.01 | 2e-16 | 5e-15 | 3e-15 | 7e-7 | 0 / 0 / 0 | 0 | 88.21 |
| CUB-200 | 1 | l2 1 | 1e-16 | 2e-15 | 1e-15 | 4e-7 | 0 / 0 / 0 | 0 | 88.21 |
| CUB-200 | 1 | kl2 0.01 | 2e-16 | 5e-15 | 3e-15 | 7e-7 | 0 / 0 / 0 | 0 | 88.21 |
| CUB-200 | 1 | kl2 1 | 2e-16 | 5e-15 | 3e-15 | 6e-7 | 0 / 0 / 0 | 0 | 88.21 |
| CUB-200 | 1 | ew 0.01/12 | 2e-16 | 5e-15 | 3e-15 | 7e-7 | 0 / 0 / - | 0 | 88.21 |
| CUB-200 | 1 | ew 1/12 | 2e-16 | 5e-15 | 3e-15 | 6e-7 | 0 / 0 / - | 0 | 88.21 |
| CUB-200 | 1 | l1 0.01 | 1e-16 | - | - | 7e-7 | 0 / - / 0 | 0 | 88.21 |
| CUB-200 | 2 | none | 4e-15 | 3e-15 | - | 7e-7 | 0 / 0 / 0 | 0 | 89.10 |
| CUB-200 | 2 | l2 0.01 | 4e-15 | 3e-15 | 2e-14 | 8e-7 | 0 / 0 / 0 | 0 | 89.10 |
| CUB-200 | 2 | l2 1 | 2e-15 | 1e-15 | 9e-16 | 4e-7 | 0 / 0 / 0 | 0 | 85.41 |
| CUB-200 | 2 | kl2 0.01 | 4e-15 | 3e-15 | 2e-14 | 8e-7 | 0 / 0 / 0 | 0 | 89.06 |
| CUB-200 | 2 | kl2 1 | 3e-15 | 2e-15 | 4e-15 | 6e-7 | 0 / 0 / 0 | 0 | 87.74 |
| CUB-200 | 2 | ew 0.01/12 | 4e-15 | 3e-15 | 2e-14 | 7e-7 | 0 / 0 / - | 0 | 89.23 |
| CUB-200 | 2 | ew 1/12 | 3e-15 | 2e-15 | 3e-15 | 6e-7 | 0 / 0 / - | 0 | 88.80 |
| CUB-200 | 2 | l1 0.01 | 4e-15 | - | - | 7e-7 | 0 / - / 0 | 0 | 89.10 |

## Latency and memory

NVIDIA L4, PyTorch 2.8.0+cu128. 200 classes (ImageNet-R, seed 1993, final session). Medians after warm-up, CUDA-synchronised. Encoder: ViT-B/16 + LoRA rank 8, float32, synthetic 224x224 inputs, 86.2 M parameters (345 MB float32; LoRA 442 k). Scoring starts from the 768-d feature and ends with a label. The shared whitening metric adds 2.36 MB to every method.


### Batch 1

| method | precision | scoring (ms) | per image (us) | end to end (ms) | images/s end to end | precompute (ms) | peak working (MB) | stored vectors (MB) |
|---|---|---|---|---|---|---|---|---|
| class mean | float32 | 0.258 | 258.0 | 9.44 | 106 | 0.64 | 0.0 | 0.62 |
| class mean | float64 | 0.279 | 279.2 | 9.46 | 106 | 0.61 | 0.0 | 0.62 |
| hard multi-mean K2 | float32 | 0.256 | 255.9 | 9.44 | 106 | 1.43 | 0.0 | 1.23 |
| hard multi-mean K2 | float64 | 0.277 | 276.6 | 9.46 | 106 | 1.41 | 0.0 | 1.23 |
| soft multi-mean K2 | float32 | 0.396 | 396.0 | 9.58 | 104 | 1.43 | 0.0 | 1.23 |
| soft multi-mean K2 | float64 | 0.413 | 412.6 | 9.59 | 104 | 1.42 | 0.0 | 1.23 |
| subspace K2 | float32 | 0.369 | 368.6 | 9.55 | 105 | 2.54 | 2.1 | 1.23 |
| subspace K2 | float64 | 0.379 | 379.0 | 9.56 | 105 | 2.51 | 2.5 | 1.23 |
| SoftHull K2 exact, l2 | float32 | 0.845 | 845.1 | 10.03 | 100 | 2.69 | 2.1 | 1.23 |
| SoftHull K2 exact, l2 | float64 | 0.847 | 846.7 | 10.03 | 100 | 2.61 | 2.5 | 1.23 |
| SoftHull K2 exact, ew | float32 | 0.835 | 834.9 | 10.02 | 100 | 2.70 | 2.1 | 1.23 |
| SoftHull K2 exact, ew | float64 | 0.845 | 844.5 | 10.03 | 100 | 2.62 | 2.5 | 1.23 |
| SoftHull K1 exact | float32 | 0.415 | 414.8 | 9.60 | 104 | 0.64 | 0.0 | 0.62 |
| SoftHull K1 exact | float64 | 0.437 | 437.3 | 9.62 | 104 | 0.62 | 0.0 | 0.62 |
| soft multi-mean K12 | float32 | 0.393 | 393.4 | 9.57 | 104 | 7.31 | 0.0 | 7.38 |
| soft multi-mean K12 | float64 | 0.397 | 397.4 | 9.58 | 104 | 7.28 | 0.1 | 7.38 |
| subspace K12 | float32 | 0.362 | 361.6 | 9.54 | 105 | 9.03 | 7.4 | 7.38 |
| subspace K12 | float64 | 0.380 | 380.1 | 9.56 | 105 | 8.99 | 14.8 | 7.38 |
| SoftHull K2 iterative (all distances) | float64 | 22.956 | 22956.3 | 32.14 | 31 | 2.21 | 107.4 | 1.23 |
| SoftHull K2 iterative (argmin, pruned) | float64 | 9.939 | 9939.2 | 19.12 | 52 | 2.21 | 107.4 | 1.23 |
| SoftHull K12 iterative (all distances) | float64 | 87.796 | 87796.2 | 96.98 | 10 | 8.13 | 121.0 | 7.38 |
| SoftHull K12 iterative (argmin, pruned) | float64 | 51.160 | 51160.3 | 60.34 | 17 | 8.13 | 121.5 | 7.38 |

Encoder alone: 9.18 ms, peak working memory 8 MB.


### Batch 32

| method | precision | scoring (ms) | per image (us) | end to end (ms) | images/s end to end | precompute (ms) | peak working (MB) | stored vectors (MB) |
|---|---|---|---|---|---|---|---|---|
| class mean | float32 | 0.265 | 8.3 | 161.24 | 198 | 1.18 | 0.2 | 0.62 |
| class mean | float64 | 0.495 | 15.5 | 161.47 | 198 | 0.87 | 0.4 | 0.62 |
| hard multi-mean K2 | float32 | 0.263 | 8.2 | 161.24 | 198 | 1.53 | 0.2 | 1.23 |
| hard multi-mean K2 | float64 | 0.621 | 19.4 | 161.60 | 198 | 1.46 | 0.4 | 1.23 |
| soft multi-mean K2 | float32 | 0.405 | 12.6 | 161.38 | 198 | 1.43 | 0.3 | 1.23 |
| soft multi-mean K2 | float64 | 0.678 | 21.2 | 161.66 | 198 | 1.41 | 0.6 | 1.23 |
| subspace K2 | float32 | 0.392 | 12.3 | 161.37 | 198 | 2.58 | 2.2 | 1.23 |
| subspace K2 | float64 | 0.706 | 22.1 | 161.68 | 198 | 2.54 | 2.8 | 1.23 |
| SoftHull K2 exact, l2 | float32 | 0.901 | 28.2 | 161.88 | 198 | 2.70 | 2.5 | 1.23 |
| SoftHull K2 exact, l2 | float64 | 0.899 | 28.1 | 161.88 | 198 | 2.63 | 3.2 | 1.23 |
| SoftHull K2 exact, ew | float32 | 0.877 | 27.4 | 161.86 | 198 | 2.67 | 2.5 | 1.23 |
| SoftHull K2 exact, ew | float64 | 0.906 | 28.3 | 161.88 | 198 | 2.61 | 3.2 | 1.23 |
| SoftHull K1 exact | float32 | 0.438 | 13.7 | 161.42 | 198 | 0.65 | 0.3 | 0.62 |
| SoftHull K1 exact | float64 | 0.515 | 16.1 | 161.49 | 198 | 0.63 | 0.5 | 0.62 |
| soft multi-mean K12 | float32 | 0.397 | 12.4 | 161.38 | 198 | 7.31 | 1.1 | 7.38 |
| soft multi-mean K12 | float64 | 0.722 | 22.6 | 161.70 | 198 | 7.28 | 2.1 | 7.38 |
| subspace K12 | float32 | 0.377 | 11.8 | 161.36 | 198 | 9.03 | 7.8 | 7.38 |
| subspace K12 | float64 | 0.778 | 24.3 | 161.76 | 198 | 8.99 | 15.6 | 7.38 |
| SoftHull K2 iterative (all distances) | float64 | 23.432 | 732.2 | 184.41 | 174 | 2.21 | 107.6 | 1.23 |
| SoftHull K2 iterative (argmin, pruned) | float64 | 24.036 | 751.1 | 185.01 | 173 | 2.21 | 107.8 | 1.23 |
| SoftHull K12 iterative (all distances) | float64 | 116.828 | 3650.9 | 277.81 | 115 | 8.11 | 122.3 | 7.38 |
| SoftHull K12 iterative (argmin, pruned) | float64 | 88.265 | 2758.3 | 249.24 | 128 | 8.11 | 122.4 | 7.38 |

Encoder alone: 160.98 ms, peak working memory 233 MB.


### Batch 128

| method | precision | scoring (ms) | per image (us) | end to end (ms) | images/s end to end | precompute (ms) | peak working (MB) | stored vectors (MB) |
|---|---|---|---|---|---|---|---|---|
| class mean | float32 | 0.265 | 2.1 | 667.34 | 192 | 1.09 | 0.8 | 0.62 |
| class mean | float64 | 0.846 | 6.6 | 667.93 | 192 | 0.85 | 1.6 | 0.62 |
| hard multi-mean K2 | float32 | 0.263 | 2.1 | 667.34 | 192 | 1.48 | 0.8 | 1.23 |
| hard multi-mean K2 | float64 | 0.983 | 7.7 | 668.06 | 192 | 1.43 | 1.6 | 1.23 |
| soft multi-mean K2 | float32 | 0.397 | 3.1 | 667.48 | 192 | 1.42 | 1.2 | 1.23 |
| soft multi-mean K2 | float64 | 1.013 | 7.9 | 668.09 | 192 | 1.42 | 2.4 | 1.23 |
| subspace K2 | float32 | 0.375 | 2.9 | 667.45 | 192 | 2.54 | 2.7 | 1.23 |
| subspace K2 | float64 | 1.008 | 7.9 | 668.09 | 192 | 2.53 | 3.7 | 1.23 |
| SoftHull K2 exact, l2 | float32 | 0.882 | 6.9 | 667.96 | 192 | 2.71 | 3.6 | 1.23 |
| SoftHull K2 exact, l2 | float64 | 1.494 | 11.7 | 668.57 | 191 | 2.60 | 5.3 | 1.23 |
| SoftHull K2 exact, ew | float32 | 0.880 | 6.9 | 667.96 | 192 | 2.68 | 3.6 | 1.23 |
| SoftHull K2 exact, ew | float64 | 1.495 | 11.7 | 668.57 | 191 | 2.61 | 5.3 | 1.23 |
| SoftHull K1 exact | float32 | 0.436 | 3.4 | 667.52 | 192 | 0.64 | 1.0 | 0.62 |
| SoftHull K1 exact | float64 | 0.788 | 6.2 | 667.87 | 192 | 0.63 | 1.8 | 0.62 |
| soft multi-mean K12 | float32 | 0.400 | 3.1 | 667.48 | 192 | 7.30 | 6.9 | 7.38 |
| soft multi-mean K12 | float64 | 1.674 | 13.1 | 668.75 | 191 | 7.28 | 9.1 | 7.38 |
| subspace K12 | float32 | 0.375 | 2.9 | 667.45 | 192 | 9.03 | 9.8 | 7.38 |
| subspace K12 | float64 | 1.655 | 12.9 | 668.73 | 191 | 8.98 | 18.5 | 7.38 |
| SoftHull K2 iterative (all distances) | float64 | 23.799 | 185.9 | 690.88 | 185 | 2.23 | 108.4 | 1.23 |
| SoftHull K2 iterative (argmin, pruned) | float64 | 24.536 | 191.7 | 691.62 | 185 | 2.23 | 109.0 | 1.23 |
| SoftHull K12 iterative (all distances) | float64 | 124.712 | 974.3 | 791.79 | 162 | 8.11 | 126.7 | 7.38 |
| SoftHull K12 iterative (argmin, pruned) | float64 | 110.591 | 864.0 | 777.67 | 165 | 8.11 | 127.3 | 7.38 |

Encoder alone: 667.08 ms, peak working memory 931 MB.


### Batch 512

| method | precision | scoring (ms) | per image (us) | end to end (ms) | images/s end to end | precompute (ms) | peak working (MB) | stored vectors (MB) |
|---|---|---|---|---|---|---|---|---|
| class mean | float32 | 0.299 | 0.6 | 2739.07 | 187 | 1.40 | 4.2 | 0.62 |
| class mean | float64 | 2.400 | 4.7 | 2741.17 | 187 | 0.99 | 6.3 | 0.62 |
| hard multi-mean K2 | float32 | 0.268 | 0.5 | 2739.04 | 187 | 1.42 | 4.2 | 1.23 |
| hard multi-mean K2 | float64 | 2.866 | 5.6 | 2741.64 | 187 | 1.42 | 6.3 | 1.23 |
| soft multi-mean K2 | float32 | 0.397 | 0.8 | 2739.17 | 187 | 1.43 | 5.4 | 1.23 |
| soft multi-mean K2 | float64 | 2.923 | 5.7 | 2741.69 | 187 | 1.40 | 11.1 | 1.23 |
| subspace K2 | float32 | 0.370 | 0.7 | 2739.14 | 187 | 2.54 | 5.0 | 1.23 |
| subspace K2 | float64 | 2.882 | 5.6 | 2741.65 | 187 | 2.51 | 8.2 | 1.23 |
| SoftHull K2 exact, l2 | float32 | 0.880 | 1.7 | 2739.65 | 187 | 2.68 | 8.8 | 1.23 |
| SoftHull K2 exact, l2 | float64 | 3.858 | 7.5 | 2742.63 | 187 | 2.61 | 17.8 | 1.23 |
| SoftHull K2 exact, ew | float32 | 0.872 | 1.7 | 2739.64 | 187 | 2.68 | 8.8 | 1.23 |
| SoftHull K2 exact, ew | float64 | 3.868 | 7.6 | 2742.64 | 187 | 2.61 | 17.8 | 1.23 |
| SoftHull K1 exact | float32 | 0.558 | 1.1 | 2739.33 | 187 | 0.65 | 4.6 | 0.62 |
| SoftHull K1 exact | float64 | 2.415 | 4.7 | 2741.18 | 187 | 0.63 | 7.2 | 0.62 |
| soft multi-mean K12 | float32 | 0.521 | 1.0 | 2739.29 | 187 | 7.31 | 17.7 | 7.38 |
| soft multi-mean K12 | float64 | 6.938 | 13.6 | 2745.71 | 186 | 7.78 | 34.3 | 7.38 |
| subspace K12 | float32 | 0.475 | 0.9 | 2739.24 | 187 | 9.04 | 14.4 | 7.38 |
| subspace K12 | float64 | 6.920 | 13.5 | 2745.69 | 186 | 9.70 | 27.7 | 7.38 |
| SoftHull K2 iterative (all distances) | float64 | 27.084 | 52.9 | 2765.85 | 185 | 3.49 | 112.3 | 1.23 |
| SoftHull K2 iterative (argmin, pruned) | float64 | 26.295 | 51.4 | 2765.06 | 185 | 3.49 | 114.8 | 1.23 |
| SoftHull K12 iterative (all distances) | float64 | 213.524 | 417.0 | 2952.29 | 173 | 9.36 | 141.5 | 7.38 |
| SoftHull K12 iterative (argmin, pruned) | float64 | 129.982 | 253.9 | 2868.75 | 178 | 9.36 | 143.9 | 7.38 |

Encoder alone: 2738.77 ms, peak working memory 3720 MB.
