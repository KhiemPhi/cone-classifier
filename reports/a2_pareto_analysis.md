# Phase A2: accuracy, memory and computation

100 tasks, three seeds. Frontiers use point estimates; many neighbouring points differ by less than their uncertainty. All 24 distinct arms
are in [data/a2_analysis.md](tables/a2_analysis.md).

![Accuracy against stored vectors](figures/a2_pareto.png)

## Main options

| method | vectors per class (A / R / CUB) | accuracy (A / R / CUB) | vectors, MB (R) | scoring ms, batch 1 | batch 512 |
|---|---|---|---|---|---|
| class mean | 1 / 1 / 1 | 61.40 / 76.94 / 87.35 | 0.61 | 0.6 | 2.5 |
| nearest of 2 rays | 2 / 2 / 2 | 60.32 / 77.88 / 87.76 | 1.23 | 1.2 | 3.8 |
| **evidence weights, 2 rays, exact** | 2 / 2 / 2 | 61.55 / 78.31 / 87.97 | 1.23 | 2.5 | 5.3 |
| evidence weights, 4 rays | 4.0 / 4 / 4 | 61.51 / 78.82 / 88.01 | 2.46 | 17.3 | 29.6 |
| selected (one ray per 10 images) | 2.7 / 9.4 / 4.2 | 61.47 / 79.33 / 88.04 | 5.80 | 39.4 | 213.9 |
| evidence weights, 12 rays | 10.9 / 12 / 12 | 61.64 / 79.22 / 88.11 | 7.37 | 25.3 | 40.6 |
| released SoftHull | 10.9 / 12 / 12 | 59.56 / 78.55 / 88.51 | 7.37 | 52.2 | 134.9 |

- **Memory:** the released method is on the frontier only on CUB-200, where it has the highest point estimate. Evidence-weighted arms make up
  most of the frontier on all three datasets.
- **Latency: the selected arm is slower than the released method** from batch 32 up (116 against 92 ms at 32; 214 against 135 ms at 512). Its
  classes have up to 12 different ray counts, and the current code solves each count as a separate group. A padded solver might remove this;
  that has not been tried.
- **Two evidence-weighted rays with the exact solver are the most practical point.** Against the released method: one sixth of the
  vectors, 21-25 times faster scoring, +2.00 points on ImageNet-A, and inconclusive differences on ImageNet-R (-0.24 [-0.71, +0.27]) and
  CUB-200 (-0.54 [-1.23, +0.20]). It is not shown to be non-inferior on those two: both intervals cross the -0.5 margin. This arm was
  singled out after seeing test results, so it needs confirmation on untouched data.

## Equal memory: multi-means and subspaces

| selected arm minus, same rays | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| soft multi-mean, frozen tau 0.01 (primary) | +2.72 | +0.97 | +0.20 [-0.47, +0.87] |
| soft multi-mean, tau 0.03 (fairer, post-hoc) | +1.91 [+0.72, +3.10] | +0.57 [+0.17, +1.00] | +0.27 [-0.38, +1.00] |
| subspace (primary) | +1.62 | +0.64 (not after Holm) | +0.55 [-0.17, +1.38] |

The frozen tau was chosen by CV for a different ray rule and handicapped the soft multi-mean; the second row uses the tau CV prefers on these
rays. The advantage shrinks but stays on ImageNet-A and ImageNet-R. This is equal memory, not equal compute: at batch 512 the soft
multi-mean takes 9.5 ms and the subspace 17.9 ms, against 213.9 ms.

## Storage and timing notes

- Persistent storage besides the vectors: the 768 x 768 metric, 2.36 MB in float32, shared by all methods. Evidence weights add under 0.01 MB.
  The encoder has 86.2 M parameters, about 345 MB, so class vectors add about 2 % at most.
- Latency: NVIDIA L4, ImageNet-R seed 1993, 200 classes, float64, idle machine, medians after warm-up, memories loaded. The setup of each
  penalty matrix is included in every call. End to end, add the encoder: 9.2 ms at batch 1 and 2.7 s at batch 512.
- Peak working memory at batch 512: 7 MB for the mean and two-ray multi-means, 18 MB for exact two-ray SoftHull, 53 MB for the selected arm,
  about 120 MB with 12 rays.
