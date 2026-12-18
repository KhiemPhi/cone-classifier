# All method results: SoftHull and matched baselines

2026-12-18. Every method scores the same stored rays, with the same features, metric and transport. "Rays" is the number of vectors per class; 12 is a maximum, since small classes have fewer. **Bold** is the best value in a column, not a significance claim.

## Summary

- Evidence-weighted SoftHull with 12 rays has the best average at both 100 and 50 tasks.
- It does not consistently beat the linear subspace or the soft multi-prototype. Many differences below about 0.5 points cannot be told apart from noise with three seeds.
- When the soft multi-prototype and the subspace get image counts or shrinkage toward the class mean, the best methods are nearly tied (last table).

## Test accuracy, 100 tasks

Accuracy (%) over all classes after the last task, mean ± SD over three seeds. Average = mean of the three datasets.

| Method | Rays | ImageNet-A | ImageNet-R | CUB-200 | Average |
|---|---|---|---|---|---|
| Class mean | 1 | 61.40 ± 1.89 | 76.94 ± 0.27 | 87.35 ± 1.03 | 75.23 |
| Nearest ray | 2 | 60.32 ± 1.97 | 77.88 ± 0.40 | 87.76 ± 0.91 | 75.32 |
| Nearest ray | 12 | 56.70 ± 2.24 | 77.89 ± 0.16 | 87.12 ± 0.44 | 73.90 |
| Soft multi-prototype | 2 | 60.98 ± 1.56 | 78.06 ± 0.58 | 87.74 ± 0.99 | 75.59 |
| Soft multi-prototype | 12 | 59.73 ± 1.92 | 78.67 ± 0.63 | 85.34 ± 1.16 | 74.58 |
| Linear subspace | 2 | 61.33 ± 2.03 | 78.12 ± 0.48 | 87.35 ± 0.81 | 75.60 |
| Linear subspace | 12 | 61.20 ± 1.82 | 78.86 ± 0.27 | 87.22 ± 0.73 | 75.76 |
| Affine hull | 2 | 57.85 ± 2.33 | 77.17 ± 0.16 | 87.77 ± 1.18 | 74.26 |
| Affine hull | 12 | 58.70 ± 2.69 | 77.85 ± 0.25 | 88.27 ± 0.98 | 74.94 |
| Convex hull | 2 | 57.85 ± 2.33 | 77.16 ± 0.16 | 87.76 ± 1.15 | 74.26 |
| Convex hull | 12 | 55.65 ± 3.22 | 74.87 ± 0.51 | 88.03 ± 0.84 | 72.85 |
| SoftHull, original | 2 | 61.27 ± 2.22 | 78.19 ± 0.55 | 87.98 ± 1.01 | 75.81 |
| SoftHull, original | 12 | 59.56 ± 2.55 | 78.55 ± 0.30 | **88.51** ± 0.89 | 75.54 |
| SoftHull, tuned uniform penalty | 2 | 61.27 ± 2.22 | 78.16 ± 0.53 | 87.97 ± 1.07 | 75.80 |
| SoftHull, tuned uniform penalty | 12 | 61.33 ± 2.07 | 78.87 ± 0.30 | 87.18 ± 0.73 | 75.79 |
| SoftHull, evidence-weighted | 2 | 61.55 ± 2.12 | 78.31 ± 0.48 | 87.97 ± 1.04 | 75.94 |
| SoftHull, evidence-weighted | 12 | **61.64** ± 1.45 | **79.22** ± 0.49 | 88.11 ± 1.03 | **76.32** |

## Test accuracy, 50 tasks

| Method | Rays | ImageNet-A | ImageNet-R | CUB-200 | Average |
|---|---|---|---|---|---|
| Class mean | 1 | 62.43 ± 1.17 | 77.98 ± 0.25 | 85.95 ± 0.20 | 75.45 |
| Nearest ray | 2 | 61.42 ± 0.60 | 78.77 ± 0.10 | 86.01 ± 0.38 | 75.40 |
| Nearest ray | 12 | 59.07 ± 0.56 | 78.46 ± 0.16 | 85.74 ± 0.31 | 74.42 |
| Soft multi-prototype | 2 | 61.53 ± 0.53 | 78.93 ± 0.10 | 85.88 ± 0.52 | 75.45 |
| Soft multi-prototype | 12 | 61.27 ± 0.90 | 79.40 ± 0.26 | 83.98 ± 0.41 | 74.88 |
| Linear subspace | 2 | 62.17 ± 0.49 | 78.93 ± 0.14 | 85.78 ± 0.77 | 75.63 |
| Linear subspace | 12 | 62.61 ± 0.69 | 79.49 ± 0.08 | 86.13 ± 0.62 | 76.08 |
| Affine hull | 2 | 60.35 ± 0.78 | 78.04 ± 0.31 | 86.09 ± 0.21 | 74.83 |
| Affine hull | 12 | 61.31 ± 0.99 | 78.67 ± 0.52 | 86.57 ± 0.49 | 75.52 |
| Convex hull | 2 | 60.35 ± 0.78 | 78.04 ± 0.33 | 86.12 ± 0.11 | 74.84 |
| Convex hull | 12 | 59.23 ± 0.38 | 76.19 ± 0.26 | 86.92 ± 0.28 | 74.11 |
| SoftHull, original | 2 | 62.15 ± 0.51 | 78.86 ± 0.06 | 86.37 ± 0.31 | 75.79 |
| SoftHull, original | 12 | 61.97 ± 0.32 | 79.18 ± 0.22 | **87.09** ± 0.43 | 76.08 |
| SoftHull, tuned uniform penalty | 2 | 62.15 ± 0.37 | 78.88 ± 0.08 | 86.44 ± 0.33 | 75.82 |
| SoftHull, tuned uniform penalty | 12 | 62.56 ± 0.73 | 79.47 ± 0.03 | 86.12 ± 0.61 | 76.05 |
| SoftHull, evidence-weighted | 2 | **62.63** ± 0.62 | 78.98 ± 0.20 | 86.53 ± 0.21 | 76.05 |
| SoftHull, evidence-weighted | 12 | 62.54 ± 0.96 | **79.54** ± 0.09 | 86.71 ± 0.23 | **76.26** |

## Upgraded methods: cross-validation, not test accuracy

**Do not compare these numbers with the tables above.** They are 5-fold cross-validation accuracies (%) on training images, 100 tasks, for settings frozen on other runs: ImageNet-A and ImageNet-R use two held-out class orders, CUB-200 uses three seeds and was not used for tuning. The router was trained on these images. The upgraded methods have not been run on the test sets.

| Method | Rays | ImageNet-A | ImageNet-R | CUB-200 | Average |
|---|---|---|---|---|---|
| Class mean | 1 | 62.26 | 76.83 | 87.34 | 75.48 |
| Soft multi-prototype, plain | 2 | 60.81 | 77.90 | 86.92 | 75.21 |
| Soft multi-prototype, upgraded | 12 | **62.54** | 78.74 | 87.93 | **76.40** |
| Linear subspace, upgraded | 12 | 62.49 | 78.90 | 87.75 | 76.38 |
| SoftHull, current evidence-weighted | 12 | 61.68 | **78.95** | **88.15** | 76.26 |
| SoftHull, redesigned | 12 | 62.27 | 78.94 | 87.97 | 76.39 |

- **Upgraded soft multi-prototype:** image-count weights and rays pulled toward the class mean.
- **Upgraded subspace and redesigned SoftHull:** rays pulled toward the class mean, and a penalty that shrinks coefficients toward the image-count proportions.
- **The redesigned SoftHull did not pass its preset test** of beating the upgraded soft multi-prototype: -0.27 [-0.54, +0.00] on ImageNet-A, +0.20 [+0.08, +0.35] on ImageNet-R, +0.04 [-0.06, +0.14] on CUB-200 (points, 95% intervals from resampling classes).

## Notes

- **Settings** were chosen by cross-validation on training images of ImageNet-A and ImageNet-R. The original SoftHull keeps its released penalty (0.01) and is never tuned.
- **The soft multi-prototype's 12-ray CUB-200 scores are low** because its temperature was tuned on the other two datasets. Tuned on CUB-200's own training images, it reaches 88.03 at 100 tasks and 86.53 at 50. The linear subspace is affected too: 88.58 at 100 tasks and 87.08 at 50, level with SoftHull.
- **Against the strongest alternative tuned on its own dataset,** SoftHull is better in 1 of 12 comparisons at 100 tasks (ImageNet-R, 12 rays, evidence-weighted: +0.36 [+0.14, +0.59]), in none at 50 tasks, and worse in none, after correction for multiple comparisons.
- **Two-ray results are exploratory:** two rays was first chosen after seeing test results. With two rays, "SoftHull, original" is the original rule on two rays, not the released 12-ray method.
- **No independent confirmation:** all three test sets had already informed the method's development.
- These are single-router class-memory readouts, not the full released pipeline, whose reported accuracies are higher.
