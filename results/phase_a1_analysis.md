# Phase A1: class means vs cones, static vs transported, at 100 tasks

Status: 2026-12-17. ImageNet-A and ImageNet-R have 3 seeds (1993-1995), CUB-200 has 1 (1993). CUB-200 seeds 1994 and 1995
and all 50-task runs are still in progress and are not included.

## Summary

- **Cones beat class means on ImageNet-R (+1.57 points last accuracy) and trail them on ImageNet-A (-1.88)**, in every seed.
- **Transport helps in every run**: +0.96 on ImageNet-R, and a smaller, less consistent +0.67 on ImageNet-A.
- **No consistent interaction** between memory type and transport.
- **The ImageNet-A loss comes with small classes.** Building ImageNet-R's memories at ImageNet-A's class sizes turns the cone
  gain into a loss.
- **Uneven ray counts are not the main cause.** With exactly 12 rays for every class, cones still lose on ImageNet-A. With 2 rays
  per class, or a larger `lam`, they are level with class means but not ahead.
- **2 rays for every class at `lam` 0.01 never clearly loses to class means** on the three datasets, and keeps most of the cone gain
  on ImageNet-R and CUB-200. It was picked after seeing test results, so it is a candidate, not a confirmed setting.

## Setup

- 100 tasks of 2 classes. One rank-8 LoRA router per dataset and seed; all four memories are scored on the same saved features.
- Class mean: 1 vector per class. Cone: up to 12 rays per class (never more than its training images), `lam` 0.01.
- Transport: stored vectors are multiplied by ridge maps fitted on each new task's images.
- All four memories share one whitening metric, built from the transported scatters.
- "±" is the sample standard deviation over seeds. Brackets are 95% bootstrap intervals over test images within one seed.

## Main results (%, `lam` 0.01)

| Memory | ImageNet-A last | ImageNet-A avg | ImageNet-A forgetting | ImageNet-R last | ImageNet-R avg | ImageNet-R forgetting |
|---|---|---|---|---|---|---|
| Mean, static | 60.76 ± 1.57 | 70.25 ± 2.36 | 12.88 ± 1.23 | 76.02 ± 0.38 | 82.19 ± 0.62 | 8.09 ± 0.47 |
| Mean, transported | **61.40** ± 1.89 | **70.90** ± 2.49 | 11.60 ± 0.84 | 76.94 ± 0.27 | 83.00 ± 0.60 | **6.37** ± 0.20 |
| Cone, static | 58.85 ± 2.30 | 68.17 ± 2.70 | 13.10 ± 1.20 | 77.54 ± 0.32 | 82.82 ± 0.43 | 8.19 ± 0.51 |
| Cone, transported | 59.56 ± 2.55 | 68.77 ± 3.01 | **11.48** ± 0.77 | **78.55** ± 0.30 | **83.87** ± 0.49 | 6.59 ± 0.09 |

Forgetting is per task.

### Effects on last accuracy (points)

| Effect | ImageNet-A | by seed | ImageNet-R | by seed |
|---|---|---|---|---|
| Geometry (cone - mean) | -1.88 ± 0.72 | -1.55 / -1.38 / -2.70 | +1.57 ± 0.07 | +1.50 / +1.57 / +1.64 |
| Transport (transported - static) | +0.67 ± 0.59 | +1.35 / +0.33 / +0.33 | +0.96 ± 0.15 | +1.08 / +0.80 / +1.01 |
| Interaction | +0.07 ± 0.24 | -0.20 / +0.26 / +0.13 | +0.08 ± 0.43 | +0.57 / -0.23 / -0.08 |

### CUB-200, seed 1993 only (%)

| Memory | last, `lam` 0.01 | last, `lam` 1 | avg, `lam` 0.01 | avg, `lam` 1 |
|---|---|---|---|---|
| Mean, static | 86.77 | 86.77 | 92.18 | 92.18 |
| Mean, transported | 88.30 | 88.30 | 93.10 | 93.10 |
| Cone, static | 88.04 | 86.77 | 92.48 | 91.97 |
| Cone, transported | **89.36** | 87.83 | **93.23** | 93.09 |

### `lam` 1

Chosen on ImageNet-A seed 1993, partly on its test set, and not retuned elsewhere. Transported cone minus transported mean, last
accuracy: ImageNet-R +1.93 ± 0.22 (vs +1.61 ± 0.17 at `lam` 0.01), ImageNet-A -0.07 ± 0.17 (vs -1.84 ± 0.71), CUB-200 -0.47 (vs
+1.06). It is not a safe default for every dataset.

## Why cones trail on ImageNet-A

Training images per class: ImageNet-A min 2, median 21, max 86, with 47 of 200 classes below 12. ImageNet-R min 38, median 111,
max 349.

### 1. Class size

ImageNet-R seed 1993, changing only the images used to build the class memories. Transported cone minus mean, last accuracy:

| Memories built from | `lam` 0.01 | `lam` 1 |
|---|---|---|
| All images | +1.78 [1.10, 2.43] | +2.13 [1.57, 2.72] |
| At most 40 per class | -0.40 [-0.91, 0.11] | +0.39 [-0.04, 0.81] |
| At most 20 per class | -0.94 [-1.38, -0.53] | -0.05 [-0.43, 0.33] |
| At most 10 per class | -1.44 [-1.84, -1.06] | -0.46 [-0.78, -0.16] |
| ImageNet-A's class sizes | -1.70 [-2.18, -1.26] | -2.10 [-2.54, -1.68] |

### 2. Ray count controlled

ImageNet-A, 3 seeds, transported, last accuracy (%):

| Ray setup | `lam` | Class mean | Cone | Cone - mean | by seed |
|---|---|---|---|---|---|
| Up to 12 rays, uneven (original) | 0.01 | 61.40 ± 1.89 | 59.56 ± 2.55 | -1.84 ± 0.71 | -1.65 / -1.25 / -2.63 |
| Exactly 2 rays, all classes | 0.01 | 61.40 ± 1.89 | 61.27 ± 2.22 | -0.13 ± 0.35 | 0.00 / +0.13 / -0.53 |
| Exactly 12 rays, 153 classes* | 0.01 | 65.02 ± 2.00 | 63.30 ± 2.79 | -1.72 ± 0.90 | -1.65 / -0.86 / -2.65 |
| Up to 12 rays, uneven (original) | 1 | 61.40 ± 1.89 | 61.33 ± 2.07 | -0.07 ± 0.17 | +0.07 / 0.00 / -0.26 |
| Exactly 2 rays, all classes | 1 | 61.40 ± 1.89 | 60.92 ± 2.14 | -0.48 ± 0.65 | -0.92 / +0.26 / -0.79 |
| Exactly 12 rays, 153 classes* | 1 | 65.02 ± 2.00 | 65.12 ± 2.19 | +0.10 ± 0.25 | +0.07 / +0.36 / -0.14 |

\* Drops the 47 classes with fewer than 12 training images, for means too. This is an easier task: compare within a row only.

On average accuracy (every 10th task), cones stay about 0.4-0.6 points behind class means even in the best of these setups.

#### All three datasets

Transported cone minus transported mean, last accuracy (points):

| Dataset | Up to 12 rays, `lam` 0.01 (original) | Exactly 2 rays, `lam` 0.01 | Up to 12 rays, `lam` 1 | Exactly 2 rays, `lam` 1 |
|---|---|---|---|---|
| ImageNet-A (3 seeds) | -1.84 ± 0.71 | -0.13 ± 0.35 | -0.07 ± 0.17 | -0.48 ± 0.65 |
| ImageNet-R (3 seeds) | +1.61 ± 0.17 | +1.26 ± 0.30 | +1.93 ± 0.22 | +1.01 ± 0.34 |
| CUB-200 (1 seed) | +1.06 [0.17, 1.95] | +0.81 [0.04, 1.57] | -0.47 [-1.27, 0.34] | -2.88 [-4.03, -1.82] |

Every ImageNet-R and CUB-200 class has at least 32 training images, so "up to 12" is exactly 12 rays there. Going from 12 rays to 2
at `lam` 0.01 costs about 0.3 points on those two datasets, so most of the cone gain does not come from storing many more vectors.

### 3. Fewer rays than other classes

ImageNet-R seed 1993, all images kept. 47 random classes get the ray counts (2-11) of ImageNet-A's small classes and the other 153
keep 12. Change in last accuracy vs 12 rays everywhere, mean of 5 draws:

| Test images of | `lam` 0.01 | `lam` 1 |
|---|---|---|
| the 47 classes | -2.38 | -7.04 |
| the other 153 classes | +0.57 | +0.94 |
| all classes | -0.12 | -0.93 |

### Reading

- Having fewer rays than other classes does hurt the affected classes, mostly at `lam` 1. On ImageNet-A those classes hold few test
  images (121 of 1,519), so it moves the overall score little.
- The likelier main cause is too many rays for too few images, so that rays follow individual photos. Both fewer rays and a larger
  `lam` remove most of the loss. This is an interpretation consistent with the controls, not a direct measurement.

## Limits

- Three seeds at most. Seeds change the class order and training, but share the same train and test images.
- Sections 1 and 3 use one seed. The ray settings in section 2 were compared on the test sets, including the 2-ray
  candidate.
- A 12-ray cone stores up to 12 times as many vectors as a class mean, so the geometry effect includes extra storage.
- These are single-router results. They are not comparable with the full SoftHull numbers in `expected.md`.
