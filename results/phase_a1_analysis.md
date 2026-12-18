# Phase A1: class means vs cones, static vs transported, at 100 tasks

Status: 2026-12-18, final. All three datasets have 3 seeds (1993-1995) at 100 and 50 tasks. The attribution and oracle
sections use all 3 seeds.

## Summary

- **Cones beat class means on ImageNet-R (+1.57 points last accuracy) and CUB-200 (+1.05), and trail them on ImageNet-A (-1.88)**,
  in every seed.
- **Transport helps in every run**: +1.65 on CUB-200, +0.96 on ImageNet-R, and a smaller, less consistent +0.67 on ImageNet-A.
- **No consistent interaction** between memory type and transport.
- **The ImageNet-A loss comes with small classes.** Building ImageNet-R's memories at ImageNet-A's class sizes turns the cone
  gain into a loss.
- **Uneven ray counts are not the main cause.** With exactly 12 rays for every class, cones still lose on ImageNet-A. With 2 rays
  per class, or a larger `lam`, they are level with class means but not ahead.
- **2 rays for every class at `lam` 0.01 never clearly loses to class means** on the three datasets, and keeps most of the cone gain
  on ImageNet-R and CUB-200. It was picked after seeing test results, so it is a candidate, not a confirmed setting.
- **SoftHull is not distinguishable from soft multi-means** on any dataset, and beats a linear subspace only on ImageNet-R. It
  clearly beats nearest ray, affine and convex hulls.
- **Transport works through the stored vectors**; transporting the scatter adds nothing. It closes 54-62% of the gap to oracle cones.
- **The l2 penalty depends on the generators** at large `lam`; a ray-count-scaled penalty removes this.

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

### CUB-200 (%, 3 seeds)

| Memory | last, `lam` 0.01 | avg, `lam` 0.01 | forgetting, `lam` 0.01 | last, `lam` 1 | avg, `lam` 1 | forgetting, `lam` 1 |
|---|---|---|---|---|---|---|
| Mean, static | 85.81 ± 1.16 | 90.54 ± 2.01 | 9.23 ± 1.69 | 85.81 ± 1.16 | 90.54 ± 2.01 | 9.23 ± 1.69 |
| Mean, transported | 87.35 ± 1.03 | 91.82 ± 1.43 | 7.39 ± 1.28 | 87.35 ± 1.03 | 91.82 ± 1.43 | 7.39 ± 1.28 |
| Cone, static | 86.74 ± 1.18 | 90.75 ± 1.95 | 8.90 ± 1.54 | 85.72 ± 1.00 | 90.35 ± 1.82 | 9.12 ± 1.86 |
| Cone, transported | **88.51** ± 0.89 | **92.13** ± 1.30 | **6.84** ± 1.22 | 87.18 ± 0.73 | 91.84 ± 1.31 | 7.34 ± 1.46 |

| Effect on last accuracy (points) | `lam` 0.01 | by seed | `lam` 1 | by seed |
|---|---|---|---|---|
| Geometry (cone - mean) | +1.05 ± 0.30 | +1.17 / +0.70 / +1.27 | -0.13 ± 0.28 | -0.23 / -0.34 / +0.19 |
| Transport (transported - static) | +1.65 ± 0.20 | +1.42 / +1.76 / +1.78 | +1.50 ± 0.19 | +1.29 / +1.53 / +1.68 |
| Interaction | +0.23 ± 0.52 | -0.21 / +0.81 / +0.08 | -0.08 ± 0.40 | -0.47 / +0.34 / -0.13 |

The cone gain at `lam` 0.01 is smaller on average accuracy: +0.26 ± 0.10.

### `lam` 1

Chosen on ImageNet-A seed 1993, partly on its test set, and not retuned elsewhere. Transported cone minus transported mean, last
accuracy: ImageNet-R +1.93 ± 0.22 (vs +1.61 ± 0.17 at `lam` 0.01), ImageNet-A -0.07 ± 0.17 (vs -1.84 ± 0.71), CUB-200 -0.17 ± 0.30
(vs +1.16 ± 0.14). It is not a safe default for every dataset.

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

## Attribution (final: 3 seeds, 3 datasets)

Every number here is from 3 seeds. **S** = supported under the rule fixed in `experiments/a1/PROTOCOL.md` before the results: all three
seeds agree in sign, and the 95% class-cluster bootstrap interval of the seed average excludes 0. ns = not supported, which is not
evidence of no effect. Brackets are those intervals (classes resampled), so they are wider than the image-level intervals above.
Final session of 100 tasks, transported memories, identical generators (up to 12 rays), metric and query features, unless stated.
Full tables: [phase_a1_attribution_tables.md](phase_a1_attribution_tables.md); per-seed values:
[phase_a1_effects_per_seed.csv](phase_a1_effects_per_seed.csv).

### Matched geometries

Last accuracy, `lam` 0.01. The soft multi-mean temperature (0.03) was chosen by cross-validation on training images.

| Geometry | ImageNet-A (%) | SoftHull minus it | ImageNet-R (%) | SoftHull minus it | CUB-200 (%) | SoftHull minus it |
|---|---|---|---|---|---|---|
| Class mean | 61.40 ± 1.89 | -1.84 [-3.44, -0.28] **S** | 76.94 ± 0.27 | +1.61 [0.91, 2.31] **S** | 87.35 ± 1.03 | +1.16 [0.23, 2.14] **S** |
| Nearest ray | 56.70 ± 2.24 | +2.85 [1.86, 4.01] **S** | 77.89 ± 0.16 | +0.66 [0.26, 1.09] **S** | 87.12 ± 0.44 | +1.39 [0.81, 1.96] **S** |
| Soft multi-mean | 58.48 ± 2.36 | +1.08 [-0.14, 2.37] ns | 78.78 ± 0.39 | -0.23 [-0.66, 0.21] ns | 88.03 ± 1.25 | +0.48 [-0.17, 1.12] ns |
| Linear subspace | 59.10 ± 2.52 | +0.46 [0.09, 0.84] ns | 77.99 ± 0.36 | +0.56 [0.21, 0.92] **S** | 88.41 ± 0.96 | +0.10 [-0.20, 0.42] ns |
| Affine hull | 57.25 ± 2.46 | +2.30 [0.98, 3.59] **S** | 73.81 ± 0.14 | +4.74 [3.65, 5.86] **S** | 88.21 ± 1.02 | +0.30 [-0.13, 0.70] ns |
| Convex hull | 55.65 ± 3.22 | +3.91 [2.07, 5.61] **S** | 74.86 ± 0.53 | +3.69 [2.75, 4.59] **S** | 88.10 ± 0.87 | +0.41 [0.04, 0.80] **S** |
| Cone (SoftHull) | 59.56 ± 2.55 | | 78.55 ± 0.30 | | 88.51 ± 0.89 | |

(The linear subspace row on ImageNet-A is ns although the interval excludes 0, because in seed 1994 the two give exactly the same accuracy.)

| Constraint on the weights (points) | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| Nonnegative | -0.57 [-1.38, 0.23] ns | +0.81 [0.44, 1.21] **S** | -0.01 [-0.33, 0.31] ns |
| Sum to one | -2.87 [-4.25, -1.41] **S** | -3.94 [-4.92, -2.93] **S** | -0.30 [-0.66, 0.04] ns |

At 50 tasks the pattern is the same, except that SoftHull minus class mean on ImageNet-A is -0.46 [-2.01, 1.00] ns, and SoftHull beats
soft multi-mean there (+1.73 **S**).

![Matched geometries](figures/phase_a1/fig1_geometry_t100.png)

### Vector transport and scatter transport, separated (points, last accuracy)

| Memory | Transported part | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| Class mean | stored vectors | +0.56 [-0.05, 1.25] ns | +0.89 [0.43, 1.39] **S** | +1.49 [0.88, 2.14] **S** |
| Class mean | scatter | -0.05 [-0.18, 0.07] ns | -0.19 [-0.29, -0.10] **S** | -0.02 [-0.07, 0.03] ns |
| Cone | stored vectors | +0.52 [-0.06, 1.07] ns | +1.09 [0.72, 1.49] **S** | +1.77 [1.08, 2.53] **S** |
| Cone | scatter | -0.19 [-0.45, 0.06] ns | -0.27 [-0.42, -0.11] **S** | +0.05 [-0.11, 0.21] ns |

Over the mean of five sessions, vector transport is also **S** on ImageNet-A (+0.62 means, +0.66 cones). At 50 tasks vector transport is
larger (+2.66 for means on ImageNet-A, +2.21 on CUB-200, all **S**).

![Transport factorial](figures/phase_a1/fig2_transport_t100.png)

### Class size (ImageNet-R, 3 seeds × 5 reproducible draws)

Cone (12 rays) minus class mean, last accuracy, with memories built from fewer images per class:

| Images per class | `lam` 0.01 | `lam` 1 | 2 rays, `lam` 0.01 (exploratory) |
|---|---|---|---|
| All | +1.61 [0.91, 2.31] **S** | +1.93 [1.38, 2.50] **S** | +1.26 [0.66, 1.82] **S** |
| At most 40 | -0.17 [-0.73, 0.34] ns | +0.54 [0.07, 0.97] **S** | +0.15 [-0.25, 0.54] ns |
| At most 20 | -1.08 [-1.51, -0.68] **S** | -0.33 [-0.69, 0.01] ns | -0.58 [-0.82, -0.34] **S** |
| At most 10 | -1.78 [-2.18, -1.41] **S** | -0.61 [-0.88, -0.34] **S** | -0.78 [-0.97, -0.61] **S** |
| ImageNet-A's sizes | -1.66 [-2.16, -1.19] **S** | -2.17 [-2.69, -1.63] **S** | -0.66 [-1.01, -0.34] **S** |

Giving ImageNet-R ImageNet-A's class sizes changes the cone gap by -3.27 [-3.83, -2.71] **S** at `lam` 0.01.

![Class size](figures/phase_a1/fig4_class_size.png)

### Number of rays (cone, `lam` 0.01; 2 rays is exploratory because it was first chosen on test data)

Last accuracy minus class mean, points. Storage in MB (float32; one class mean per class is 0.61 MB).

| Rays | ImageNet-A | ImageNet-R | CUB-200 | Active coefficients (A / R / CUB) | MB |
|---|---|---|---|---|---|
| 1 | -0.07 ns | -0.03 ns | -0.03 ns | 1.0 / 1.0 / 1.0 | 0.61 |
| 2 | -0.13 ns | +1.26 **S** | +0.64 ns | 1.8 / 1.6 / 1.7 | 1.23 |
| 4 | -0.92 ns | +1.26 **S** | +0.81 ns | 3.1 / 2.5 / 2.9 | 2.46 |
| 8 | -1.76 **S** | +1.58 **S** | +0.96 **S** | 5.0 / 3.8 / 4.6 | 4.92 |
| 12 | -1.84 **S** | +1.61 **S** | +1.16 **S** | 6.3 / 4.6 / 6.0 | 7.37 |
| 24 | -1.71 **S** | +1.77 **S** | +1.15 **S** | 9.6 / 6.5 / 9.9 | 14.75 |

ImageNet-A classes have fewer images, so they hold fewer rays (10.9 on average at 12, 17.7 at 24) and slightly less storage.

Latency (ImageNet-R, 200 classes, NVIDIA L4, float64, ms per query, all class distances): class mean 0.0011 batched / 0.28 one at a
time; 12-ray cone at `lam` 0.01 0.58 / 89; at `lam` 1 0.12 / 23; linear subspace 0.015 / 2.4; soft multi-mean 0.011 / 1.0. Exact
pruning cuts cone prediction to 0.15 ms batched. Cones and convex hulls need an iterative solver: at 12 rays the cone is about 40 times slower than a
subspace or soft multi-mean on the same rays.

![Ray count](figures/phase_a1/fig3_ray_count_t100.png)

### Settings chosen by cross-validation on training images

Seed 1993, final router, 5 folds, averaged over the three datasets; no test data. Last accuracy minus class mean:

| Choice | Setting | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| Cone, any ray count | 24 rays, l2, `lam` 1 | -0.75 [-2.26, 0.68] ns | +2.15 [1.55, 2.76] **S** | +0.76 [0.11, 1.41] **S** |
| Cone, 12 rays | 12 rays, l2, `lam` 1 | -0.07 [-1.45, 1.30] ns | +1.93 [1.38, 2.50] **S** | -0.17 [-1.05, 0.65] ns |
| Subspace | 24 rays, l2, `lam` 1 | -0.68 [-2.25, 0.85] ns | +2.03 [1.38, 2.67] **S** | +0.89 [0.21, 1.55] **S** |
| Soft multi-mean | 2 rays, tau 0.03 | -0.42 [-1.48, 0.66] ns | +1.12 [0.46, 1.73] **S** | +0.40 [-0.42, 1.22] ns |

The CV-selected cone and the CV-selected subspace are within 0.2 points of each other on every dataset.

### Penalty and ray duplication

Repeating a ray leaves the cone unchanged, so any change comes from the penalty. Change in last accuracy on the altered classes (points):

| Penalty | Rays of half the classes repeated 4 times (A / R / CUB) | 47 classes cut to 2-11 rays (A / R / CUB) |
|---|---|---|
| none | 0 / 0 / 0 | -2.78 / -2.40 / -1.97, all **S** |
| `lam` a², `lam` 0.01 (released) | +0.17 ns / +0.07 **S** / +0.20 **S** | -2.66 / -2.43 / -2.11, all **S** |
| `lam` a², `lam` 1 | +4.58 / +2.84 / +4.08, all **S** | -7.87 / -6.65 / -12.16, all **S** |
| `lam` (K/12) a², `lam` 1 | 0 / 0 / 0 | -0.54 ns / -0.69 **S** / -0.67 **S** |
| `lam` \|a\|₁ and (\|a\|₁)², any `lam` | 0 / 0 / 0 | -0.67 to -2.58 |

Against the released penalty (`lam` a², 0.01): no penalty differs by at most 0.03 points (ns everywhere); `lam` (K/12) a² at `lam` 1
gives +1.71 **S** on ImageNet-A, +0.32 **S** on ImageNet-R and -1.33 **S** on CUB-200; `lam` |a|₁ at `lam` 1 collapses (-39.6 on
ImageNet-A).

![Duplication](figures/phase_a1/fig5_duplication.png)

## Experiment 2: oracle geometry recovery (3 seeds, 100 tasks)

Old-class training images were re-encoded with the router of the current session, for evaluation only (this breaks the exemplar-free
setting). Protocol fixed beforehand in `experiments/a1/PROTOCOL_ORACLE.md`. Full tables:
[phase_a1_oracle_tables.md](phase_a1_oracle_tables.md).

Last accuracy (%), same metric and test features for all three memories:

| Memory | ImageNet-A static / transported / oracle | ImageNet-R | CUB-200 |
|---|---|---|---|
| Class mean | 60.76 / 61.40 / 61.90 | 76.02 / 76.94 / 76.88 | 85.81 / 87.35 / 88.21 |
| Cone, 12 rays | 58.85 / 59.56 / 60.15 | 77.54 / 78.55 / 79.17 | 86.74 / 88.51 / 89.84 |
| Soft multi-mean, 12 rays | 57.89 / 58.48 / 58.83 | 77.72 / 78.78 / 79.14 | 86.63 / 88.03 / 89.92 |

Share of the static-to-oracle gap closed by transport (seed-averaged, class bootstrap):

| Memory | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| Class mean | 56% [6, 107] | 107% [79, 200] | 64% [48, 90] |
| Cone, 12 rays | 54% [19, 110] | 62% [48, 83] | 57% [42, 75] |
| Soft multi-mean, 12 rays | undefined (gap ns) | 75% [57, 110] | 42% [31, 58] |

Gap remaining after transport (oracle minus transported), cone minus class mean: +0.09 ns on ImageNet-A, +0.68 [0.33, 1.03] **S** on
ImageNet-R, +0.47 ns on CUB-200.

Geometry at the last session (static → transported): class-mean error 0.080 → 0.051 (A), 0.084 → 0.061 (R), 0.082 → 0.063 (CUB);
whitened ray cosine to the matched oracle 0.971 → 0.977, 0.970 → 0.981, 0.983 → 0.988. Scatter error falls on ImageNet-A and CUB-200
but not on ImageNet-R (0.145 → 0.143).

Drift: drift and class age are almost the same variable (Spearman 0.99-1.00). Within age terciles, drift is strongly associated with
the error transport removes (0.46-0.94) and the ray cosine it gains (0.86-0.94), but weakly with the accuracy it gains (-0.01 to 0.29).
These are associations over classes, not causal effects.

![Oracle accuracy](figures/phase_a1/oracle_fig1_accuracy.png)
![Ray alignment](figures/phase_a1/oracle_fig2_alignment.png)

## Claims

### Supported (all three seeds agree, class interval excludes 0)

1. SoftHull beats nearest ray and convex hull on all three datasets, and affine hull on ImageNet-A and ImageNet-R.
2. SoftHull beats class means on ImageNet-R (+1.61) and CUB-200 (+1.16), and loses on ImageNet-A (-1.84), at 100 tasks.
3. Requiring the weights to sum to one hurts on ImageNet-A and ImageNet-R.
4. Vector transport improves class means and cones on ImageNet-R and CUB-200 (and on ImageNet-A over five sessions, and at 50 tasks).
5. Scatter transport slightly lowers accuracy on ImageNet-R (-0.19 means, -0.27 cones).
6. Small classes reverse the cone gain: ImageNet-R at ImageNet-A's class sizes changes the cone gap by -3.27.
7. The l2 penalty depends on the generators: at `lam` 1, repeating rays raises and cutting rays lowers the accuracy of the affected
   classes on all three datasets. Scaling the penalty by the ray count (kl2) makes accuracy exactly invariant to duplication.
8. Cutting rays hurts the affected classes even without any penalty (-2.0 to -2.8), so ray count also matters geometrically.
9. Transport recovers part but not all of the oracle gap for cones on all three datasets (54-62%); on ImageNet-R cones keep a larger
   remaining gap than class means.

### Not supported

1. SoftHull differs from soft multi-mean (no dataset), or from a linear subspace on ImageNet-A or CUB-200.
2. Nonnegativity of the weights helps on ImageNet-A or CUB-200 (it helps only on ImageNet-R, +0.81).
3. Any interaction between memory type and transport (main 2×2, all datasets).
4. The CV-selected cone beats class means on ImageNet-A; the 12-ray CV setting on CUB-200.
5. The cone loss on ImageNet-A at 50 tasks (-0.46 ns).
6. The exploratory 2-ray setting beats class means on ImageNet-A or CUB-200 (it does on ImageNet-R).
7. Stale memories explain why cones lose on ImageNet-A: even with oracle memories cones trail class means (60.15 vs 61.90).

### Interpretation

- The cone gain over class means on ImageNet-R and CUB-200 is mostly a gain from storing several vectors per class with
  free-sign or nonnegative weights: soft multi-means and subspaces on the same rays come within about half a point. The evidence that
  the cone shape itself matters is limited to ImageNet-R (nonnegativity +0.81, subspace +0.56).
- Transport works through the stored vectors. Transporting the scatter adds nothing.
- The ImageNet-A loss is a small-class effect, not a staleness effect; fewer rays or a ray-count-aware penalty remove most of it.
- The released penalty (`lam` 0.01) is effectively no penalty. Stronger l2 penalties make the score depend on how many copies of each
  ray are stored.

## Limits

- Three seeds at most. Seeds change the class order and training, but share the same train and test images.
- Sections 1 and 3 and the CUB-200 ray-count control use one seed. The attribution and oracle sections use 3 seeds. The ray settings in section 2 were compared on the test sets, including the 2-ray
  candidate.
- No correction for multiple comparisons: with this many claims, some single **S** verdicts near the boundary may not replicate.
- Cross-validation used one seed and the final router only.
- A 12-ray cone stores up to 12 times as many vectors as a class mean, so the geometry effect includes extra storage.
- These are single-router results. They are not comparable with the full SoftHull numbers in `expected.md`.
