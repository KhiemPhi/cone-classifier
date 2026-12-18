# Phase A2: adaptive geometric complexity

Question: does choosing the ray count per class improve the accuracy-memory trade-off? Policies and losses are defined in
[PROTOCOL.md](../experiments/a2/PROTOCOL.md); full tables are in [data/a2_tables.md](tables/a2_tables.md). Ray counts are fixed when a class arrives, using
only that class's images, the other classes of the same task and the memories already stored.

## Selection (training-image CV, seed 1993, ImageNet-A and ImageNet-R)

| memory | penalty chosen | CV accuracy | vectors per class |
|---|---|---|---|
| B, one ray per 10 images, evidence weights (**selected**) | `lam` 1/12 | 71.45 | 5.2 |
| 12 rays, evidence weights | `lam` 1/12 | 71.23 | 11.2 |
| 2 rays, evidence weights | `lam` 1/12 | 71.04 | 2.0 |
| B, one ray per 20 images, l2 | `lam` 0.1 | 70.91 | 2.8 |
| C (validation loss), evidence weights | gamma 0.5 | 70.84 | 1.7 |
| class mean | | 70.28 | 1.0 |
| C (validation loss), l2 | gamma 2 | 70.23 | 1.6 |
| released SoftHull | `lam` 0.01 | 70.19 | 11.2 |

The router was trained on these images, so CV ranks settings but does not estimate test accuracy.

## Test results, 100 tasks, three seeds (last accuracy, points)

| comparison | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| selected minus released (primary) | +1.91 [+0.82, +2.98] | +0.78 [+0.39, +1.17] | -0.47 [-1.12, +0.22] |
| selected minus evidence weights with 12 rays | -0.18 [-0.85, +0.56] | +0.11 [-0.02, +0.24] | -0.07 [-0.27, +0.14] |
| selected minus evidence weights with 2 rays | -0.09 [-1.01, +0.74] | +1.02 [+0.69, +1.35] | +0.07 [-0.17, +0.34] |
| vectors per class, selected | 2.7 | 9.4 | 4.2 |

- **The sample-size rule saves memory without a measurable accuracy cost** relative to the same penalty with 12 rays. The gain over the
  released method comes from the penalty, not from adapting the ray count.
- **Adapting is not clearly better than a small fixed count.** Two evidence-weighted rays match the selected arm on ImageNet-A and
  CUB-200. Only ImageNet-R, with many images per class, benefits from more rays.
- **The saving is uneven.** On ImageNet-R the rule still stores 9.4 of 12 vectors, because most classes have over 100 images.

## Policies C and D

- Policy C (validation loss) picks one ray for 78-93 % of classes on ImageNet-A and CUB-200. With l2 it is worse than the released
  method on ImageNet-R (-1.11) and CUB-200 (-3.44). With evidence weights it is cheap (1.1-2.9 vectors) and near the class mean
  on ImageNet-A and CUB-200, but better than it on ImageNet-R (+1.67).
- Policy D (fixed budget) did not beat a uniform allocation of the same budget anywhere. With l2 it was worse in five of nine
  comparisons (ImageNet-A at budgets 2 and 4, ImageNet-R at 2, CUB-200 at 4 and 6). With evidence weights eight differences are
  inconclusive and one is worse (CUB-200, budget 6, -0.25).
- Likely reason, not tested: the validation loss is measured when few classes exist, so it is nearly zero for most early classes and
  says little about the ray count that is best after 100 tasks.

## 50 tasks (secondary, uncorrected)

The selected arm is again above the released method on ImageNet-A (+1.14 [+0.09, +2.31]) and ImageNet-R (+0.44 [+0.03, +0.91]), and
inconclusive on CUB-200 (-0.45 [-1.09, +0.20]).
