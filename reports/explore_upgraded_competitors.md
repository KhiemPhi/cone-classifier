# Exploration record: upgraded competitors and a redesigned SoftHull (failed prespecified comparison)

2026-12-18. Kept in full because the outcome is unfavourable to SoftHull. It is separate from Phase A3, whose verdicts it does not change. Plan and running log, written before each step: [PLAN.md](../experiments/explore/PLAN.md).

## Outcome

**The redesigned SoftHull failed its prespecified comparison** with the best soft multi-prototype. The pass rule was: higher on all three datasets, with the 95% class interval above 0 on at least two.

| held-out CV, redesigned SoftHull minus | ImageNet-A | ImageNet-R | CUB-200 | |
|---|---|---|---|---|
| **upgraded soft multi-prototype (primary)** | -0.27 [-0.54, +0.00] | +0.20 [+0.08, +0.35] | +0.04 [-0.06, +0.14] | **failed** |
| upgraded linear subspace | -0.22 [-0.47, +0.05] | +0.05 [-0.08, +0.17] | +0.22 [+0.12, +0.33] | secondary |
| present evidence-weighted SoftHull | +0.59 [+0.16, +1.03] | -0.00 [-0.20, +0.18] | -0.18 [-0.34, -0.03] | secondary |

The present evidence-weighted SoftHull against the upgraded soft multi-prototype (computed afterwards): -0.86 [-1.38, -0.34], +0.21 [-0.00, +0.44], +0.22 [+0.09, +0.36].

## Held-out accuracy (%)

5-fold cross-validation on training images, 100 tasks. ImageNet-A, -R: seeds 1994, 1995. CUB-200: seeds 1993-1995. **Not test accuracy**; the router was trained on these images.

| method | setting | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| class mean | - | 62.26 | 76.83 | 87.34 |
| soft multi-prototype, plain | 2 rays, temperature 0.05 | 60.81 | 77.90 | 86.92 |
| soft multi-prototype, upgraded | 12 rays, shrinkage 10, count weights, temperature 0.01 | 62.54 | 78.74 | 87.93 |
| linear subspace, upgraded | 12 rays, shrinkage 10, centred penalty 0.03 | 62.49 | 78.90 | 87.75 |
| evidence-weighted SoftHull, present | 12 rays, penalty 1/12 | 61.68 | 78.95 | 88.15 |
| SoftHull, redesigned | 12 rays, shrinkage 5, centred penalty 0.03 | 62.27 | 78.94 | 87.97 |

Shrinkage k: ray = (n x ray + k x class mean) / (n + k), with n the ray's image count. Centred penalty: shrinks coefficients toward the image-count proportions instead of zero.

## What was tried

| round (development: ImageNet-A, -R, seed 1993) | settings | best SoftHull | best soft | best subspace |
|---|---|---|---|---|
| 1: discounted gain, chance correction, shrinkage | 821 | 71.73 | 71.63 | 71.72 |
| 2: centred penalty, blends with the soft score | 877 | 71.81 | 71.63 | 71.78 |

- Discounting the composition gain and the chance correction were never selected.
- Shrinkage toward the class mean helped every family. Blending with the soft score added nothing over the centred penalty.
- SoftHull had more settings to choose from than the soft method (600 against 180 in round 1), which favours SoftHull on development data.
- No test image was scored. The held-out check was used once.

## Preserved files

In [records/explore](records/explore): per-image results of every setting on development and held-out runs (`cv_*.npz`, `cv2_*.npz`; packed bits, names in `keys`), all development accuracies (`development_all_settings.csv`), round-1 picks, logs and the original `check_report.txt`.

`experiments/explore/picks.json` now holds the settings frozen for the check. It replaced the round-1 picks, which were rebuilt from the saved scores as `development_picks_round1.json` by `python -m experiments.explore.record`.
