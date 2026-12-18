# Exploration: can a modified SoftHull beat the soft multi-prototype?

2026-12-18, at the user's request, separate from Phase A3 (whose protocol, settings and verdicts are unchanged). Written before any score below was computed.

- **Development:** 5-fold CV on training images, seed 1993, 100 tasks, ImageNet-A and ImageNet-R. Anything may be tried here; every round is logged below.
- **Held-out check:** one frozen setting per family, chosen on development only, on CUB-200 (seed 1993) and on seeds 1994 and 1995 of all three datasets (new class orders and
  routers, same training images). **No test image is scored.** If the check fails, that is reported; later rounds must say how often the check was used.
- **Limits:** the router was trained on the CV images, and the check shares training images with development for ImageNet-A and -R. A success is a candidate, not a result for the paper;
  it would need a dataset never used here.
- **Fairness:** the soft multi-prototype and the subspace get ray shrinkage too; the soft method also gets count weights and a finer temperature grid.
- **Success:** higher than the best soft multi-prototype on all three datasets in the check, with class intervals excluding 0 on at least two. The subspace is reported beside it.

Design, d_ray and d_cone under the same evidence penalty (lam = 0, 1/12, 10/12):
score = d_ray - gamma * max(0, G - beta * b_c), G = d_ray - d_cone, b_c = mean G of class c on the stored rays of all other classes.
gamma in {0, .25, .5, .75, 1}, beta in {0, .5, 1, 2}; gamma = 1, beta = 0 is the present SoftHull.
Shrinkage, decided when the class arrives: ray_k <- n_k ray_k + kappa mean (unit whitened vectors), kappa in {0, 2, 5, 10, 20}.

## Log
**Round 1 (development only; held-out check not used).** Mean CV accuracy of ImageNet-A and -R: SoftHull now 71.23, upgraded SoftHull 71.73, upgraded soft 71.63, upgraded subspace 71.72.
Discount and chance correction were never selected; only shrinkage toward the mean helped, and it helped every family. A tie, so the check is kept for later.

**Round 2 (written before its scores).** Penalty centred on the count proportions instead of zero: lam * min_s sum_k (a_k - s w_k)^2 / w_k = lam * (sum a_k^2/w_k - (sum a_k)^2), a >= 0.
lam = 0 is the free cone; lam -> inf is the count-weighted mean of the rays. The subspace gets the same penalty without the sign constraint. Cone and subspace may each be blended with the
soft score on one shared grid, and the soft score with the class-mean score. lam in {.03, .1, .3, 1, 3}, kappa in {0, 5, 10}, tau in {.01, .03, .05, .1}, blend in {.25, .5, .75}.
A blend that contains the soft score beats it almost by construction on development data, so the blend is compared with the equally blended subspace too.
**Round 2 (development only).** Centred SoftHull 71.81, soft 71.63, subspace 71.78, subspace + soft 71.81, SoftHull + soft 71.81. Blending adds nothing. Everything has converged, so development stops.

**Held-out check, first use (frozen before any held-out score).** Primary: centred SoftHull (12 rays, kappa 5, lam 0.03) minus the best soft multi-prototype found (12 rays, kappa 10, count
weights, tau 0.01). Per dataset, paired per image, averaged over its held-out seeds (CUB-200: 1993-1995; ImageNet-A, -R: 1994-1995), class bootstrap. Pass rule as above: higher on all three datasets,
interval above 0 on at least two. Reported beside it: the best subspace (12 rays, kappa 10, centred, lam 0.03), the present evidence-weighted SoftHull, the plain soft method and the class mean.
**Result of the held-out check: FAILED.** Centred SoftHull minus the best soft multi-prototype: CUB-200 +0.04 [-0.06, +0.14], ImageNet-A -0.27 [-0.54, +0.00], ImageNet-R +0.20 [+0.08, +0.35].
Needed: higher on all three, interval above 0 on at least two.

| held-out CV accuracy (%) | class mean | soft, plain (2 rays) | soft, best | subspace, best | SoftHull now | SoftHull, centred |
|---|---|---|---|---|---|---|
| ImageNet-A (2 seeds) | 62.26 | 60.81 | 62.54 | 62.49 | 61.68 | 62.27 |
| ImageNet-R (2 seeds) | 76.83 | 77.90 | 78.74 | 78.90 | 78.95 | 78.94 |
| CUB-200 (3 seeds) | 87.34 | 86.92 | 87.93 | 87.75 | 88.15 | 87.97 |

Secondary, listed in advance as reported beside the primary: the *present* evidence-weighted SoftHull (12 rays) beats the plain soft method (no counts, no shrinkage; 2 rays chosen by CV) on all three:
+0.87 [+0.19, +1.57], +1.04 [+0.72, +1.38], +1.23 [+0.49, +2.09]. The lead disappears on ImageNet-A once the soft method gets counts and shrinkage toward the mean.

The held-out data have now been used once; another design checked on them would be weaker evidence. An execution note: the first launch hung on a stray `cat` before any scoring and was resumed unchanged.
