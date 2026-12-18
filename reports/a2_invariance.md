# A2 Phase 2: duplication invariance of the SoftHull penalty

Status: complete, 2026-12-18. Seed 1993 only; mathematical results do not need seeds. Code: `experiments/a2/engine.py`,
`experiments/a2/invariance.py`; raw results in `~/research/logs/phaseA2/invariance_*.json`.

## Setting

For a whitened unit query q, whitened unit rays g_1, ..., g_K of one class and coefficients a >= 0,

    f(a) = |q - sum_k a_k g_k|^2 + pen(a),    score = min_{a >= 0} f(a).

| name | pen(a) |
|---|---|
| none | 0 |
| l2 (released, `lam` 0.01) | `lam` sum a_k^2 |
| kl2 (ray-count scaled) | `lam` (K/12) sum a_k^2 |
| ew (evidence weighted) | `lam` sum a_k^2 / w_k, with w_k = n_k / n_c |
| l1 (diagnostic) | `lam` sum a_k |

n_k is the number of the class's training images that k-means assigned to ray k when the class arrived, n_c the class's image
count. The weights are strictly positive (k-means leaves no cluster empty; an empty one would be dropped and logged: none was) and
sum to one. They are attached to the ray when it is built and are not changed by transport, which moves only the ray vectors.

## Relation between the penalties

- With uniform weights w_k = 1/K, ew at `lam` is `lam` K sum a_k^2: l2 at K `lam`, and kl2 at 12 `lam`. So kl2 is the special case of
  ew in which every ray is credited with the same share of the class's images. Numerically the three agree exactly (difference 0 on
  synthetic problems, K = 1, 2, 4, 12).
- In general, ray k's penalty coefficient is `lam`/w_k = `lam` K / (K w_k): compared with kl2 at the matched scale it is multiplied by
  1/(K w_k), larger for rays supported by fewer images than average, smaller for well-supported rays. Because sum_k 1/w_k >= K^2
  (harmonic-mean inequality), ew penalises at least as strongly as the matched kl2 on average, with equality only for equal clusters.
- Read as a prior, the penalty is a Gaussian a_k ~ N(0, w_k / (2 `lam`)): a ray backed by more images may take a larger coefficient.

## Theorem: support-preserving duplication

Replace ray g_k (weight w_k) by m identical copies with weights w_k1, ..., w_km > 0, sum_j w_kj = w_k. The other rays and weights
are unchanged, so the class's weights still sum to one. Then under ew the score is unchanged, and the optimal coefficients of the
copies are a_kj = a_k w_kj / w_k.

Proof. The reconstruction depends on the copies only through A = sum_j a_kj >= 0. By Cauchy-Schwarz,

    A^2 = (sum_j (a_kj / sqrt(w_kj)) sqrt(w_kj))^2 <= (sum_j a_kj^2 / w_kj)(sum_j w_kj) = w_k sum_j a_kj^2 / w_kj,

so the copies' penalty is at least `lam` A^2 / w_k, the original penalty of a single coefficient A. Hence every feasible point of
the new problem has an objective at least that of a feasible point of the original problem, and the split a_kj = A w_kj / w_k attains
equality. The minima are equal. Equality in Cauchy-Schwarz holds only when a_kj / w_kj is the same for all j, which fixes the split.
Several rays can be duplicated at once by applying the argument to each. []

The same argument applied to the other penalties:

| penalty | duplication of every ray, equal split | of every ray, any split | of some rays | any generator set with the same cone |
|---|---|---|---|---|
| none | invariant | invariant | invariant | invariant (the score depends only on the cone) |
| l1 | invariant (the copies' sum is A) | invariant | invariant | not invariant |
| l2 | not invariant: m copies divide the cost of that direction by m | not invariant | not invariant | not invariant |
| kl2 | invariant: K becomes mK and the best split divides by m | invariant (kl2 ignores weights) | not invariant: K changes for every ray, only some directions get cheaper | not invariant |
| ew | invariant | invariant | invariant | **not invariant** |

**What is not claimed.** ew is invariant to duplication that preserves support. It is not invariant to the choice of generators of a
cone: adding a ray inside the cone (for example the normalised sum of two rays) and giving it some of their support changes the
cost of reaching that direction, and so the score. Nor is it invariant when the copies are not identical (the score then changes
continuously with the perturbation) or when the support of a direction changes (which is intended: that is the evidence).


## Numerical verification

### Synthetic cones, NNLS reference (exact active set, float64)

40 cones of 6 rays in 64 dimensions, Dirichlet weights, 100 queries. Largest absolute change of the score over all queries and cones:

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 |
|---|---|---|---|---|---|---|---|
| none (reference) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| every ray x2, equal split | 0 | 1e-3 | 3e-2 | 4e-16 | 4e-16 | 4e-16 | 4e-16 |
| every ray x4, equal split | 0 | 1e-3 | 5e-2 | 4e-16 | 4e-16 | 7e-16 | 4e-16 |
| every ray x8, equal split | 0 | 2e-3 | 7e-2 | 7e-16 | 7e-16 | 7e-16 | 7e-16 |
| every ray x4, unequal split | 0 | 1e-3 | 5e-2 | 4e-16 | 4e-16 | 7e-16 | 7e-16 |
| half of the rays x2, equal split | 0 | 1e-3 | 3e-2 | 4e-4 | 1e-2 | 4e-16 | 4e-16 |
| half of the rays x4, equal split | 0 | 1e-3 | 5e-2 | 1e-3 | 3e-2 | 4e-16 | 4e-16 |
| half of the rays x8, equal split | 0 | 2e-3 | 7e-2 | 3e-3 | 6e-2 | 7e-16 | 7e-16 |
| half of the rays x4, unequal split | 0 | 1e-3 | 5e-2 | 1e-3 | 3e-2 | 4e-16 | 4e-16 |
| every ray of half the classes x4 (A1) | 0 | 1e-3 | 5e-2 | 4e-16 | 4e-16 | 7e-16 | 4e-16 |
| every ray x2, copies perturbed 1e-6 | 2e-7 | 1e-3 | 3e-2 | 9e-8 | 7e-8 | 9e-8 | 7e-8 |
| every ray x2, copies perturbed 1e-3 | 2e-4 | 9e-4 | 3e-2 | 1e-4 | 7e-5 | 1e-4 | 7e-5 |
| every ray x2, copies perturbed 1e-2 | 2e-3 | 2e-3 | 3e-2 | 1e-3 | 7e-4 | 1e-3 | 7e-4 |
| half of the rays x2, each copy keeps the full count | 0 | 1e-3 | 3e-2 | 4e-4 | 1e-2 | 4e-3 | 1e-2 |
| same rays, uniform weights | 0 | 0 | 0 | 0 | 0 | 9e-3 | 4e-2 |

Largest change for ew under the nine support-preserving conditions: 7e-16 (rounding level).


### ImageNet-R, real memories (seed 1993, final session, 12 rays, transported; 6000 test images)

Scores: 300 test queries against all 200 classes, iterative solver to a KKT residual of 1e-10 (objective error far below 1e-12). Predictions: all test images, exact pruned argmin at 1e-9. Largest absolute score change:

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| every ray x2, equal split | 5e-14 | 3e-3 | 7e-2 | 7e-16 | 4e-16 | 7e-16 | 7e-16 | 7e-16 | 7e-16 |
| every ray x4, equal split | 5e-14 | 4e-3 | 1e-1 | 4e-16 | 6e-16 | 7e-16 | 4e-16 | 4e-16 | 7e-16 |
| every ray x8, equal split | 5e-14 | 5e-3 | 2e-1 | 7e-16 | 7e-16 | 7e-16 | 7e-16 | 7e-16 | 7e-16 |
| every ray x4, unequal split | 5e-14 | 4e-3 | 1e-1 | 4e-16 | 6e-16 | 7e-16 | 4e-16 | 4e-16 | 7e-16 |
| half of the rays x2, equal split | 3e-10 | 3e-3 | 7e-2 | 3e-3 | 3e-2 | 2e-15 | 1e-15 | 2e-15 | 2e-15 |
| half of the rays x4, equal split | 5e-10 | 4e-3 | 1e-1 | 7e-3 | 6e-2 | 7e-16 | 4e-16 | 7e-16 | 4e-16 |
| half of the rays x8, equal split | 6e-10 | 5e-3 | 2e-1 | 2e-2 | 9e-2 | 7e-16 | 4e-16 | 7e-16 | 7e-16 |
| half of the rays x4, unequal split | 4e-10 | 4e-3 | 1e-1 | 8e-3 | 7e-2 | 7e-16 | 4e-16 | 7e-16 | 4e-16 |
| every ray of half the classes x4 (A1) | 3e-15 | 4e-3 | 1e-1 | 4e-16 | 4e-16 | 7e-16 | 4e-16 | 4e-16 | 7e-16 |
| every ray x2, copies perturbed 1e-6 | 1e-7 | 3e-3 | 7e-2 | 5e-8 | 3e-8 | 6e-8 | 3e-8 | 1e-7 | 1e-7 |
| every ray x2, copies perturbed 1e-3 | 1e-4 | 3e-3 | 7e-2 | 6e-5 | 3e-5 | 6e-5 | 3e-5 | 1e-4 | 1e-4 |
| every ray x2, copies perturbed 1e-2 | 1e-3 | 3e-3 | 7e-2 | 6e-4 | 3e-4 | 6e-4 | 3e-4 | 1e-3 | 9e-4 |
| half of the rays x2, each copy keeps the full count | 3e-10 | 3e-3 | 7e-2 | 3e-3 | 3e-2 | 4e-3 | 3e-2 | 2e-15 | 2e-15 |
| same rays, uniform weights | 0 | 0 | 0 | 0 | 0 | 5e-3 | 5e-2 | 0 | 0 |

Test predictions changed (%):

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, equal split | 0.00 | 0.03 | 1.87 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x4, equal split | 0.00 | 0.07 | 3.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x8, equal split | 0.00 | 0.10 | 4.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x4, unequal split | 0.00 | 0.07 | 3.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x2, equal split | 0.00 | 0.10 | 2.80 | 0.12 | 3.07 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x4, equal split | 0.00 | 0.13 | 5.00 | 0.35 | 5.73 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x8, equal split | 0.00 | 0.17 | 6.43 | 0.63 | 7.73 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x4, unequal split | 0.00 | 0.13 | 4.82 | 0.27 | 5.53 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray of half the classes x4 (A1) | 0.00 | 0.27 | 9.18 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, copies perturbed 1e-6 | 0.00 | 0.03 | 1.87 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, copies perturbed 1e-3 | 0.00 | 0.03 | 1.88 | 0.02 | 0.00 | 0.00 | 0.00 | 0.02 | 0.00 |
| every ray x2, copies perturbed 1e-2 | 0.08 | 0.07 | 1.87 | 0.02 | 0.05 | 0.02 | 0.07 | 0.03 | 0.10 |
| half of the rays x2, each copy keeps the full count | 0.00 | 0.10 | 2.80 | 0.12 | 3.07 | 0.20 | 3.42 | 0.00 | 0.00 |
| same rays, uniform weights | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.23 | 3.38 | 0.00 | 0.00 |

Change in accuracy on the altered classes (points):

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, equal split | +0.00 | +0.02 | -0.07 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x4, equal split | +0.00 | +0.03 | -0.13 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x8, equal split | +0.00 | +0.03 | -0.27 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x4, unequal split | +0.00 | +0.03 | -0.13 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x2, equal split | +0.00 | +0.00 | +0.20 | -0.03 | +0.10 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x4, equal split | +0.00 | -0.02 | -0.07 | +0.03 | -0.13 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x8, equal split | +0.00 | -0.02 | -0.42 | +0.07 | -0.73 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x4, unequal split | +0.00 | +0.05 | -0.07 | +0.12 | -0.10 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray of half the classes x4 (A1) | +0.00 | +0.21 | +3.40 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-6 | +0.00 | +0.02 | -0.07 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-3 | +0.00 | +0.02 | -0.05 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-2 | +0.03 | +0.03 | -0.03 | +0.00 | +0.00 | -0.02 | -0.03 | +0.00 | -0.03 |
| half of the rays x2, each copy keeps the full count | +0.00 | +0.00 | +0.20 | -0.03 | +0.10 | -0.07 | -0.10 | +0.00 | +0.00 |
| same rays, uniform weights | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | -0.05 | -0.47 | +0.00 | +0.00 |

Exact check: NNLS reference (stacked least squares, float64) on 10 queries against all classes; largest absolute score change (l1 not applicable):

| condition | none | l2 0.01 | kl2 0.01 | ew 0.01/12 | ew 1/12 |
|---|---|---|---|---|---|
| none (reference) | 0 | 0 | 0 | 0 | 0 |
| every ray x2, equal split | 4e-16 | 2e-3 | 4e-16 | 4e-16 | 4e-16 |
| every ray x4, equal split | 4e-16 | 4e-3 | 7e-16 | 4e-16 | 4e-16 |
| every ray x8, equal split | 2e-16 | 4e-3 | 4e-16 | 4e-16 | 4e-16 |
| every ray x4, unequal split | 4e-16 | 4e-3 | 7e-16 | 4e-16 | 4e-16 |
| half of the rays x2, equal split | 4e-16 | 2e-3 | 1e-3 | 4e-16 | 4e-16 |
| half of the rays x4, equal split | 4e-16 | 4e-3 | 4e-3 | 4e-16 | 4e-16 |
| half of the rays x8, equal split | 4e-16 | 4e-3 | 7e-3 | 4e-16 | 4e-16 |
| half of the rays x4, unequal split | 4e-16 | 2e-3 | 7e-3 | 7e-16 | 7e-16 |
| every ray of half the classes x4 (A1) | 4e-16 | 4e-3 | 4e-16 | 4e-16 | 4e-16 |
| every ray x2, copies perturbed 1e-6 | 8e-8 | 2e-3 | 4e-8 | 4e-8 | 2e-8 |
| every ray x2, copies perturbed 1e-3 | 7e-5 | 3e-3 | 4e-5 | 4e-5 | 2e-5 |
| every ray x2, copies perturbed 1e-2 | 7e-4 | 3e-3 | 4e-4 | 4e-4 | 2e-4 |
| half of the rays x2, each copy keeps the full count | 4e-16 | 2e-3 | 1e-3 | 1e-3 | 2e-2 |
| same rays, uniform weights | 0 | 0 | 0 | 2e-3 | 3e-2 |

Iterative solver: with a penalty, no problem reached the cap of 20,000 iterations. Without a penalty and with l1 (not strongly convex) some did: worst residual 2e-8 without perturbation, 6e-6 with it. This is why the iterative 'none' column shows changes up to about 1e-9 where the exact check shows rounding only.


### ImageNet-A, real memories (seed 1993, final session, 12 rays, transported; 1519 test images)

Scores: 300 test queries against all 200 classes, iterative solver to a KKT residual of 1e-10 (objective error far below 1e-12). Predictions: all test images, exact pruned argmin at 1e-9. Largest absolute score change:

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| every ray x2, equal split | 7e-15 | 2e-3 | 7e-2 | 4e-16 | 3e-16 | 4e-16 | 4e-16 | 4e-16 | 4e-16 |
| every ray x4, equal split | 7e-15 | 4e-3 | 1e-1 | 4e-16 | 3e-16 | 4e-16 | 3e-16 | 4e-16 | 4e-16 |
| every ray x8, equal split | 7e-15 | 4e-3 | 2e-1 | 4e-16 | 4e-16 | 7e-16 | 4e-16 | 6e-16 | 4e-16 |
| every ray x4, unequal split | 7e-15 | 4e-3 | 1e-1 | 4e-16 | 3e-16 | 4e-16 | 3e-16 | 4e-16 | 4e-16 |
| half of the rays x2, equal split | 3e-10 | 2e-3 | 6e-2 | 2e-3 | 3e-2 | 2e-15 | 7e-16 | 2e-15 | 1e-15 |
| half of the rays x4, equal split | 7e-10 | 4e-3 | 1e-1 | 7e-3 | 7e-2 | 4e-16 | 3e-16 | 4e-16 | 4e-16 |
| half of the rays x8, equal split | 9e-10 | 4e-3 | 2e-1 | 1e-2 | 1e-1 | 7e-16 | 3e-16 | 4e-16 | 4e-16 |
| half of the rays x4, unequal split | 5e-10 | 3e-3 | 1e-1 | 7e-3 | 9e-2 | 4e-16 | 3e-16 | 4e-16 | 7e-16 |
| every ray of half the classes x4 (A1) | 7e-15 | 3e-3 | 9e-2 | 4e-16 | 3e-16 | 4e-16 | 3e-16 | 4e-16 | 4e-16 |
| every ray x2, copies perturbed 1e-6 | 1e-7 | 2e-3 | 7e-2 | 6e-8 | 3e-8 | 6e-8 | 3e-8 | 1e-7 | 1e-7 |
| every ray x2, copies perturbed 1e-3 | 1e-4 | 2e-3 | 7e-2 | 6e-5 | 3e-5 | 6e-5 | 3e-5 | 1e-4 | 1e-4 |
| every ray x2, copies perturbed 1e-2 | 1e-3 | 3e-3 | 7e-2 | 7e-4 | 3e-4 | 7e-4 | 3e-4 | 1e-3 | 1e-3 |
| half of the rays x2, each copy keeps the full count | 3e-10 | 2e-3 | 6e-2 | 2e-3 | 3e-2 | 2e-3 | 3e-2 | 2e-15 | 1e-15 |
| same rays, uniform weights | 0 | 0 | 0 | 0 | 0 | 4e-3 | 5e-2 | 0 | 0 |

Test predictions changed (%):

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, equal split | 0.00 | 0.07 | 3.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x4, equal split | 0.00 | 0.20 | 6.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x8, equal split | 0.00 | 0.20 | 7.64 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x4, unequal split | 0.00 | 0.20 | 6.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x2, equal split | 0.00 | 0.07 | 5.33 | 0.00 | 5.33 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x4, equal split | 0.00 | 0.13 | 8.03 | 0.26 | 9.81 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x8, equal split | 0.00 | 0.20 | 10.07 | 1.12 | 13.89 | 0.00 | 0.00 | 0.00 | 0.00 |
| half of the rays x4, unequal split | 0.00 | 0.26 | 7.77 | 0.46 | 9.68 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray of half the classes x4 (A1) | 0.00 | 0.33 | 15.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, copies perturbed 1e-6 | 0.00 | 0.07 | 3.95 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| every ray x2, copies perturbed 1e-3 | 0.07 | 0.07 | 3.95 | 0.00 | 0.07 | 0.00 | 0.07 | 0.00 | 0.07 |
| every ray x2, copies perturbed 1e-2 | 0.13 | 0.13 | 4.02 | 0.20 | 0.20 | 0.00 | 0.13 | 0.00 | 0.20 |
| half of the rays x2, each copy keeps the full count | 0.00 | 0.07 | 5.33 | 0.00 | 5.33 | 0.13 | 5.07 | 0.00 | 0.00 |
| same rays, uniform weights | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.26 | 6.12 | 0.00 | 0.00 |

Change in accuracy on the altered classes (points):

| condition | none | l2 0.01 | l2 1 | kl2 0.01 | kl2 1 | ew 0.01/12 | ew 1/12 | l1 0.01 | l1 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| none (reference) | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, equal split | +0.00 | +0.00 | -0.33 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x4, equal split | +0.00 | +0.07 | -0.99 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x8, equal split | +0.00 | +0.07 | -1.32 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x4, unequal split | +0.00 | +0.07 | -0.99 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x2, equal split | +0.00 | +0.00 | -0.46 | +0.00 | -0.26 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x4, equal split | +0.00 | +0.00 | -0.33 | +0.00 | -0.66 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x8, equal split | +0.00 | +0.00 | -0.72 | +0.13 | -1.38 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x4, unequal split | +0.00 | +0.20 | -1.18 | +0.20 | -1.45 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray of half the classes x4 (A1) | +0.00 | +0.24 | +2.26 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-6 | +0.00 | +0.00 | -0.33 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-3 | +0.00 | +0.00 | -0.33 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| every ray x2, copies perturbed 1e-2 | +0.00 | +0.07 | -0.26 | +0.07 | -0.07 | +0.00 | +0.00 | +0.00 | +0.00 |
| half of the rays x2, each copy keeps the full count | +0.00 | +0.00 | -0.46 | +0.00 | -0.26 | +0.07 | +0.33 | +0.00 | +0.00 |
| same rays, uniform weights | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | -0.07 | +0.59 | +0.00 | +0.00 |

Exact check: NNLS reference (stacked least squares, float64) on 10 queries against all classes; largest absolute score change (l1 not applicable):

| condition | none | l2 0.01 | kl2 0.01 | ew 0.01/12 | ew 1/12 |
|---|---|---|---|---|---|
| none (reference) | 0 | 0 | 0 | 0 | 0 |
| every ray x2, equal split | 4e-16 | 9e-4 | 7e-16 | 7e-16 | 4e-16 |
| every ray x4, equal split | 4e-16 | 1e-3 | 4e-16 | 4e-16 | 7e-16 |
| every ray x8, equal split | 2e-16 | 2e-3 | 7e-16 | 4e-16 | 4e-16 |
| every ray x4, unequal split | 4e-16 | 1e-3 | 4e-16 | 4e-16 | 7e-16 |
| half of the rays x2, equal split | 4e-16 | 5e-4 | 9e-4 | 4e-16 | 4e-16 |
| half of the rays x4, equal split | 4e-16 | 7e-4 | 3e-3 | 4e-16 | 4e-16 |
| half of the rays x8, equal split | 4e-16 | 9e-4 | 5e-3 | 4e-16 | 4e-16 |
| half of the rays x4, unequal split | 4e-16 | 1e-3 | 2e-3 | 4e-16 | 7e-16 |
| every ray of half the classes x4 (A1) | 4e-16 | 1e-3 | 4e-16 | 4e-16 | 4e-16 |
| every ray x2, copies perturbed 1e-6 | 5e-8 | 9e-4 | 3e-8 | 3e-8 | 2e-8 |
| every ray x2, copies perturbed 1e-3 | 5e-5 | 1e-3 | 3e-5 | 3e-5 | 2e-5 |
| every ray x2, copies perturbed 1e-2 | 5e-4 | 1e-3 | 3e-4 | 3e-4 | 2e-4 |
| half of the rays x2, each copy keeps the full count | 4e-16 | 5e-4 | 9e-4 | 1e-3 | 2e-2 |
| same rays, uniform weights | 0 | 0 | 0 | 2e-3 | 2e-2 |

Iterative solver: with a penalty, no problem reached the cap of 20,000 iterations. Without a penalty and with l1 (not strongly convex) some did: worst residual 3e-7 without perturbation, 7e-6 with it. This is why the iterative 'none' column shows changes up to about 1e-9 where the exact check shows rounding only.


## Reading

- The theorem holds numerically: under every support-preserving duplication the ew score changes by no more than rounding, on
  synthetic cones and on real memories, and no test prediction changes. The same holds for no penalty and for l1, as expected.
- kl2 is invariant only when every ray of a class is duplicated, which is the case A1 tested (and why A1 found exactly zero change).
  Duplicating some rays changes kl2 scores by the same order as l2.
- The released l2 penalty at `lam` 0.01 changes scores by about 1e-3 under duplication but flips few predictions; at `lam` 1 the effect is
  large, as in A1.
- Perturbing the copies changes every penalty's score, roughly in proportion to the perturbation; and changing the support of a
  direction changes ew (by design) and kl2 (because K changes), but not the unpenalised score.
- A first version of the NNLS reference factorised P; with duplicated rays (P singular, more rays than the 8 dimensions the rays
  span) it was off by up to 5e-5 and suggested, wrongly, that the unpenalised score changes. It was replaced by the stacked
  least-squares form, which uses G directly; all reference numbers in A2 come from the corrected version.
- These are properties of the scoring rule, not of accuracy. Whether ew classifies better is a separate, empirical question (Phase 5).
