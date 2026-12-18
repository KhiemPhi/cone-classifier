# Phase A2, evidence-adaptive SoftHull: final overview

Status: 2026-12-18, all phases complete. Nothing in A1 or the manuscript's main method was modified.

**Result.** Evidence weights make SoftHull provably invariant to duplicated rays and improve accuracy over the released method on ImageNet-A and
ImageNet-R. They do not improve CUB-200, and they do not fix the small-class weakness. Most of the gain comes from the weights, not from
adapting the ray count. **The design does not meet all of its preregistered success criteria.**

Detailed reports: [invariance](a2_invariance.md), [exact solver](a2_exact_solver.md), [adaptive complexity](a2_adaptive_complexity.md),
[statistical efficiency](a2_statistical_efficiency.md), [Pareto analysis](a2_pareto_analysis.md). Protocol with all later changes:
[PROTOCOL.md](../experiments/a2/PROTOCOL.md). Tables: [a2_tables.md](tables/a2_tables.md), [a2_analysis.md](tables/a2_analysis.md),
[a2_sensitivity.md](tables/a2_sensitivity.md); per-seed values: [a2_effects_per_seed.csv](tables/a2_effects_per_seed.csv). Predictions with config
hash 0ce01ad18a0f: `~/research/logs/phaseA2/results/`.

## Main results (100 tasks, last accuracy, mean of three seeds)

Selected by training-image CV: evidence weights (`lam` 1/12), one ray per 10 images, at most 12.

| | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| selected arm | 61.47 | 79.33 | 88.04 |
| released SoftHull | 59.56 | 78.55 | 88.51 |
| class mean | 61.40 | 76.94 | 87.35 |
| selected minus released | **+1.91 [+0.82, +2.98]** | **+0.78 [+0.39, +1.17]** | -0.47 [-1.12, +0.22] |
| selected minus class mean | +0.07 [-1.10, +1.16] | **+2.39 [+1.88, +2.89]** | **+0.69 [+0.28, +1.20]** |
| vectors per class (released) | 2.7 (10.9) | 9.4 (12) | 4.2 (12) |

Bold: same sign in all seeds, 95 % class-cluster interval excludes 0, and Holm-corrected p < 0.05 over the 19 primary contrasts.

## Success criteria set in advance

| criterion | outcome |
|---|---|
| duplication invariance to 1e-9 | met (7e-16; 0 predictions changed in all nine 100-task runs) |
| exact solver matches and is at least 10 times faster at K = 2 | met (0 differing predictions; 12-31 times) |
| selected arm non-inferior to the released method on ImageNet-R and CUB-200 (margin 0.5) | **partly**: met on ImageNet-R; inconclusive on CUB-200 (lower bound -1.12) |
| not worse than the class mean on ImageNet-A | **not shown**: +0.07, but the interval reaches -1.10 |
| at most half the released method's vectors | **not met** on ImageNet-R (79 %); met on ImageNet-A (25 %) and CUB-200 (35 %) |

## Answers to the seven questions

1. **Does adaptive complexity improve the accuracy-memory trade-off?** Partly. The sample-size rule uses fewer vectors than 12 rays with no
   measurable loss, but two fixed evidence-weighted rays do as well on ImageNet-A and CUB-200. Choosing ray counts by validation loss
   or by a fixed budget did not help.
2. **Does evidence weighting reduce generator-dependent bias?** Yes for duplicated rays: zero predictions change, against about 2 % under l2 at its
   selected strength. Those l2 changes had no accuracy effect that survives correction. The dependence on class size remains.
3. **Invariance without losing discrimination?** On ImageNet-A and ImageNet-R, yes (+2.08 and +0.67 with 12 rays, non-inferior after Holm). On
   CUB-200 it is inconclusive (-0.40 [-1.05, +0.31]). Rare modes within a class lose accuracy.
4. **Can an exact two-ray solver remove most of the overhead?** Yes. It is still about twice as slow as a two-vector multi-mean.
5. **Competitive with soft multi-means and subspaces?** At equal memory, yes: ahead on ImageNet-A and ImageNet-R, inconclusive on CUB-200; the lead over
   soft multi-means shrinks with a fairer temperature. At equal compute, not for the selected arm, which is about 23 times slower than
   the soft multi-mean at batch 512.
6. **Are the transport benefits preserved?** Mostly. Transport helps the selected arm by 1.12 points on ImageNet-R and 1.33 on CUB-200; on
   ImageNet-A its gain (+0.50 [-0.10, +1.14]) is inconclusive. Compared with the released method the benefit is not measurably different on
   ImageNet-A and ImageNet-R, and 0.44 points smaller on CUB-200 (uncorrected).
7. **Where does the design fail?** Small classes (0.92 points below the class mean at ImageNet-A's class sizes), rare modes, CUB-200, memory when classes are
   large, and latency: many different ray counts make it slower than the released method from batch 32 up.

## Supported, inconclusive, rejected

- **Supported (after correction):** invariance and exact solver (numerical); selected arm above the released method on ImageNet-A and ImageNet-R; above the
  class mean on ImageNet-R and CUB-200; above the frozen soft multi-mean on ImageNet-A and ImageNet-R; above the subspace on ImageNet-A.
- **Inconclusive:** any difference from the released method on CUB-200; from the class mean on ImageNet-A; from soft multi-means and subspaces on CUB-200;
  from the subspace on ImageNet-R (not after correction).
- **Rejected:** that the design removes the small-class weakness. Not supported anywhere: a benefit of policy D over uniform allocation.

## Recommendation

Do not replace the manuscript's main method yet. The most promising candidate is simpler than the proposed design: **evidence weights with two
rays and the exact solver** (one sixth of the vectors, 21-25 times faster scoring, +2.00 on ImageNet-A, inconclusive on the other two). It was
singled out after seeing test results, so it needs a test on a dataset not used in A1 or A2.

## Limits

- All test sets were already inspected in A1, so these runs are replication, not independent confirmation. Three seeds share the same test images.
- Secondary, scarcity, oracle, rare-mode and 50-task results are uncorrected and exploratory.
- Not measured for the new arms: ray alignment and reconstruction residual against the oracle, and session averages under scarcity.

## Phase 0: audit

- Every A2 experiment can run from the A1 caches without retraining: per-task features of all 18 runs, transport factors, scatters
  and metrics, router checkpoints after every task (for evaluation-only re-encoding), and training features under the final router
  for training-only CV (seed 1993, 100 tasks, three datasets).
- Cluster assignments were not stored, but they are reproducible exactly: `experiments/a2/engine.rays_w` repeats the A1 clustering
  with the same seeds and returns rays identical to A1's (difference 0) together with the cluster populations. No cluster is empty.
- Selection is restricted to training-image CV on ImageNet-A and ImageNet-R (seed 1993); CUB-200 is not used for any A2 choice. All
  test sets were inspected in A1, so later seeds are replication, not independent confirmation.

## Phase 1: evidence-weighted SoftHull

- Penalty `lam` sum_k a_k^2 / w_k with w_k = n_k / n_c (strictly positive, sum to one), implemented as a diagonal term of the quadratic.
  Weights are attached to each ray at construction and are not transported; after 100 tasks every class still has one weight per ray.
- Scale: with uniform weights, ew at `lam` equals l2 at K `lam` and the ray-count-scaled penalty (kl2) at 12 `lam`; numerically the three
  agree exactly. In general ew multiplies kl2's coefficient for ray k by 1/(K w_k): rays with less support than average are
  penalised more.
- Solvers checked against an NNLS reference (stacked least squares, float64): iterative solver within 5e-16 in objective and 2e-9 in
  coefficients on 200 synthetic problems with every penalty and K = 1-12.

## Phase 2: duplication invariance

- Proved: if a ray is split into identical copies whose weights sum to its weight, the ew score is unchanged, and the copies take
  coefficients proportional to their weights.
- Verified on synthetic cones and on real 12-ray memories (ImageNet-A and ImageNet-R, seed 1993): over nine support-preserving
  duplications (all rays or half of them, x2/x4/x8, equal or unequal splits, whole classes), the ew score changes by at most 7e-16
  (exact NNLS check) and no test prediction changes. Unpenalised and l1 scores are also unchanged, as theory says.
- The released l2 penalty changes under every duplication (up to 0.33 % of ImageNet-A predictions at `lam` 0.01, 15 % at `lam` 1). kl2 is
  invariant only when every ray of a class is duplicated; duplicating some rays changes up to 1.1 % of predictions at `lam` 0.01
  and 14 % at `lam` 1.
- Not claimed: invariance to different generator sets of the same cone, to perturbed copies, or to changes of support (ew changes
  there, by design).

## Phase 3: exact one- and two-ray solver

- Closed-form active-set solver, numerically stabilised (float64 precomputation, interior value from a precomputed factor so nearly
  collinear rays do not cancel). On every test image against every class of ImageNet-A, ImageNet-R and CUB-200 (seed 1993, final
  session), K = 1 and 2, eight penalty settings: scores within 5e-15 of the iterative solver and of NNLS; zero differing predictions
  against the iterative solver, NNLS and A1's saved predictions; float32 within 2e-6 of float64 with zero differing predictions.
  Identical, opposite and nearly collinear rays (down to 1e-8 rad) agree with the analytic answer to 1e-15.
- Latency (NVIDIA L4, 200 classes, ImageNet-R). Scoring time from a 768-d feature to a label:

| method | batch 1 (ms) | batch 512 (ms) | stored vectors (MB) |
|---|---|---|---|
| class mean, float32 | 0.26 | 0.30 | 0.62 |
| soft multi-mean K2, float32 | 0.40 | 0.40 | 1.23 |
| subspace K2, float32 | 0.37 | 0.37 | 1.23 |
| SoftHull K2 exact (l2 or ew), float32 | 0.85 | 0.88 | 1.23 |
| SoftHull K2 exact, float64 | 0.85 | 3.86 | 1.23 |
| SoftHull K2 iterative, float64, pruned argmin | 9.94 | 26.3 | 1.23 |
| SoftHull K12 iterative (released), pruned argmin | 51.2 | 130.0 | 7.38 |

  The exact solver is 12-31 times faster than the iterative two-ray solver and 60-150 times faster than the released 12-ray scorer;
  it is still about twice as slow as a two-vector soft multi-mean or subspace at small batches (fixed kernel overhead). The encoder
  (ViT-B/16, float32) takes 9.2 ms at batch 1 and 2.7 s at batch 512, so from batch 32 up every closed-form scorer takes under 0.6 % of
  end-to-end time; the released iterative scorer takes 85 % at batch 1 and 4.5 % at batch 512 (pruned argmin).

## Problems found and fixed

- The first NNLS reference factorised P and was inaccurate (up to 5e-5) when rays were duplicated and P singular. It was replaced and all checks
  rerun.
- Without a penalty or with l1 the iterative solver sometimes reaches its 20,000-iteration cap (worst residual 3e-7, or 7e-6 with near-duplicate rays).
  No 100-task, 50-task or scarcity accuracy run reached the cap.
- Three 50-task runs stopped at start-up with GPU out of memory, probably because of a large job on the same card. They had written nothing and were rerun
  with the same frozen settings.
- The frozen soft multi-mean baseline had a temperature chosen for a different ray rule. A fairer version was added after seeing test results and is
  reported beside the primary one.

## Compute and reproduction

The adaptive phases took about 3 hours of summed job time on the L4, against an estimate of 11, plus the latency benchmark. Logs and
results use 247 MB. Scripts, in order: `experiments/a2/cv.sh`, `frozen.sh`, `finish.sh`, then `python -m experiments.a2.analysis`.
