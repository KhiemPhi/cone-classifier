# Phase A2, evidence-adaptive SoftHull: protocol

Written 2026-12-18, before any A2 configuration was evaluated on any split. Changes after this date are listed at the end, with
the reason and whether any result had been seen.

The original SoftHull (`utils/cones.py`, `experiments/a1/core.py`; K = 12, l2, `lam` 0.01) is the frozen reference. A2 code lives in
`experiments/a2/` and writes to `~/research/logs/phaseA2/`; nothing in A1 is modified or overwritten.

## 0. What is available (audit, 2026-12-18)

| Item | Where | Status |
|---|---|---|
| Features of each task's training images under the previous and current router, test features of seen classes | `cache/phaseA1/<ds>_t<T>/<seed>/task_###.pt` | all 18 runs, complete |
| Ridge transport factors, final scatters and metrics | `cache/.../transport.pt` | all 18 runs |
| Router checkpoint after every task (allows evaluation-only re-encoding) | `checkpoints/phaseA1/...` | all 18 runs |
| Training images under the final router (for training-only CV) | `train_under_100.pt` | seed 1993, 100 tasks, all 3 datasets |
| k-means assignments and cluster populations | not stored | rebuilt exactly: `core.rays` is deterministic (seeded KMeans on CPU); A1's oracle experiment rebuilt every arrival ray from its labels with cosine 1.0 |
| Test predictions of all A1 configurations | `logs/phaseA1/attribution/*.npz` | all runs |

Every experiment below runs from these caches. No encoder is retrained. The only GPU work is scoring, re-clustering and the
end-to-end latency benchmark (which runs the saved router on synthetic inputs).

## 1. Hypotheses

- H1 (invariance). With evidence weights w_k = n_k / n_c, the score is exactly unchanged when a generator is split into identical
  copies whose weights sum to its weight. Ordinary l2 is not; ray-count-scaled l2 (`kl2`, `lam` K/12) is only for uniform duplication of
  every generator. Tested to numerical precision, not statistically.
- H2 (exact solver). For K <= 2 a closed-form active-set solver gives the same scores and predictions as the iterative solver and
  removes most of the scoring time.
- H3 (bias). Evidence weighting reduces the dependence of accuracy on how a class is written down (duplication, ray count) without
  lowering accuracy relative to the released SoftHull.
- H4 (adaptive complexity). Choosing the ray count per class from the evidence improves the accuracy-memory trade-off over a fixed
  ray count, in particular on small classes (ImageNet-A, ImageNet-R scarcity intervention).
- H5 (competitiveness). At equal stored vectors and comparable compute, SoftHull variants are not worse than soft multi-means and
  linear subspaces. A1 found no supported difference, so this is treated as open.
- H6 (transport). The share of the static-to-oracle gap recovered by transport is not reduced by adaptation or evidence weighting.

## 2. Arms

1 transported class mean; 2 two-ray hard multi-mean (nearest ray); 3 two-ray soft multi-mean; 4 two-ray SoftHull (l2);
5 original 12-ray SoftHull (l2, `lam` 0.01, the reference); 6 count-normalised SoftHull (`kl2`); 7 evidence-weighted SoftHull (`ew`, K 12);
8 sample-adaptive SoftHull (policy B); 9 geometry-adaptive SoftHull (policy C); 10 evidence-adaptive SoftHull (policy B or C with `ew`);
11 soft multi-mean and 12 linear subspace with the same stored vectors per class as the best adaptive arm.
Policy D (budget-constrained allocation) is compared with a uniform allocation of the same total.

Penalties, all on a >= 0 with whitened unit query and rays: none; l2 `lam` |a|^2; kl2 `lam` (K/12) |a|^2; ew `lam` sum a_k^2 / w_k;
l1 `lam` sum a_k (diagnostic only). With uniform weights, ew at `lam` equals l2 at K `lam` and kl2 at 12 `lam`.

## 3. Hyperparameter selection

- Only training images. 5-fold stratified CV of seed 1993, 100 tasks, final router, as in A1 (`train_under_100.pt`), with the same
  folds (rng 0). Selection data: ImageNet-A and ImageNet-R. CUB-200 is not used for any A2 choice.
- Selection score: mean CV accuracy over the two datasets. Ties within 0.1 points go to the smaller memory, then the larger `lam`.
- Fixed grids (no others will be searched):
  `lam` (l2, kl2) {0.01, 0.1, 1}; `lam` (ew) {0.01/12, 0.1/12, 1/12, 10/12} (the first three equal kl2 under uniform weights);
  tau (soft) {0.01, 0.03, 0.1, 0.3}; policy B m in {5, 10, 20, 40}, K_max 12; policy C gamma in {0, 0.5, 1, 2} on a 1/n_c scale, K in
  {1, 2, 4, 8, 12}; policy D budgets of 2, 4 and 6 stored vectors per class on average.
- Policy C and D need validation data at class arrival. They use only the arriving class's training images (inner 2-fold split) and
  the memories already stored for earlier classes, never future tasks or historical images. Classes with fewer than 20 images use the
  shared rule of policy B with the selected m. Ray counts are frozen once the class is built.
- Development screening: the selected configurations are also scored on seed 1993's test sets. These numbers are labelled
  development and cannot change the selection.

## 4. Evaluation

- Frozen configurations are then run on seeds 1994 and 1995 (ImageNet-A, ImageNet-R) and on CUB-200 (3 seeds); the two strongest are
  run at 50 tasks. All A1 test sets have been inspected before, so these runs are replication, not independent confirmation.
  Configurations first chosen on test data in A1 (the 2-ray setting) remain exploratory.
- Metrics: last accuracy, average over the five sessions (20 % steps), macro class accuracy, accuracy on the smallest third of
  classes, prediction frequency per class, margins, rays per class, images per ray, active coefficients, storage, latency.

## 5. Statistics

- Unit of replication is the seed (class order and training). Reported separately: per-seed values with the seed mean ± SD and a
  t interval over seeds; 95 % class-cluster bootstrap interval of the seed average (classes resampled, 2000 draws); 95 % test-image
  bootstrap interval.
- Claim rule as in A1: SUPPORTED if all seeds agree in sign and the class-cluster interval excludes 0. In addition, the primary family
  (section 7) is corrected with Holm's method over class-cluster bootstrap p-values (two-sided, percentile method); a primary claim
  needs both. Secondary results are reported uncorrected and called exploratory.
- Non-inferiority (H3, H5) uses a margin of 0.5 points: the lower class-cluster bound of (new minus reference) must be above -0.5.
- Results are classed as supported, inconclusive (neither the claim nor its opposite meets the rule) or rejected (the opposite
  direction meets the rule, or non-inferiority fails with the upper bound below -0.5).

## 6. Compute budget (estimates, NVIDIA L4)

- Phases 1-3 (solver, invariance, exact solver, latency): about 1 GPU hour.
- Training-only CV for the grids above, two datasets: about 2 GPU hours.
- Replays of 9 runs at 100 tasks with the frozen arms: about 3 GPU hours; scarcity intervention (3 seeds x 5 draws): about 1.5;
  oracle for the two strongest arms (re-encoding reused from A1 code): about 2.5; 50-task runs for two arms: about 2.
- Disk: under 1 GB (predictions int16, compressed). 3.6 GB is free.

## 7. Primary family and success criteria

Primary contrasts (last accuracy, 100 tasks, three datasets each where applicable):
P1 ew SoftHull vs reference (non-inferiority); P2 best adaptive SoftHull vs reference; P3 best adaptive SoftHull vs class mean;
P4 best adaptive SoftHull vs budget-matched soft multi-mean; P5 vs budget-matched subspace; P6 duplication effect under ew vs l2 at the
selected `lam`; P7 ImageNet-R at ImageNet-A class sizes, best adaptive minus class mean.

The design is called successful if: duplication invariance holds to 1e-9 in float64 (H1); the exact solver matches the reference
predictions on all real queries in float64 and is at least 10 times faster than the iterative solver at K = 2 (H2); the best adaptive
arm is non-inferior to the reference on ImageNet-R and CUB-200 and not worse than the class mean on ImageNet-A (P2, P3); it uses no
more than half the reference's stored vectors.

## Changes

2026-12-18, after Phases 1-3 and the go-ahead for Phases 4-9, before any adaptive policy, CV or frozen run. Already seen: the
interim results, including the exploratory uniform-versus-evidence comparison on seed-1993 test data (no consistent sign). The
points below fill in what sections 2-4 left open; no grid is widened.

- Policy C/D loss. Each class of the arriving task is split in two halves (seeded). Candidate rays are built from one half with the
  metric at arrival and scored on the other, both ways. Loss = 1/2 [mean over held-out images of the class of
  softplus((d_own - d_rival)/T)] + 1/2 [mean over held-out images of the other classes of the same task of
  softplus((d_their_own - d_candidate)/T)]. d_rival is the smallest distance to the memories the arm has stored for earlier classes
  (transported) and to the half-built policy-B memories of the other classes of the task. The second term is needed because adding rays
  can only lower d_own, so own-class images alone would nearly always favour more rays. T = 0.03, fixed (the soft multi-mean
  temperature A1 selected), not searched. Policy C minimises loss + gamma K / n_c; ties go to fewer rays; K is at most n_c / 2.
- Policy D is online: after each task the arm may have stored at most (budget x classes seen) vectors. The arriving task's
  classes get the ray counts that minimise the summed loss within what is left. Unused budget carries over. Classes under 20 images take
  the policy B count. The uniform comparison uses K = 2, 4, 6 for every class.
- Selection has two stages on the same folds. Stage 1: penalties, tau and policy B. Stage 2: policies C and D for l2 and ew, each at the
  `lam` and m that stage 1 selected for that penalty with policy B. "Best adaptive arm" = highest CV score among arms 8-10.
- Arms 11 and 12 store exactly the rays of the best adaptive arm (same count per class); only the scoring differs. tau and the
  subspace penalty (none, or l2 {0.01, 0.1, 1}) are selected in CV on the policy B memories.
- Solver tolerance for accuracy runs is 1e-7, as in A1.
- Scarcity intervention: ImageNet-R, conditions and draws of `experiments/a1/classsize.py`; policies decide from the subsampled images.
- Rare modes: each test image is assigned to the nearest of its true class's 12 full-data rays (final session); it is a rare-mode
  image if that ray belongs to the class's least-populated rays that together hold at most a third of its training images.
- 50-task runs score all frozen arms, not only the two strongest, because every comparison needs its counterpart on the same run. Decided
  before stage 2 of CV finished and before any frozen test run. Which arms count as primary does not change.
- P6 copies the rays of every second class four times, final session, and compares accuracy with and without the copies.
- 14:31, 50-task runs of CUB-200 seed 1994, ImageNet-A seed 1995 and ImageNet-R seed 1995 stopped at start-up with GPU out of memory while
  the last scarcity job shared the card. They wrote no output and are rerun with the same frozen settings.
- Post-hoc, after seeing the 100-task test results: the matched soft multi-mean used tau 0.01, which CV chose with m = 40, but on the selected
  arm's rays (m = 10) CV prefers 0.03 (70.23 against 69.57). `sensitivity.py` adds that baseline and l2 SoftHull on the same rays. The
  frozen arms and the primary family are unchanged; this comparison is exploratory and is to be shown next to P4.
