# Phase A3.0: audit of existing evidence

2026-12-18. Written before any new computation. Protocol: [PROTOCOL.md](../experiments/a3_matched/PROTOCOL.md).

## Coverage matrix

Every cell is 3 datasets (ImageNet-A, ImageNet-R, CUB-200) x seeds 1993, 1994, 1995. "Saved" = predictions at 20, 40, 60, 80 and 100 % of the tasks for every test image.

| evidence | 100 tasks, 2 rays | 100 tasks, 12 rays | 50 tasks, 2 rays | 50 tasks, 12 rays |
|---|---|---|---|---|
| class mean (one vector) | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| nearest ray | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| soft multi-prototype, 5 temperatures | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| linear subspace, affine, convex, 4 penalties each | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| original SoftHull and tuned uniform penalty | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| evidence-weighted SoftHull (1/12 only) | saved 9/9 | saved 9/9 | saved 9/9 | saved 9/9 |
| training-only CV for every rule | seed 1993: all three datasets, except evidence weights (not CUB-200) | same | none | none |
| per-query distances and coefficients | **missing** | **missing** (only class-average counts of active rays; margins for three arms) | **missing** | **missing** |
| composition gain | **missing** | **missing** | **missing** | **missing** |
| features to compute them | cached | cached | **deleted 2026-12-18**, re-creatable | **deleted**, re-creatable |

## Answers

1. **Completed matched comparisons:** all eight scoring rules at both ray counts and both horizons. No rescoring is needed for Phase A3.1.
2. **Coverage:** complete, 18 of 18 runs.
3. **Identical generators, metric, transport?** Yes. A1 and A2 share six settings; their predictions are identical on every image of all 18 runs and five
   sessions (0 differences).
4. **Fairly tuned?** Not entirely, for three reasons. All are fixed here from saved CV, without test data.
   - A1 used temperature 0.03 for the soft multi-prototype at 12 rays (chosen with CUB-200 in the average). On the two datasets where every rule has CV scores, 0.1 is
     better (69.98 against 69.27).
   - A2 preferred larger values within 0.1 points, and used 0.1 at two rays, where CV slightly prefers 0.03.
   - A2's matched soft multi-prototype took its temperature from a different ray rule. A2 already reported this.
5. **Raw data:** predictions yes; CV predictions yes; features at 100 tasks yes; per-query scores and coefficients no.
6. **Selected on test data?** The two-ray configuration was first noticed on test results (A1), and "two evidence-weighted rays" was singled out after A2's test results.
   Both stay *exploratory*. The evidence-weight penalty 1/12 came from training CV. The released penalty 0.01 predates this study.
7. **Untouched split?** None. All three test sets were inspected repeatedly in A1 and A2. The training-image CV shares its images with router training.

## Missing pieces and plan

| missing | action | estimate |
|---|---|---|
| fair per-configuration settings | from saved CV, done | none |
| composition gain, coefficients, margins at 100 tasks | compute from cached features | 0.4 GPU h |
| bin edges from held-out training images | 5-fold CV, seed 1993 | 0.4 GPU h |
| the same at 50 tasks | re-encode from checkpoints (inference only), last | 1.0 GPU h |

## Artifacts deleted on 2026-12-18 to free disk

- 50-task feature caches (3.4 GB), with the user's approval. All 450 checkpoints behind them were loaded successfully first.
- 32 `final_memory.pt` files of A1 (about 2.1 GB): stored class vectors that no script reads; predictions and results next to them were kept.
- Four development stimulus files of the stopped Phase A3 plan.

No checkpoint or dataset was deleted.

## Started under the previous request and stopped

A two-task smoke test of a 20-task ImageNet-A run and the start of one CIFAR-100 run. They hold no usable result and are not used. No other encoder training was
started.
