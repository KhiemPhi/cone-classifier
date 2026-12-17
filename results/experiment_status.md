# Experiment status

Last updated: 2026-12-17 22:02 UTC. Updated by hand, so it may lag behind the runs. Results are in [phase_a1_analysis.md](phase_a1_analysis.md).

Legend: ✅ finished · 🔄 running · ⏳ queued

## Training and main comparison

Class mean vs cone, static vs transported, at `lam` 0.01 and 1.

| Dataset | Tasks | Seed 1993 | Seed 1994 | Seed 1995 |
|---|---|---|---|---|
| ImageNet-A | 100 | ✅ | ✅ | ✅ |
| ImageNet-R | 100 | ✅ | ✅ | ✅ |
| CUB-200 | 100 | ✅ | ✅ | ✅ |
| ImageNet-A | 50 | ✅ | ⏳ | ⏳ |
| ImageNet-R | 50 | 🔄 | ⏳ | ⏳ |
| CUB-200 | 50 | ⏳ | ⏳ | ⏳ |

## Follow-up controls (100 tasks)

| Experiment | Runs | Status |
|---|---|---|
| Cone setting search on training images, and tuning on the test set (exploratory) | ImageNet-A 1993 | ✅ |
| Class-size diagnosis | ImageNet-A and ImageNet-R 1993 | ✅ |
| Few rays, and fewer rays than other classes | ImageNet-R 1993 | ✅ |
| Equal ray counts | ImageNet-A and ImageNet-R, 3 seeds; CUB-200 1993 | ✅ |

## SoftHull attribution

Uses saved features. No encoder is retrained.

| Step (100 tasks) | ImageNet-A (93 / 94 / 95) | ImageNet-R (93 / 94 / 95) | CUB-200 (93 / 94 / 95) |
|---|---|---|---|
| Cross-validation of settings (seed 1993 only) | ✅ | ✅ | ✅ |
| Run audit, maps and scatters saved | ✅ / ⏳ / ⏳ | ✅ / ⏳ / ⏳ | ✅ / ⏳ / ⏳ |
| Matched geometries, vector vs scatter transport, ray count | ✅ / ⏳ / ⏳ | ✅ / ⏳ / ⏳ | ✅ / ⏳ / ⏳ |
| Penalty and ray duplication | ✅ / ⏳ / ⏳ | ✅ / ⏳ / ⏳ | 🔄 / ⏳ / ⏳ |
| Class-size interventions, 5 draws per seed | not planned | ✅ / ⏳ / ⏳ | not planned |

| Later steps | Status |
|---|---|
| Audit and geometries on the nine 50-task runs | ⏳ |
| Scoring latency (needs an idle GPU) | ⏳ |
| Final tables, figures and claims list | ⏳ |

## Experiment 2: oracle geometry recovery (100 tasks)

Old training images are re-encoded with the current router, for evaluation only.

| Dataset | Seed 1993 | Seed 1994 | Seed 1995 |
|---|---|---|---|
| ImageNet-A | ✅ | ⏳ | ⏳ |
| ImageNet-R | 🔄 | ⏳ | ⏳ |
| CUB-200 | ✅ | ⏳ | ⏳ |

## Expected finish (UTC, estimates)

| Work | Expected |
|---|---|
| Oracle geometry recovery | 2026-12-18, around 00:00 |
| 100-task attribution | 2026-12-18, around 00:30-01:00 |
| 50-task runs, their analysis, latency and final report | 2026-12-18, around 06:00-07:00 |
