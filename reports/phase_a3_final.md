# Phase A3: matched geometry and compositional attribution, final report

2026-12-18. Protocol: [PROTOCOL.md](../experiments/a3_matched/PROTOCOL.md). Audit: [phase_a3_audit.md](phase_a3_audit.md). All tables: [a3_tables.md](tables/a3_tables.md), [a3_posthoc.md](tables/a3_posthoc.md).

Differences are in points of last accuracy, averaged over three seeds, with 95% intervals from resampling classes. **"Supported"** for a single difference means all three seeds agree in sign and the interval excludes 0.

## 1. Executive summary

**Question:** does conic composition have a distinct advantage over alternative geometric representations when memory, generators, features and transport are controlled?

**Answer: no distinct advantage is shown.** Combining a class's rays is better than picking the nearest one. But a linear subspace, which also combines rays, comes close on the same rays, and it does as well or better on most of the images where composition should help most.

| hypothesis | 100 tasks (primary) | 50 tasks (replication) |
|---|---|---|
| H1: SoftHull beats nearest ray | **Supported** (10 of 12 cells positive, 0 negative) | Partially supported (7, 0) |
| H2: SoftHull beats the soft multi-prototype where composition helps reconstruction most | **Supported** (8, 0), not specific to the cone | Supported (8, 0) |
| H3: the cone beats the linear subspace | **Partially supported** (3, 0), ImageNet-R only | Partially supported (1, 0) |
| H4: the advantage over the soft multi-prototype grows with class size | **Contradicted** (0, 7) | Contradicted (0, 4) |

- SoftHull does **not** consistently outperform soft multi-prototypes or subspaces. Against the strongest alternative tuned on its own dataset, it is better in 1 of 12 cells at 100 tasks and 0 of 12 at 50, and worse in none (section 7).
- Nothing here is independent confirmation: all three test sets had already informed the method's development.

## 2. Existing evidence reused

- Saved test predictions of Phases A1 and A2 for all eight scoring rules, 3 datasets x 3 seeds x {50, 100} tasks x {2, up to 12} rays. No method was rescored for the main comparison.
- Saved training-image cross-validation (seed 1993) for choosing settings.
- The Phase A2 experiment that rebuilt ImageNet-R memories from fewer images per class.
- Saved router checkpoints, transport statistics and 100-task features.

## 3. New experiments actually executed

| job | runs | wall time |
|---|---|---|
| composition gain, coefficients and margins at 100 tasks; gain-bin edges from held-out training images | 9 runs + 3 edge jobs | 0.14 h |
| the same at 50 tasks, after re-encoding deleted features from saved checkpoints (inference only) | 9 runs | 0.81 h |
| **total** | | **about 0.95 h of the 6 h budget** |

Hardware: one NVIDIA L4, 4 CPU cores, 15 GB RAM. The last 50-task runs shared the GPU with a separate exploration (section 16), so their times are slightly inflated.

Not counted above: under two earlier requests that were stopped, development of an artificial-stimulus test (about 0.7 h between first and last log) and a smoke test of a few minutes. The smoke test trained a router for two tasks. None of it is used here. No encoder or adapter was trained for this phase.

## 4. Matched configuration verification

- **Same rays, metric and transport:** the six settings shared by A1 and A2 give identical predictions on every image, for all 18 runs and five sessions.
- **New computation agrees with the saved results:** 0 differing final-session predictions in all 18 runs.
- **Solver:** composition gain is never below -5e-15; an independent solver agrees to 1e-9.
- **Settings:** one per method and ray count, chosen by training-image CV on ImageNet-A and ImageNet-R, the same rule for all methods. No test data. Frozen in `frozen_settings.json`, hash 06d52a05d408.

| rays | soft temperature | subspace penalty | affine, convex penalty | evidence weight | original SoftHull |
|---|---|---|---|---|---|
| 2 | 0.03 | 0.1 | none | 1/12 | 0.01 (never tuned) |
| 12 | 0.1 | 1 | none | 1/12 | 0.01 (never tuned) |

**Stored vectors (200 classes):** class mean 0.61 MB, two rays 1.23 MB, 12 rays 7.37 MB. The shared metric (2.36 MB) and encoder (about 345 MB) are the same for all, so going from 12 rays to two does *not* shrink total model memory sixfold.

## 5. Main results

Last accuracy (%), mean of three seeds. SDs, five-session averages, class-balanced accuracy and forgetting are in [a3_tables.md](tables/a3_tables.md).

| dataset | tasks | rays | class mean | nearest | soft | subspace | affine | convex | original SoftHull | evidence-weighted SoftHull |
|---|---|---|---|---|---|---|---|---|---|---|
| ImageNet-A | 100 | 2 | 61.40 | 60.32 | 60.98 | 61.33 | 57.85 | 57.85 | 61.27 | 61.55 |
| | | 12 | 61.40 | 56.70 | 59.73 | 61.20 | 58.70 | 55.65 | 59.56 | 61.64 |
| ImageNet-R | 100 | 2 | 76.94 | 77.88 | 78.06 | 78.12 | 77.17 | 77.16 | 78.19 | 78.31 |
| | | 12 | 76.94 | 77.89 | 78.67 | 78.86 | 77.85 | 74.87 | 78.55 | 79.22 |
| CUB-200 | 100 | 2 | 87.35 | 87.76 | 87.74 | 87.35 | 87.77 | 87.76 | 87.98 | 87.97 |
| | | 12 | 87.35 | 87.12 | 85.34 | 87.22 | 88.27 | 88.03 | 88.51 | 88.11 |
| ImageNet-A | 50 | 2 | 62.43 | 61.42 | 61.53 | 62.17 | 60.35 | 60.35 | 62.15 | 62.63 |
| | | 12 | 62.43 | 59.07 | 61.27 | 62.61 | 61.31 | 59.23 | 61.97 | 62.54 |
| ImageNet-R | 50 | 2 | 77.98 | 78.77 | 78.93 | 78.93 | 78.04 | 78.04 | 78.86 | 78.98 |
| | | 12 | 77.98 | 78.46 | 79.40 | 79.49 | 78.67 | 76.19 | 79.18 | 79.54 |
| CUB-200 | 50 | 2 | 85.95 | 86.01 | 85.88 | 85.78 | 86.09 | 86.12 | 86.37 | 86.53 |
| | | 12 | 85.95 | 85.74 | 83.98 | 86.13 | 86.57 | 86.92 | 87.09 | 86.71 |

These are single-router class-memory readouts, not the full released pipeline, whose reported 50-task accuracies are higher (62.92 / 80.19 / 90.52 in the README). With two rays, "original SoftHull" means the original rule on two rays; two-ray configurations are **exploratory**, because two rays was first chosen on test results.

**Key differences, 100 tasks, 12 rays** (bold = supported):

| | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| evidence-weighted - soft | **+1.91 [+0.59, +3.38]** | +0.55 [-0.04, +1.17] | **+2.77 [+1.34, +4.33]**, see section 7 |
| evidence-weighted - subspace | +0.44 [-0.13, +1.03] | **+0.36 [+0.14, +0.59]** | **+0.89 [+0.14, +1.71]**, see section 7 |
| evidence-weighted - class mean | +0.24 [-1.05, +1.53] | **+2.28 [+1.75, +2.81]** | **+0.76 [+0.35, +1.24]** |
| original - soft | -0.18 [-1.82, +1.58] | -0.12 [-0.71, +0.51] | **+3.17 [+1.60, +4.83]**, see section 7 |
| original - tuned subspace | **-1.65 [-2.49, -0.80]** | -0.31 [-0.63, +0.01] | **+1.29 [+0.45, +2.18]**, see section 7 |
| original - class mean | **-1.84 [-3.44, -0.28]** | **+1.61 [+0.91, +2.31]** | **+1.16 [+0.23, +2.14]** |

These differences are not corrected for multiple comparisons; the hypothesis cells in section 9 are.

## 6. Compositional attribution results

Composition gain is how much closer a test image is to the true class's cone than to its nearest single ray. It conditions on the true class, so this section is **diagnostic, not causal**, and better reconstruction alone is not evidence of better classification.

**A. Composition strata** ([figure](figures/a3_composition_k12_t100.png)). Where gain is high, SoftHull leads the soft multi-prototype: by +1.4 to +6.2 points in the top bin at 100 tasks. Where gain is low with two rays it usually trails: evidence-weighted SoftHull by 2.0 on ImageNet-A, 0.7 on ImageNet-R and 1.3 on CUB-200.

**This pattern is not specific to the cone** (post-hoc control a). In the same top bin the class mean and the subspace also lead the soft multi-prototype, usually by more. On ImageNet-A with two rays: class mean +7.66, subspace +6.02, original SoftHull +4.75, evidence-weighted +4.63. With two rays, SoftHull is below the class mean there on all three datasets. Its lead over the subspace tends to *shrink* as gain rises. The likely reading: high-gain images lie between a class's rays, near its centre, where any rule that averages does well.

**B. Active generators.** With two rays, the original rule uses one ray for 36-52% of images and both for the rest; evidence weights use both for 73-81%. With 12 rays, most images use several rays (68-95%). Accuracy differences between these groups show no consistent pattern in favour of the cone.

**C. Errors and margins.** Against the soft multi-prototype, images only SoftHull gets right have a higher gain, and on ImageNet-A and -R a gain above that of rival classes. Where only the soft method is right, the gain of a wrong class usually exceeds that of the true one: composition helped the wrong class. Against the subspace the pattern reverses: images only the subspace gets right usually have the *higher* gain.

**D. Statistical support.** SoftHull's lead over the soft multi-prototype is largest for *small* classes. With 12 rays, the large-minus-small difference is -9.18 (original) and -5.20 (evidence-weighted) on ImageNet-A, and about -4.8 on ImageNet-R. Against the *class mean* the direction is the opposite: in the ImageNet-R subsampling experiment the lead of evidence-weighted SoftHull (12 rays) grows from +0.11 with at most 20 images per class to +2.28 with all of them.

## 7. Statistical uncertainty

- **Seeds:** three, so t intervals over seeds are wide and often include 0 where class intervals do not. Both are in the tables.
- **Cells are not independent:** they share test images and classes.
- **H2 is at its threshold:** 8 positive cells is the minimum for "Supported".
- **The soft baseline depends on its temperature** (post-hoc control b). On ImageNet-A with two rays, CV scores 0.03 and 0.1 almost equally (70.353 against 70.351 averaged over two datasets). Using 0.1 turns the original rule's top-bin lead from +4.75 into -0.47.
- **The CUB-200 lead over the soft multi-prototype is inflated.** The shared temperature was chosen without CUB-200. With one chosen on CUB-200's own training images, the 12-ray lead at 100 tasks falls from +3.17 to +0.48 (original) and from +2.77 to +0.08 (evidence-weighted), neither supported.
- **The same problem affects the subspace on CUB-200.** Tuned on CUB-200's own training images, it rises from 87.22 to 88.58 with 12 rays, and SoftHull's lead turns from +1.29 to -0.07 (original) and from +0.89 to -0.47 (evidence-weighted).

**Paired comparison with the strongest matched alternative** ([all tables](tables/a3_paired_strongest.md); post hoc). Every rival is tuned on its own dataset's training CV, and the strongest is the one with the highest CV accuracy at the same ray count, not the highest test accuracy. SoftHull keeps its registered settings. 100 tasks:

| dataset | rays | strongest alternative | evidence-weighted minus it | Holm p | original minus it | Holm p |
|---|---|---|---|---|---|---|
| ImageNet-A | 2 | class mean | +0.15 [-0.62, +0.96] | 1.00 | -0.13 [-1.11, +0.84] | 1.00 |
| ImageNet-A | 12 | class mean | +0.24 [-1.05, +1.53] | 1.00 | -1.84 [-3.44, -0.28] | 0.27 |
| ImageNet-R | 2 | linear subspace | +0.19 [-0.04, +0.41] | 1.00 | +0.07 [-0.09, +0.23] | 1.00 |
| ImageNet-R | 12 | linear subspace | **+0.36 [+0.14, +0.59]** | 0.024 | -0.31 [-0.63, +0.01] | 0.53 |
| CUB-200 | 2 | linear subspace | +0.13 [-0.44, +0.72] | 1.00 | +0.14 [-0.07, +0.37] | 1.00 |
| CUB-200 | 12 | linear subspace | -0.47 [-1.06, +0.14] | 1.00 | -0.07 [-0.32, +0.16] | 1.00 |

Only ImageNet-R with 12 rays is positive after correction, its t interval over seeds includes 0 ([-0.21, +0.92]), and it does not recur at 50 tasks (+0.04). "Not different" is not proof of equality: several intervals allow differences of about a point.

- Controls (a) and (b) and this comparison were added after the 100-task results were seen, and change no verdict.

## 8. Failure cases

- **The original rule with 12 rays on ImageNet-A** loses to the class mean (-1.84) and to the tuned subspace (-1.65). Evidence weights remove both deficits, but do not turn them into a lead.
- **Images near one ray:** composition gives rival classes more freedom and SoftHull loses to the soft multi-prototype.
- **High-gain images with two rays:** SoftHull loses to the class mean.
- **Convex hull with 12 rays** does poorly on ImageNet-A and -R, so more freedom or more rays is not better in itself.

[a3_examples.png](figures/a3_examples.png) shows 12 test images ([details](tables/a3_examples.json)), drawn at random within each disagreement group and not selected by hand. They illustrate the groups and prove nothing on their own.

## 9. Hypothesis decisions

Rules were fixed before any gain was computed: *supported* needs at least 8 of 12 positive cells and no negative one; *contradicted* needs at least 4 negative and more negative than positive. H1 and H3 re-analyse comparisons whose accuracies were already known.

- **H1, Supported.** +0.3 to +4.9 points in the ten positive cells. The two CUB-200 cells with two rays are not significant. At 50 tasks, 7 of 12: all six 12-ray cells but only one two-ray cell.
- **H2, Supported as registered.** It must not be read as a distinct conic advantage: the class mean and the subspace show the same effect (section 6), and it depends on the temperature (section 7).
- **H3, Partially supported.** Three cells, all ImageNet-R: +0.42, +0.56 and +0.36. No negative cell. At 50 tasks one cell (+0.49).
- **H4, Contradicted.** The advantage over the soft multi-prototype is larger for small classes.

## 10. Claims suitable for the ICML manuscript

1. On identical transported rays, conic scoring beats nearest-ray scoring at 100 tasks in 10 of 12 comparisons.
2. Evidence weighting repairs most of the original rule's loss on ImageNet-A, where classes are small, and improves ImageNet-R.
3. Evidence-weighted SoftHull beats a single class mean on ImageNet-R and CUB-200 and ties it on ImageNet-A.
4. On ImageNet-R, its lead over the class mean grows with the number of images per class.
5. The non-negativity constraint costs nothing measurable against the linear subspace and helps slightly on ImageNet-R.
6. Two rays per class need about a sixth of the stored class vectors of 12 (exploratory; not a sixfold saving in total memory).

## 11. Claims that are not supported

1. That conic composition has a distinct advantage over other ways of combining rays.
2. That SoftHull consistently beats soft multi-prototypes or linear subspaces.
3. That gains on high-composition images are caused by the cone.
4. That the advantage over soft multi-prototypes grows with class size.
5. A general long-horizon advantage: from 50 to 100 tasks, evidence-weighted SoftHull (12 rays) gains on the class mean and the subspace on ImageNet-R only (exploratory comparison).
6. Independent confirmation of any of this.

## 12. Proposed Results paragraph for the manuscript

> **What does conic composition contribute?** We compare eight scoring rules on identical transported rays, with settings chosen by cross-validation on training images. Over 100 tasks, conic scoring improves on nearest-ray scoring in 10 of 12 comparisons (three datasets, two memory sizes, two SoftHull variants). It does not consistently outperform the strongest matched alternative. When each alternative is tuned on the training images of its own dataset, evidence-weighted SoftHull with up to 12 rays differs from the strongest one by +0.24 points on ImageNet-A (class mean), +0.36 on ImageNet-R and -0.47 on CUB-200 (both linear subspace); only the ImageNet-R difference survives correction, and it does not recur over 50 tasks. SoftHull gains most over the soft multi-prototype on images that a combination of rays reconstructs much better than any single ray, but a linear subspace and a class mean show the same pattern. We therefore attribute the benefit to combining class evidence, not to the conic constraint specifically. These test sets also informed the method's development, so the comparison is diagnostic rather than confirmatory.

## 13. Proposed figure caption

For `reports/figures/a3_composition_k12_t100.pdf`:

> **Combining rays helps on images that need it, but not only for cones.** Up to 12 rays per class, 100 tasks, three seeds. (A) Accuracy by composition gain, the reduction in squared distance to the true class when its rays are combined instead of using the nearest one; mean of three datasets, with bin edges set on held-out training images. (B) SoftHull minus the soft multi-prototype and minus the linear subspace in the same bins. (C) Evidence-weighted SoftHull minus the soft multi-prototype by class size. Bars are 95% intervals from resampling classes. The gain uses the true label, so the analysis is diagnostic.

## 14. Remaining limitations

- No untouched test set. The CV images were also used to train the router.
- CV covers one seed, and the settings were reused for 50 tasks.
- One backbone family (ViT-B/16, rank-8 LoRA), three datasets of 200 classes, three seeds.
- The soft multi-prototype does not use image counts, while evidence-weighted SoftHull does. Part of the latter's lead may come from that information, not the geometry.
- Gain bins depend on the true label, and coefficients are not unique when rays are correlated.
- CUB-200 classes have similar sizes, so it says little about H4.

## 15. Reproduction instructions

From the repository root, with the cached features and checkpoints under `~/research`. `select.py` and `run.sh` need the Phase A1 and A2 outputs.

```bash
PY=~/venvs/cone-a1/bin/python
$PY -m experiments.a3_matched.select          # frozen_settings.json, training CV only
nohup experiments/a3_matched/run.sh &         # bin edges, 100 tasks, then 50 tasks (about 1 h)
export OMP_NUM_THREADS=2
$PY -m experiments.a3_matched.analysis        # tables, verdicts, per-query predictions
$PY -m experiments.a3_matched.posthoc         # controls (a) and (b)
$PY -m experiments.a3_matched.paired          # strongest own-tuned alternative
$PY -m experiments.a3_matched.figures         # figures, PDF and PNG
```

- **Per-query data:** `~/research/logs/phaseA3m/`: `q_*.npz` (distances, coefficients, gains), `pred_*.npz` (predictions), `edges_*.npz`, logs. Not in the repository.
- **Machine-readable results:** `reports/tables/a3_hypotheses.json`, `a3_effects_per_seed.csv`, `a3_examples.json`.
- **Datasets:** ImageNet-A, ImageNet-R, CUB-200, 200 classes each, with the splits of `utils/data_manager.py`.
- **Checkpoints:** `~/research/checkpoints/phaseA1/{imageneta,imagenetr,cub200}_t{50,100}/{1993,1994,1995}/`.
- **Software:** PyTorch 2.8.0 (CUDA 12.8), timm 1.0.29, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2. Base commit `fd59b67`.

## 16. Final experiment status

- **Phase A3 is complete:** 18 of 18 runs at both horizons, no failures, about 0.95 of 6 GPU hours.
- **Artifacts are preserved.** The 50-task features were deleted again after use and can be rebuilt from the checkpoints. The original SoftHull code and earlier reports are unchanged.
- **Published:** reports, tables, figures, code and exploration records are in the repository. Per-query A3 files (section 15), features and checkpoints are not.
- **Separate exploration:** after these results, the user asked for a modified SoftHull, as an exception to this brief's stopping rule. It used training images only and changes no verdict here. **The redesign failed its prespecified comparison with an upgraded soft multi-prototype.** Full record: [explore_upgraded_competitors.md](explore_upgraded_competitors.md).
