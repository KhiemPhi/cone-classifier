# Phase A3 (matched geometry and compositional attribution): protocol

Registered 2026-12-18, before any composition gain, coefficient or bin was computed. It replaces the earlier Phase A3 plan (`experiments/a3/`,
`reports/a3_interim.md`), which was stopped after development; no evaluation from that plan is used here.

**Already known when this was written.** The test accuracies of nearly every method below were seen in A1 and A2, on the same test images. In
particular: SoftHull beats nearest ray, is not distinguishable from the soft multi-prototype in A1's setting, and beats the subspace only on ImageNet-R.
H1 and H3 are therefore re-analyses with fairer tuning, not predictions. The composition analysis (H2) is new, but uses the same test images. **No
untouched evaluation set exists, so nothing here is independent confirmation.** Two rays was first chosen on test data (A1) and stays *exploratory*.

## 1. Matched comparison (no new scoring)

- Saved predictions: A1 `geometry_*.npz` (all rules except evidence weights), A2 `main_*.npz` (evidence weights). 3 datasets x 3 seeds x {100, 50} tasks, 2 rays
  and up to 12 rays. The audit shows both phases used identical generators, metric and transport (0 differing predictions on six shared settings).
- Every rule gets the unit-length whitened query and unit-length whitened rays of one class; all seen classes are scored.
- Settings: `select.py`, training-image CV only, one setting per method and ray configuration, same rule for all; `frozen_settings.json`, hash 06d52a05d408.
  Grid sizes: nearest 1, soft 5, subspace / affine / convex / uniform-penalty SoftHull 4 each, evidence weights 4.
- "Original SoftHull" is always l2 0.01 and is never tuned. With two rays this is the original *rule* on two rays, not the released 12-ray method. SoftHull with a tuned
  uniform penalty is a supplementary row that separates tuning from evidence weights.
- CV limits, stated with the results: one seed (1993), final router of the 100-task run (reused for 50 tasks), and that router was trained on these images.

## 2. Composition gain

Final session. x = unit whitened query, r_k = unit whitened transported rays of the true class, same metric for both, no penalty:
d_ray^2 = 1 - max(0, max_k cos)^2; d_cone^2 from nonnegative least squares; G = d_ray^2 - d_cone^2. Checked: G >= -1e-6, and agreement with an independent
solver on a random sample.

- **Bins:** five per dataset and ray configuration. Edges are the quintiles of G on held-out *training* images (5-fold CV, seed 1993, 100 tasks), applied unchanged to
  the test images of all seeds and both horizons. Duplicate edges (G = 0) are merged.
- **Selection effect.** G uses the true class, so a high G favours the cone of the true class by construction. Rival classes gain too. We therefore also report
  G_rival = min over other classes of d_ray^2 minus min over other classes of d_cone^2. Exactly: cone margin - ray margin = G - G_rival. Composition helps a
  decision only if G > G_rival.
- **Coefficients** (active: > 1e-6) for the predicted class under each SoftHull rule, and for the true class without penalty. With p = a / sum(a), K_eff = 1/sum p^2. Groups:
  zero (all a = 0); single (max p >= 0.9); two (exactly two p >= 0.1, max p < 0.9); distributed (the rest). Rays have unit length in the metric, so coefficients
  share a scale; correlated rays still make them non-unique in practice.
- **Margins** (smallest other distance minus true distance) are only compared after dividing by the method's own standard deviation within the run.
- **Class size:** small / medium / large = terciles of the training count within a dataset. Fixed ray count = classes with exactly 12 rays.
- **Examples:** drawn at random (numpy seed 0) within each disagreement group; none is hand-picked.

## 3. Statistics

Paired differences in points, per seed, then averaged. Reported: value per seed, SD, t interval over 3 seeds (variation over seeds), class-cluster bootstrap
(2000 draws, classes resampled jointly over seeds) and test-image bootstrap (variation over observations).
A **cell** is *positive* (*negative*) if all three seeds have that sign, the class-cluster interval excludes 0, and Holm-corrected p < 0.05 within its hypothesis. The t
interval is reported beside it; with three seeds it is wide, and whether it also excludes 0 is stated. Cells share images and are not independent.

## 4. Hypotheses (100 tasks; 50 tasks is replication)

Each has 12 cells: 3 datasets x {2, 12 rays} x {original, evidence-weighted SoftHull}.

| | cell |
|---|---|
| H1 | SoftHull minus nearest ray, last accuracy |
| H2 | in the top gain bin, SoftHull minus tuned soft multi-prototype > 0 **and** (top bin minus bottom bin of that difference) > 0; p = the larger of the two |
| H3 | original SoftHull minus subspace with the *same* penalty (only the sign constraint differs); evidence-weighted SoftHull minus the tuned subspace |
| H4 | SoftHull minus tuned soft multi-prototype: large-class tercile minus small-class tercile |

- **Supported:** at least 8 of 12 cells positive and none negative. **Contradicted:** at least 4 negative and more negative than positive.
- **Partially supported:** otherwise, at least one positive and more positive than negative. **Inconclusive:** everything else.
- For H2 a cell is negative if the top-bin difference is negative by the cell rule.
- H4 also cites the existing ImageNet-R subsampling experiment, the only interventional evidence. CUB-200 classes have 32-55 images, so it can say little about H4.
- Overall accuracy differences against the soft multi-prototype and the subspace are stated next to H2 and H3 whatever their sign.

## 5. Execution and budget

| job | GPU h (estimate) |
|---|---|
| gains, coefficients, margins: 9 runs at 100 tasks | 0.4 |
| bin edges: 5 folds x 3 datasets | 0.4 |
| 50-task extension: the feature caches were deleted on 2026-12-18 and are re-encoded from saved checkpoints (inference only), then 9 runs | 1.0 |

Limit 6 h. No encoder or LoRA training. The 50-task extension starts only after the 100-task jobs are complete. Each job must reproduce the saved final-session
predictions; more than 0.1 % differing predictions stops that run. Stop after the report.

## Changes

1. 2026-12-18, **after** the 100-task results were seen. Settings, bins, cells and verdicts are unchanged. `posthoc.py` adds two controls, labelled post hoc everywhere:
   (a) the H2 test applied to the class mean and the linear subspace in place of SoftHull, and SoftHull against them in the top bin. Reason: H2 as registered compares only with
   the soft multi-prototype, so it cannot show that an advantage is specific to the cone; the bin table showed the class mean and subspace rising in the same way.
   (b) the soft multi-prototype and the subspace with settings chosen by each dataset's own training CV. Reason: the registered temperature at 12 rays (0.1, from ImageNet-A and
   ImageNet-R) does poorly on CUB-200, which would overstate SoftHull's lead there.
2. 2026-12-18, requested by the user **after** all A3 results were seen; post hoc, changes no verdict. `paired.py` compares SoftHull with the strongest matched alternative. Rules written before
   these comparisons were computed: every rival (class mean, nearest, soft, subspace, affine, convex) is retuned on each dataset's *own* training CV (seed 1993), which removes the CUB-200 temperature
   problem; the strongest rival is the one with the highest own-CV accuracy at the same ray count (the class mean competes at both). SoftHull keeps its registered settings. Cell rule and
   Holm correction as in section 3, over the 12 cells of a horizon. As a bound, the same is shown against the rival with the best *test* accuracy, which is biased against SoftHull.
