# Phase A3, compositional generalization and independent confirmation: protocol

Written 2026-12-18, before any A3 accuracy was seen on any split (development included). Later changes go in "Changes", with the reason and
whether a result had been seen. No method is redesigned in A3 and no model variant is added.

## 1. Frozen configurations

| name in A3 | memory | penalty | solver | config hash |
|---|---|---|---|---|
| original SoftHull (reference) | up to 12 k-means rays per class | l2, `lam` 0.01 | iterative, tolerance 1e-7 | `9a80187a2508` |
| Minimal SoftHull (candidate) | 2 rays (A2 arm `U2 ew`) | evidence weights n_k / n_c, `lam` 1/12 | exact two-ray | `bb388a033bb7` |

Both: L2-normalise, whiten with the Cholesky factor of the inverse shrunk pooled within-class scatter (shrinkage 0.5), L2-normalise; rays from
k-means (n_init 4, seed = run seed + class) in the class's rank-8 subspace; ridge transport (alpha 1). Hash = first 12 digits of the
SHA-1 of the sorted JSON of these settings. Code: commit `fd59b67`; SHA-1 of `utils/cones.py` 378ec482, `a1/core.py` 9317650b,
`a2/engine.py` c627e59e, `a2/policies.py` 0c7b7cd7, `selected.json` 37a7a13a. A3 only imports these files.

The candidate was singled out after A2's test results were seen. Nothing on ImageNet-A, ImageNet-R or CUB-200 can confirm it.

## 2. Data already used, and what is untouched

| data | use so far | status for A3 |
|---|---|---|
| ImageNet-A, ImageNet-R, CUB-200 | selection, attribution, test evaluation | used |
| CIFAR-100, VTAB | released results in `results/expected.md` | used |
| OmniBenchmark | configs in the repository, no recorded results | treated as used: not provably untouched |
| Stanford Cars, Caltech-256, ALOI | no mention in code, configs, logs or reports here | untouched, as far as this machine shows |
| ObjectNet | not used | excluded: its licence forbids using it to tune the parameters of any model |

Not on this machine: the manuscript, and the earlier illumination toy code (searched: home folder, all branches and history). The toy
experiment is therefore rebuilt, not extended, and cannot be compared with the old figures.

## 3. Controlled experiment (Phases 1-2)

**Objects.** Spheres, pyramids, cylinders and tori with random stretch, twist, taper, bumps, tilt and smooth grey albedo
(`render.make_object`). Class = object instance. Development pool: 80 objects. Evaluation pool: 160 objects (40 per family) from a separate
generator seed, not rendered until this file is frozen. Every object has a twin: same family, albedo and orientation, changed shape.

**Rendering.** Directional lamps with cast shadows, Lambert + Phong, ambient 0.06, 224 x 224, summed as linear radiance inside each render.
Total lamp power is 1 in every condition. Nuisance per image: lamp gain (log-sd 0.1), lamp direction (sd 2 deg), camera (sd 1 deg), yaw
(sd 3 deg), shift (sd 0.02), shot and read noise. Exposure is fixed. Three render seeds, each with its own lamp rig and nuisance.

**Training sets** (two observed lamps l1, l2; about +-60 deg azimuth): *balanced* 8 + 8 images; *unbalanced* 12 + 4 (the only condition in which
evidence weights can differ from a uniform penalty by much); *views* 8 of (view 1, l1) and 8 of (view 2, l2), view 2 = 50 deg yaw.

| split | content | images per object |
|---|---|---|
| A (ordinary) | new renders under l1 or l2 | 8 |
| B (compositional, primary) | both lamps on, share of l1 uniform in 0.25-0.75 | 8 |
| C | unseen lamp direction: between the lamps (Ci), outside them (Ce) | 4 + 4 |
| D0 / D | *views* memory: trained pairs / swapped (view, lamp) pairs | 8 / 8 |
| E | the twin under A and B conditions; the twin is not in the gallery | 4 + 4 |

**Spaces.** Linear 28 x 28 pixels; tone-mapped 28 x 28 pixels (filmic curve, sRGB, 8 bit); frozen `vit_base_patch16_224.augreg_in21k` (tone-mapped
224 x 224 input).

**Methods** (same images, rays, metric and normalisation): class mean, nearest of two, soft two-prototype, subspace, affine hull, convex
hull, cone without penalty, SoftHull uniform, Minimal SoftHull (frozen), and original SoftHull (secondary). Hulls use unit rays and unit queries, so the
convex and affine constraints also fix the scale; that is the property under test.

**Selection.** Development objects, render seed 0 only, separately per space: soft tau {0.01, 0.03, 0.1, 0.3}; subspace, affine, convex {none, l2
0.01, 0.1, 1}; uniform SoftHull l2 {0.01, 0.1, 1}. Score: mean accuracy over all splits of all three training sets; ties within 0.1 points go to the
larger value. Minimal SoftHull keeps its frozen setting, so baselines are tuned to this data and the candidate is not. A tuned version
(`lam` {0.01, 0.1, 1, 10}/12) is reported as a sensitivity check only.

**Measures.** Accuracy (equal to macro accuracy, as every class has the same number of images), accuracy within the true family, squared residual of the
correct and closest wrong class (hulls), margins within each method, false acceptance of twins at the threshold that accepts 95% of genuine
development images (set per method, space and split), AUROC genuine against twin, vectors, latency.

**Estimands**, against each baseline: G_comp = difference on B, G_ord = difference on A, Delta_comp = G_comp - G_ord. C, D and E are
secondary. Delta_comp is in accuracy points, so a baseline at ceiling on A can distort it; log-odds versions are reported next to it.

**Primary family** (Holm, 2 x 2 x 5 = 20 tests): {G_comp, Delta_comp} x {ViT, linear pixels} x
(1) Minimal - soft, (2) Minimal - subspace, (3) Minimal - convex, (4) Minimal - affine, all *balanced*; (5) Minimal - uniform, *unbalanced*.

**Statistics.** The object is the unit: 95% bootstrap over objects within family (2000 draws), differences paired and averaged over the images of an
object and the three render seeds. Seeds are shown one by one. Supported = interval excludes 0, all seeds agree in sign, Holm p < 0.05.

**Mechanism checks (secondary).** Additivity of noise-free renders in both pixel spaces; best non-negative and best unrestricted fit of each B image's
features from its class's rays; the same runs without whitening, because whitening is fitted on lighting variation and may remove it.
A feature-space mixture of training embeddings is run as a mathematical check only.

**Gate for Phase 5 ("distinctive compositional advantage").** In ViT space, Minimal SoftHull beats both the soft multi-mean and the subspace on G_comp
and Delta_comp, all four supported, G_comp at least 1 point. Otherwise Phase 5 is not run.

## 4. ALOI (Phase 3)

1,000 objects, one photograph per condition. `l1`-`l5` are single lamps; `l6`, `l7` switch on two lamps and `l8` all lamps (documented, but
not which lamps form the pairs); `c1`-`c3` turn the object and camera relative to the lamp arc by 0/15/30 deg; `i110`-`i250` are 12 lamp colours;
`r0`-`r355` 72 views. Quarter resolution (192 x 144). The site's only stated condition is the citation request.

- Split: objects 1-100 development; 200 evaluation objects drawn from 101-1000 with `default_rng(2026)`. Object-instance recognition, never called
  semantic classification.
- Memory (4 images): l1 and l5, cameras c1 and c3. Ordinary: l1 and l5 at c2. Held-out lamps: l2, l3, l4 at c2. Multi-lamp: l6, l7, l8 at
  c2. Held-out colour: i110-i230. Held-out views: r15, r30, r45, r60 and r300-r345 in steps of 15.
- The multi-lamp split is described as "several lamps on", not as a known mixture. On development objects the pairing is checked by non-negative
  fits. l8 and l6/l7 also switch on lamps not in memory, so this is not a pure composition test.
- Colour and view images come from other sessions with other lighting, so those splits change more than one factor; reported with that caveat.
- With 4 images per class evidence weights take only the values 1/4, 1/2, 3/4; with 4 images the 12-ray reference has 4 rays.
- Spaces: ViT and pixels (28 x 28 grey, stored values, unknown camera response). Same methods, selection rule and statistics as section 3 on
  development objects. Holm over 4 tests: Minimal minus soft and minus subspace, held-out lamps and multi-lamp, ViT.

## 5. Independent confirmation (Phase 4)

Dataset: to be fixed with the user before any download; candidates and trade-offs are in the interim report. Protocol: two classes per task, seeds 1993, 1994,
1995, the A1 router and training schedule, one encoder trajectory per seed, all arms on the same features.

- Arms: class mean; two-ray nearest; two-ray soft; two-ray subspace; two-ray uniform SoftHull; Minimal SoftHull; original SoftHull.
- Settings: from A2's training-image CV on ImageNet-A and ImageNet-R at K = 2 (`cv_table1.json`), fixed now: soft tau 0.1, uniform l2 0.1, subspace l2
  0.1. No setting is ever chosen on the new dataset, its training images included.
- Primary (Holm over 4), last accuracy: Minimal - original (non-inferiority, margin 0.5), Minimal - soft, Minimal - subspace,
  Minimal - uniform (superiority).
- Margin. SoftHull's own advantage over the class mean was +1.61 and +1.16 points where it helped (ImageNet-R, CUB-200). A margin of 0.5 keeps
  at least 57% of the smaller one, i.e. the minimal version must retain more than half of what the method adds. One-sided 2.5% level: lower end of
  the 95% class-cluster interval above -0.5. The margin is not widened later. **Power warning:** the comparable half-widths in A2 were 0.49
  (ImageNet-R) and 0.71 (CUB-200), so if the true difference is 0, an inconclusive result is likely.
- Secondary: average incremental accuracy over 10 evenly spaced sessions, forgetting (best earlier minus last accuracy of a task, same sessions),
  per-class accuracy, storage, peak memory, latency. Seed spread (mean +- SD, t interval), class-cluster and test-image intervals are reported separately.
- The test split is scored once, by one script, after all arms are fixed. A crash may be rerun with unchanged settings and is logged.
- A 50-task horizon only if the 100-task runs finish within budget; it never changes a primary verdict.

## 6. Composition under drift (Phase 5), only if the gate in section 3 is met

Evaluation-pool objects encoded by the saved routers of ImageNet-R at 100 tasks (3 seeds), sessions 1, 20, 40, 60, 80, 100; memories built at session 1,
static or moved by the stored ridge maps; splits A and B; soft, subspace and Minimal SoftHull. No encoder training.

## 7. Accounting (Phase 6)

Timing: same L4, idle machine, warm-up, `torch.cuda.synchronize`, median of 50 repeats, batch 1 / 32 / 512, float32 and float64 shown separately; per-query
and per-batch times both given; precomputation separate. Storage: class vectors, plus metric, scatter, evidence weights, encoder and adapter. Going from 12 rays to 2 is
called a reduction of class vectors only. External baselines: numbers are checked against their sources; no new expensive training.

## 8. Decision rule (Phase 7)

- "Accuracy supported": non-inferior to the original on the new dataset. "Distinctive": the gate in section 3 is met. "Efficient": fewer vectors and
  lower latency than the original (already measured in A2, re-measured in section 7).
- A (primary method): all three. B (efficient variant): accuracy supported and efficient, not distinctive. C (keep the original): Minimal is worse than the
  original beyond the margin, or inconclusive. D (narrow the claims): soft or subspace is not beaten on the new dataset and the gate is not met; D can apply
  together with B or C.

## 9. Stopping rules

Each phase runs once on its evaluation data. Seeds, objects and images are not added after results are seen. A phase stops if a validity check
fails (additivity above 1e-5 in linear space, solver disagreement, features not reproducible); it is fixed, logged and rerun whole. After Phase 9 the
campaign is frozen.

## Changes

1. 2026-12-18, **after seeing development accuracy of all methods** for the first design (80 classes, look-alikes outside the gallery); no evaluation
   object rendered. Every method scored 99-100% on split A with the balanced memory in all spaces, and 100% on B in linear pixels, so the primary contrasts could
   not have separated anything. Changes: (a) every object's look-alike (variant 1) joins the gallery, so there are 160 development and 320 evaluation
   classes; split E uses a second look-alike (variant 2) that stays outside; (b) the difficulty level (`stimuli.LEVELS`: size of the
   shape change, then pose and lamp jitter) is the first of four fixed levels at which the **class mean's** accuracy on A, ViT, development, lies
   in 70-92%. The calibration script computes the class mean only, so the level is not chosen by a comparison between methods; (c) the statistical unit is
   the object pair (160 evaluation pairs, 40 per family), because look-alikes are confused with each other; (d) baseline
   settings are selected again on the new development set. Results of the first design: `logs/phaseA3/select_dev.log`.
2. 2026-12-18, after the calibrated development run (level 3: class mean 88.4% on A in ViT space, 76.8% linear, 78.2% tone-mapped). Settings file
   `logs/phaseA3/controlled_settings.json`, hash 171768d55cbe. Stricter reading rule added: a positive Delta_comp counts as a compositional advantage
   only if G_comp is also supported and positive. Reason: on development data in linear pixels Delta_comp is +4.6 against the subspace only because
   Minimal SoftHull is 4.9 points *worse* on ordinary images, with no gain on mixtures (-0.3). The 20 tests and the Phase 5 gate (which already
   required both) are unchanged.
3. Same date: on development data outsiders under mixed light are near chance in ViT space (AUROC 52% for every method tested), so split E is not expected to
   separate methods there. Kept as planned, reported as a limit.
