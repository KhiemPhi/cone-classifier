# Phase A3: interim report

2026-12-18. Protocol, renderer, development selection and budget are ready. **No evaluation object has been rendered and no new dataset has been
scored.** Numbers below come from development objects (80 look-alike pairs, 160 classes, one render seed) and are not findings.

## What the development data suggest

Minimal SoftHull (two evidence-weighted rays, frozen A2 setting) shows **no compositional advantage in ViT features** so far. Accuracy on 160 classes, balanced memory:

| method (two vectors unless noted) | ViT: ordinary | ViT: mixtures | linear pixels: ordinary | linear pixels: mixtures |
|---|---|---|---|---|
| class mean (one vector) | 88.4 | 61.7 | 76.8 | 85.9 |
| nearest of two | 86.9 | 59.5 | 83.5 | 80.9 |
| soft two-prototype | 88.1 | 61.9 | 82.5 | 82.3 |
| linear subspace | 88.1 | 62.9 | 83.4 | 86.3 |
| affine / convex hull | 88.0 / 88.0 | 61.6 / 61.6 | 83.4 / 83.4 | 86.4 / 86.4 |
| cone, no penalty | 87.8 | 62.2 | 83.4 | 86.3 |
| SoftHull, uniform penalty | 88.1 | 62.9 | 82.7 | 86.1 |
| **Minimal SoftHull** | 88.5 | 62.0 | 78.5 | 86.0 |
| original SoftHull (up to 12 rays) | 88.7 | 60.4 | 86.9 | 87.8 |

Minimal SoftHull minus baseline, points, 95% interval over object pairs:

| baseline | ViT, mixtures (G_comp) | ViT, Delta_comp | linear, mixtures (G_comp) | linear, Delta_comp |
|---|---|---|---|---|
| soft two-prototype | +0.08 [-1.25, +1.41] | -0.31 [-2.11, +1.48] | +3.67 [+1.72, +5.86] | +7.66 [+4.92, +10.55] |
| linear subspace | -0.94 [-2.11, +0.23] | -1.33 [-2.89, +0.23] | -0.31 [-1.02, +0.39] | +4.61 [+2.42, +6.88] |
| convex hull | +0.31 [-0.23, +0.86] | -0.23 [-0.94, +0.47] | -0.39 [-1.09, +0.31] | +4.53 [+2.34, +6.72] |
| class mean | +0.23 [-0.23, +0.70] | +0.08 [-0.62, +0.62] | +0.08 [-0.31, +0.47] | -1.64 [-2.66, -0.70] |

- **Additivity holds where theory says it should.** In linear pixels a mixture is fitted better by two rays than by one (residual 0.003 against 0.008), with
  both coefficients positive for every image. Combining beats choosing: +3.7 points over the soft two-prototype score.
- **But a cone is not special there.** Subspace, affine and convex hulls do equally well, and so does the class mean (85.9).
- **In ViT features composition largely disappears.** The class's own two rays fit a mixture hardly better than one ray does (0.140 against 0.143).
- **The frozen penalty is heavy for this data.** In linear pixels Minimal SoftHull behaves much like the class mean and loses 4-5 points to the other
  two-ray hulls on ordinary images. This is why its linear Delta_comp is large; the protocol now forbids reading that as an advantage.

If the evaluation agrees, the Phase 5 gate is not met and the decision is rule B (efficient variant), C or D, not A. I recommend running the evaluation as
registered anyway: it settles the question on unseen objects either way.

## Example stimuli

![development stimuli](figures/a3_stimuli_dev.png)

Rendering check: noise-free mixed-lamp renders equal the weighted sum of single-lamp renders to 9e-8 (relative) in linear radiance; after tone mapping the best fit misses by 6.2%.

## What changed on the way

The first design was too easy: nearly every method scored 99-100% on ordinary images. Look-alikes were added to the gallery and made more similar. The level was set by a
rule that looks only at the class mean. This happened after seeing development scores of the first design; it is logged in
[PROTOCOL.md](../experiments/a3/PROTOCOL.md), "Changes".

## Audit

- **Not found here:** the manuscript and the earlier illumination toy code. The toy experiment is a rebuild; old toy figures cannot be reproduced or compared.
- **Frozen hashes:** Minimal SoftHull `bb388a033bb7`, original SoftHull `9a80187a2508`, controlled-experiment settings `171768d55cbe`.
- **Used before:** ImageNet-A, ImageNet-R, CUB-200, CIFAR-100, VTAB. OmniBenchmark has configs in the repository, so it is not provably untouched.

## Baseline settings (selected on development objects)

| | ViT | tone-mapped pixels | linear pixels |
|---|---|---|---|
| soft, tau | 0.01 | 0.01 | 0.01 |
| subspace, l2 | 0.01 | none | none |
| affine and convex, l2 | 0.1 | none | none |
| SoftHull uniform, l2 | 0.01 | 0.01 | 0.01 |
| Minimal SoftHull (frozen, not tuned) | ew 1/12 | ew 1/12 | ew 1/12 |

Phase 4 uses A2's training-image CV instead: soft tau 0.1, uniform l2 0.1, subspace l2 0.1.

## Datasets

**ALOI (Phase 3): available.** 1,000 objects; the only stated condition is the citation request. Quarter-resolution archives total 2.9 GB and can be streamed, keeping
about 0.2 GB. On the two objects opened (now development objects), l6 resembles lamps 1 + 2 and l7 lamps 4 + 5, but the fit error ranges from 4% to 45%, so these are
described only as "several lamps on". There is one photograph per condition, so memories have 4 images.

**Confirmation dataset (Phase 4): needs a decision.**

| | Stanford Cars | Caltech-256 | ObjectNet |
|---|---|---|---|
| classes | 196 (98 tasks of 2) | 200 drawn from 256 (100 tasks) | 200 in the usual split |
| images | 8,144 train / 8,041 test, official split | about 24,000, we must make the split | - |
| terms | no licence stated on the mirrors; original link is dead | CC BY 4.0, official source | licence forbids tuning any model on it |
| download | 2.0 GB | 1.2 GB | 125 GB |
| strength as a test | harder, more test images | probably near ceiling with this encoder, which makes non-inferiority easy to pass | excluded |

Recommended: **Stanford Cars**, because a near-ceiling dataset would be a weak confirmation. Caltech-256 is the choice if a clear licence matters more.

**Power.** In A2 the interval half-width for Minimal against original was 0.49 (ImageNet-R) and 0.71 (CUB-200). With a 0.5 margin and a true difference of 0, an inconclusive
result is likely. The margin stays at 0.5.

## Budget (NVIDIA L4, from measured speeds)

| step | GPU time | disk kept |
|---|---|---|
| Phases 1-2: 73,000 renders (15 per second) and scoring | 1.5 h | 0.7 GB |
| Phase 3: ALOI | 0.5 h plus download | 0.2 GB |
| Phase 4: 3 encoder runs (about 1.1-1.2 h each) and scoring | 4 h | 3.1 GB (Cars) or 2.3 GB (Caltech-256) |
| Phase 5, only if the gate is met | 0.5 h | 0.1 GB |
| Phase 6: timing and accounting | 0.5 h | - |
| **total** | **about 7 h** | **3.3-4.1 GB** |

**Disk blocks Phase 4:** about 3 GB is free, and jobs stop below 2 GB. Phases 1-3 fit. Phase 4 needs about 3 GB more. The A1 50-task feature caches take 3.4 GB and can be
re-encoded from the saved checkpoints; deleting them, or enlarging the disk, would solve it. Nothing has been deleted.

## Reproduce

`experiments/a3/`: `stimuli.py dev 80 0 LEVEL [calibrate]`, `calibrate.py LEVEL`, `score.py select 3`, `devcheck.py`, `sheet.py`. Logs: `~/research/logs/phaseA3/`.
