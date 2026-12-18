# SoftHull research summary

Last updated: 2026-12-18. Phases A1 and A2 are complete. Details: [A1 analysis](phase_a1_analysis.md), [A2 overview](../reports/a2_overview.md),
[experiment status](experiment_status.md).

## Question

When a model learns new classes over time and cannot keep old images, what should it store for each class? The simplest answer is one mean feature
vector. SoftHull stores up to 12 direction vectors ("rays") per class and scores an image by how well a non-negative mix of them
reconstructs it. Transport updates stored vectors as the feature extractor changes, without old images.

Setup: ViT-B/16 with LoRA; ImageNet-A, ImageNet-R and CUB-200; 100 and 50 tasks; three seeds.

## Phase A1: does SoftHull help, and why?

- At 100 tasks the released SoftHull beats the class mean on ImageNet-R (+1.61 points) and CUB-200 (+1.16) and loses on ImageNet-A (-1.84).
- Class size is a major cause: cutting ImageNet-R to ImageNet-A's class sizes turns the lead into a deficit.
- A tuned soft multi-mean performs about the same, so the cone shape itself is not shown to be the reason for the gain.
- Transport recovers 54-62 % of the accuracy that rebuilding the memories from old images would give.
- The l2 penalty depends on how a cone is written down: duplicating a ray changes scores.

## Phase A2: can the weaknesses be fixed?

Main change: each ray is penalised according to the share of the class's images that support it (evidence weights). The version selected by
training-image cross-validation uses one ray per 10 images.

| last accuracy (%) | tasks | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|---|
| selected version | 100 | 61.47 | 79.33 | 88.04 |
| released SoftHull | 100 | 59.56 | 78.55 | 88.51 |
| class mean | 100 | 61.40 | 76.94 | 87.35 |
| selected version | 50 | 63.11 | 79.62 | 86.64 |
| released SoftHull | 50 | 61.97 | 79.18 | 87.09 |
| class mean | 50 | 62.43 | 77.98 | 85.95 |

- **Supported:** scores no longer depend on duplicated rays (proved and verified). At 100 tasks the selected version beats the released one on ImageNet-A
  (+1.91) and ImageNet-R (+0.78), after correction for multiple tests. The 50-task gains (+1.14, +0.44) are smaller and uncorrected.
- **Inconclusive:** CUB-200 against the released version (-0.47 at 100 tasks, -0.45 at 50).
- **Failed:** small classes (0.92 points below the class mean at ImageNet-A's class sizes), rare images within a class, and the memory target on ImageNet-R.
  Choosing ray counts by validation loss or a fixed budget did not help.
- An exact two-ray solver gives the same predictions as the iterative one, 12-31 times faster.

## Where this leaves the method

The most practical version is two evidence-weighted rays per class with the exact solver: one sixth of the vectors and 21-25 times faster scoring than the
released version; +2.00 points on ImageNet-A and inconclusive on the other two datasets at 100 tasks. It was singled out after seeing test results. All
three test sets were also inspected in A1, so it needs confirmation on an unused dataset before the main method changes.
