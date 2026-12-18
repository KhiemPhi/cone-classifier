# Phase A2: statistical efficiency and class imbalance

ImageNet-R, 100 tasks, three seeds, five subsampling draws averaged within each seed. Only the images behind the class memories are
reduced; router, transport maps and metric are those of the full run. Tables: [data/a2_tables.md](tables/a2_tables.md), [data/a2_analysis.md](tables/a2_analysis.md).

![Gap to the class mean](figures/a2_scarcity.png)

## Last accuracy minus the class mean (points)

| method | all images | at most 40 | at most 20 | at most 10 | ImageNet-A sizes |
|---|---|---|---|---|---|
| released SoftHull | +1.61 | -0.17 | -1.08 | -1.78 | -1.66 |
| evidence weights, 12 rays | +2.28 | +0.79 | +0.11 | -0.66 | -0.63 |
| selected (evidence weights, one ray per 10 images) | +2.39 | +0.69 | -0.14 | +0.01 | -0.92 |

- **Evidence weights help at every class size.** With 12 rays they beat the released method by 0.67 to 1.19 points in all five conditions,
  in every seed (exploratory, uncorrected).
- **They do not remove the small-class problem.** At ImageNet-A's class sizes the selected arm is 0.92 points *below* the class mean
  (primary contrast P7, Holm p = 0.017). From full data to those sizes its gap to the class mean changes by -3.30 points, the same as for the
  released method (-3.27). The hypothesis that evidence-adaptive geometry fixes small classes is **rejected**.
- At most 10 images the selected arm is a single ray per class, so its tie with the class mean is by construction.
- On the real ImageNet-A, the smallest third of classes is 1.92 points below the class mean for the selected arm (claim rule met).
  Fixed evidence-weighted 12 rays are also 1.57 below the released method there.

## Are rare modes suppressed?

Yes, to a degree. A rare-mode test image is one whose nearest ray, among its class's 12 full-data rays, belongs to the least-populated rays
that together hold at most a third of the class's images.

| rare-mode accuracy, points | ImageNet-A | ImageNet-R | CUB-200 |
|---|---|---|---|
| evidence weights minus count-scaled penalty, 12 rays each | -1.68 | -1.13 | -1.62 |
| evidence weights (12 rays) minus released | +0.09 (inconclusive) | -0.69 | -2.49 |
| selected minus released | +0.17 (inconclusive) | -0.75 | -2.65 |
| selected minus class mean | +0.89 (inconclusive) | +2.93 | +1.40 |

Every entry not marked inconclusive meets the claim rule (uncorrected, exploratory). The comparison with the count-scaled penalty is the
cleanest, because only the weights differ. Overall accuracy still rises on ImageNet-R because common modes gain more. On CUB-200, where
classes are balanced, the loss on rare modes may explain why the selected arm does not beat the released method (not tested). Under scarcity the pattern
reverses: with at most 10 or 20 images, evidence weights are *better* than the released method on these same images, which suggests
rays built from very few images really are unreliable there.

## Support behind each ray

The released method has a median of 1.8 images per ray on ImageNet-A, against 11 for the selected arm. On CUB-200 it is 3.9 against 11.2.

## Not measured

In the scarcity runs: average accuracy over sessions, margins and active coefficients. Only the final session was scored. Margins and
active coefficients are available for the full-data runs.
