# SoftHull attribution: protocol (written 2026-12-17, before any result of this stage was computed)

Primary condition: transported vectors, metric L from transported scatters, K = 12 rays, lam = 0.01 (the released SoftHull values).
Datasets: ImageNet-A, ImageNet-R, CUB-200; class-order seeds 1993-1995; 100 tasks (primary) and 50 tasks (replication).
Sessions scored: 20, 40, 60, 80 and 100 % of the tasks. `last` = final session; `avg5` = mean over those five.

Geometries, all on the SAME generators, metric, query features and (where it applies) the same penalty lam ||a||^2:
                      a free               a >= 0
  no sum constraint   linear subspace      cone (SoftHull)
  sum a = 1           affine hull          convex hull
plus class mean (one vector), nearest ray (max cosine) and soft multi-mean (tau log mean exp(cos / tau)).

Hyperparameters: chosen only by 5-fold CV on TRAINING images (seed 1993, 100 tasks, final router), one setting per method, highest
accuracy averaged over the three datasets. Test accuracy never selects anything. The 2-ray setting was found on test data and is
labelled exploratory everywhere. Caveat: the router was adapted on the CV images too, so CV levels are optimistic.

Claim rule, per dataset, for a paired difference in last accuracy: SUPPORTED if all three seeds have the same sign and the 95 %
class-cluster bootstrap interval of the seed-averaged difference (classes resampled jointly over seeds) excludes 0. Otherwise NOT
SUPPORTED, which is not evidence of equality. A t interval over the 3 seeds is reported too. No multiplicity correction.
Negative and null results are kept.
