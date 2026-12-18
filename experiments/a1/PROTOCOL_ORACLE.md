# Experiment 2, oracle geometry recovery: protocol (written 2026-12-17, before any oracle result was computed)

Old-class TRAINING images are re-encoded with the saved router of the current session. This breaks the exemplar-free setting, so it is
used for evaluation only: nothing computed here selects a setting or enters a method.
Runs: ImageNet-A, ImageNet-R, CUB-200, seeds 1993-1995, 100 tasks. Sessions: 20, 40, 60, 80, 100 % of the tasks.

Memories, all scored with the same metric L (transported scatters) and the same test features:
  static        vectors as stored when the class arrived
  transported   the same vectors after all later ridge maps
  oracle        vectors rebuilt from the re-encoded images in the current space (rays: fresh k-means)
  matched oracle (rays only)  re-encoded images, but the k-means assignment of the arrival session, so ray k stays ray k
Also: full oracle = oracle vectors and the scatter of the re-encoded images; native static = static vectors and static scatter.
Geometries: class mean; cone (12 rays, lam 0.01); soft multi-mean (12 rays, tau 0.03, from cross-validation); cone with 2 rays (exploratory).

Primary endpoint, per dataset and geometry, last session: accuracy gap oracle - static, gap oracle - transported, and
  recovered fraction = (transported - static) / (oracle - static), computed from seed-averaged accuracies with a class-cluster bootstrap.
The fraction is reported as undefined unless the oracle - static interval excludes 0. `all5` pools the five sessions the same way.
Geometry comparison of recovery uses transported - oracle differences, not ratios.
Claim rule as in PROTOCOL.md: same sign in all three seeds and a 95 % class-cluster interval that excludes 0.

Geometric error, per class (L2-normalised features; whitened quantities use the full-oracle metric as a neutral ruler):
  mean error          |m - m_oracle| ; reduction = 1 - transported / static
  ray alignment       cosine to the matched-oracle ray, and to the oracle rays under optimal one-to-one matching
  cone error          mean squared distance (lam 0) of the oracle rays to the stored cone
  scatter error       Frobenius |S - S_oracle| / |S_oracle|
Drift of a class = mean squared distance between its images' arrival and current features. Association with transport effectiveness:
Spearman correlation over classes, per seed, raw and within class-age terciles, because drift grows with age. Associational only.
