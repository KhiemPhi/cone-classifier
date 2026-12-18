"""Writes reports/a2_invariance.md and reports/a2_exact_solver.md from the JSON results in OUT."""
import json
import os

from experiments.a2 import engine as E

ROOT = os.path.join(os.path.dirname(__file__), '..', '..', 'reports'); J = lambda n: json.load(open(f'{E.OUT}/{n}'))
REGNAME = {('none', 0.): 'none', ('l2', .01): 'l2 0.01', ('l2', 1.): 'l2 1', ('kl2', .01): 'kl2 0.01', ('kl2', 1.): 'kl2 1', ('ew', .01/12): 'ew 0.01/12', ('ew', 1/12): 'ew 1/12', ('l1', .01): 'l1 0.01', ('l1', .1): 'l1 0.1'}
CONDNAME = {'base': 'none (reference)', 'all-x2': 'every ray x2, equal split', 'all-x4': 'every ray x4, equal split', 'all-x8': 'every ray x8, equal split', 'all-x4u': 'every ray x4, unequal split',
            'sel-x2': 'half of the rays x2, equal split', 'sel-x4': 'half of the rays x4, equal split', 'sel-x8': 'half of the rays x8, equal split', 'sel-x4u': 'half of the rays x4, unequal split',
            'classes-x4': 'every ray of half the classes x4 (A1)', 'perturb-1e-06': 'every ray x2, copies perturbed 1e-6', 'perturb-0.001': 'every ray x2, copies perturbed 1e-3',
            'perturb-0.01': 'every ray x2, copies perturbed 1e-2', 'support-x2': 'half of the rays x2, each copy keeps the full count', 'uniform': 'same rays, uniform weights'}
PRESERVING = {'all-x2', 'all-x4', 'all-x8', 'all-x4u', 'sel-x2', 'sel-x4', 'sel-x8', 'sel-x4u', 'classes-x4'}


def md(head, rows): return '\n'.join(['| '+' | '.join(head)+' |', '|'+'---|'*len(head)]+['| '+' | '.join(map(str, r))+' |' for r in rows])


def e(x): return '0' if x == 0 else f'{x:.0e}'.replace('e-0', 'e-').replace('e+0', 'e')


def table(rows, field, fmt, regs):
    t = {}
    for r in rows: t.setdefault(r['cond'], {})[r['reg'], r['lam']] = r[field]
    return md(['condition', *[REGNAME[k] for k in regs]], [[CONDNAME[c], *[fmt(t[c][k]) for k in regs]] for c in t])


INV_TEXT = r"""# A2 Phase 2: duplication invariance of the SoftHull penalty

Status: complete, 2026-12-18. Seed 1993 only; mathematical results do not need seeds. Code: `experiments/a2/engine.py`,
`experiments/a2/invariance.py`; raw results in `~/research/logs/phaseA2/invariance_*.json`.

## Setting

For a whitened unit query q, whitened unit rays g_1, ..., g_K of one class and coefficients a >= 0,

    f(a) = |q - sum_k a_k g_k|^2 + pen(a),    score = min_{a >= 0} f(a).

| name | pen(a) |
|---|---|
| none | 0 |
| l2 (released, `lam` 0.01) | `lam` sum a_k^2 |
| kl2 (ray-count scaled) | `lam` (K/12) sum a_k^2 |
| ew (evidence weighted) | `lam` sum a_k^2 / w_k, with w_k = n_k / n_c |
| l1 (diagnostic) | `lam` sum a_k |

n_k is the number of the class's training images that k-means assigned to ray k when the class arrived, n_c the class's image
count. The weights are strictly positive (k-means leaves no cluster empty; an empty one would be dropped and logged: none was) and
sum to one. They are attached to the ray when it is built and are not changed by transport, which moves only the ray vectors.

## Relation between the penalties

- With uniform weights w_k = 1/K, ew at `lam` is `lam` K sum a_k^2: l2 at K `lam`, and kl2 at 12 `lam`. So kl2 is the special case of
  ew in which every ray is credited with the same share of the class's images. Numerically the three agree exactly (difference 0 on
  synthetic problems, K = 1, 2, 4, 12).
- In general, ray k's penalty coefficient is `lam`/w_k = `lam` K / (K w_k): compared with kl2 at the matched scale it is multiplied by
  1/(K w_k), larger for rays supported by fewer images than average, smaller for well-supported rays. Because sum_k 1/w_k >= K^2
  (harmonic-mean inequality), ew penalises at least as strongly as the matched kl2 on average, with equality only for equal clusters.
- Read as a prior, the penalty is a Gaussian a_k ~ N(0, w_k / (2 `lam`)): a ray backed by more images may take a larger coefficient.

## Theorem: support-preserving duplication

Replace ray g_k (weight w_k) by m identical copies with weights w_k1, ..., w_km > 0, sum_j w_kj = w_k. The other rays and weights
are unchanged, so the class's weights still sum to one. Then under ew the score is unchanged, and the optimal coefficients of the
copies are a_kj = a_k w_kj / w_k.

Proof. The reconstruction depends on the copies only through A = sum_j a_kj >= 0. By Cauchy-Schwarz,

    A^2 = (sum_j (a_kj / sqrt(w_kj)) sqrt(w_kj))^2 <= (sum_j a_kj^2 / w_kj)(sum_j w_kj) = w_k sum_j a_kj^2 / w_kj,

so the copies' penalty is at least `lam` A^2 / w_k, the original penalty of a single coefficient A. Hence every feasible point of
the new problem has an objective at least that of a feasible point of the original problem, and the split a_kj = A w_kj / w_k attains
equality. The minima are equal. Equality in Cauchy-Schwarz holds only when a_kj / w_kj is the same for all j, which fixes the split.
Several rays can be duplicated at once by applying the argument to each. []

The same argument applied to the other penalties:

| penalty | duplication of every ray, equal split | of every ray, any split | of some rays | any generator set with the same cone |
|---|---|---|---|---|
| none | invariant | invariant | invariant | invariant (the score depends only on the cone) |
| l1 | invariant (the copies' sum is A) | invariant | invariant | not invariant |
| l2 | not invariant: m copies divide the cost of that direction by m | not invariant | not invariant | not invariant |
| kl2 | invariant: K becomes mK and the best split divides by m | invariant (kl2 ignores weights) | not invariant: K changes for every ray, only some directions get cheaper | not invariant |
| ew | invariant | invariant | invariant | **not invariant** |

**What is not claimed.** ew is invariant to duplication that preserves support. It is not invariant to the choice of generators of a
cone: adding a ray inside the cone (for example the normalised sum of two rays) and giving it some of their support changes the
cost of reaching that direction, and so the score. Nor is it invariant when the copies are not identical (the score then changes
continuously with the perturbation) or when the support of a direction changes (which is intended: that is the evidence).
"""


def invariance():
    syn = J('invariance_synthetic.json'); out = [INV_TEXT]; say = out.append
    sregs = [('none', 0.), ('l2', .01), ('l2', 1.), ('kl2', .01), ('kl2', 1.), ('ew', .01/12), ('ew', 1/12)]
    say(f"\n## Numerical verification\n\n### Synthetic cones, NNLS reference (exact active set, float64)\n\n{syn['classes']} cones of {syn['rays']} rays in {syn['dim']} dimensions, "
        f"Dirichlet weights, {syn['queries']} queries. Largest absolute change of the score over all queries and cones:\n")
    say(table(syn['rows'], 'max_abs_diff', e, sregs))
    pres = [r for r in syn['rows'] if r['cond'] in PRESERVING and r['reg'] == 'ew']; say(f"\nLargest change for ew under the nine support-preserving conditions: {e(max(r['max_abs_diff'] for r in pres))} (rounding level).\n")
    for ds, nm in (('imagenetr', 'ImageNet-R'), ('imageneta', 'ImageNet-A')):
        if not os.path.exists(f'{E.OUT}/invariance_{ds}.json'): say(f'\n### {nm}: not finished\n'); continue
        r = J(f'invariance_{ds}.json'); rows = r['rows']; regs = list(REGNAME)
        say(f"\n### {nm}, real memories (seed 1993, final session, 12 rays, transported; {r['test_queries']} test images)\n")
        say(f"Scores: {r['queries_for_scores']} test queries against all 200 classes, iterative solver to a KKT residual of {e(r['score_tol'])} (objective error far below 1e-12). "
            f"Predictions: all test images, exact pruned argmin at {e(r['prediction_tol'])}. Largest absolute score change:\n")
        say(table(rows, 'max_abs_score_diff', e, regs))
        say('\nTest predictions changed (%):\n'); say(table(rows, 'predictions_changed_pct', lambda x: f'{x:.2f}', regs))
        say('\nChange in accuracy on the altered classes (points):\n'); say(table(rows, 'accuracy_change_altered_classes', lambda x: f'{x:+.2f}', regs))
        say('\nExact check: NNLS reference (stacked least squares, float64) on 10 queries against all classes; largest absolute score change (l1 not applicable):\n'); say(table(rows, 'nnls_max_abs_score_diff', lambda x: '-' if x is None else e(x), [k for k in regs if k in {('none', 0.), ('l2', .01), ('kl2', .01), ('ew', .01/12), ('ew', 1/12)}]))
        hit = [x for x in rows if max(x['worst_kkt_scores'], x['worst_kkt_predictions']) > 0]
        say(f"\nIterative solver: with a penalty, no problem reached the cap of 20,000 iterations. Without a penalty and with l1 (not strongly convex) some did: worst residual {e(max(max(x['worst_kkt_scores'], x['worst_kkt_predictions']) for x in hit if not x['cond'].startswith('perturb')))} without perturbation, {e(max(max(x['worst_kkt_scores'], x['worst_kkt_predictions']) for x in hit))} with it. This is why the iterative 'none' column shows changes up to about 1e-9 where the exact check shows rounding only.\n" if hit else '\nIterative solver: no problem reached the iteration cap.\n')
    say("""
## Reading

- The theorem holds numerically: under every support-preserving duplication the ew score changes by no more than rounding, on
  synthetic cones and on real memories, and no test prediction changes. The same holds for no penalty and for l1, as expected.
- kl2 is invariant only when every ray of a class is duplicated, which is the case A1 tested (and why A1 found exactly zero change).
  Duplicating some rays changes kl2 scores by the same order as l2.
- The released l2 penalty at `lam` 0.01 changes scores by about 1e-3 under duplication but flips few predictions; at `lam` 1 the effect is
  large, as in A1.
- Perturbing the copies changes every penalty's score, roughly in proportion to the perturbation; and changing the support of a
  direction changes ew (by design) and kl2 (because K changes), but not the unpenalised score.
- A first version of the NNLS reference factorised P; with duplicated rays (P singular, more rays than the 8 dimensions the rays
  span) it was off by up to 5e-5 and suggested, wrongly, that the unpenalised score changes. It was replaced by the stacked
  least-squares form, which uses G directly; all reference numbers in A2 come from the corrected version.
- These are properties of the scoring rule, not of accuracy. Whether ew classifies better is a separate, empirical question (Phase 5).
""")
    open(f'{ROOT}/a2_invariance.md', 'w').write('\n'.join(out))


EX_TEXT = r"""# A2 Phase 3: exact SoftHull for one and two rays

Status: complete, 2026-12-18. Code: `experiments/a2/engine.py` (class `Exact`), checks `experiments/a2/validate.py` and
`experiments/a2/exact_check.py`, benchmark `experiments/a2/latency.py`. Raw results in `~/research/logs/phaseA2/`.

## Method

With P = H + D (H = GG^T, D the diagonal penalty; D = 0 for none and l1) and c = Gq (minus `lam`/2 for l1), the problem is
min_{a >= 0} a'Pa - 2c'a, a convex quadratic, so the smallest objective among the feasible stationary points of its active sets is
the optimum. For two rays the active sets are:

1. a = 0: value 0.
2. Only ray 1: a_1 = max(c_1, 0) / P_11, value -max(c_1, 0)^2 / P_11 (covers 1 when c_1 <= 0). Ray 2 likewise.
3. Both rays: a = P^-1 c, feasible if both coefficients are positive, value -c'P^-1 c.

For one ray only case 2 exists.

Numerical stability: precomputation is in float64 and gives the Cholesky factor P = R'R and E = R^-T G, so the interior value is
-|z|^2 with z = Eq computed directly from the query (for l1, minus a precomputed shift). Computing z from c instead would subtract
nearly equal numbers when the rays are nearly collinear. If det P <= 1e-14 P_11 P_22 (only possible without a penalty, for identical
or opposite rays) the interior candidate is skipped; the cone is then a ray or a line and the one-ray candidates are exact. Scoring
can run in float32 or float64 with the same precomputed tensors cast down.
"""


def exact():
    out = [EX_TEXT]; say = out.append; v = J('validate.json'); s = v['solvers']
    say(f"\n## Agreement\n\n### Synthetic problems ({s['problems']} problems of {s['queries_each']} queries, K = 1, 2, 3, 6, 12; all penalties)\n")
    say(md(['comparison', 'largest score difference', 'largest coefficient difference (identifiable problems)'], [
        ['iterative solver (KKT 1e-9) vs NNLS', e(s['worst_iter_obj']), e(s['worst_iter_coef'])], ['exact, float64, vs NNLS', e(s['worst_exact_obj_float64']), e(s['worst_exact_coef_float64'])],
        ['exact, float32, vs NNLS', e(s['worst_exact_obj_float32']), e(s['worst_exact_coef_float32'])]]))
    say('\nl1 is compared with the iterative solver run to 1e-13, because the NNLS form needs c in the range of P.\n\n### Degenerate pairs of rays\n')
    say(md(['rays', 'penalty', 'exact float64', 'exact float32', 'NNLS vs analytic'], [[r['case'], REGNAME.get((r['reg'], r['lam']), r['reg']), e(r['float64']), e(r['float32']), e(r['nnls_vs_analytic']) if 'nnls_vs_analytic' in r else ''] for r in v['degenerate_two_ray']]))
    say('\nWithout a penalty the reference is the analytic distance to the planar wedge.\n')
    say('\n### Real memories (seed 1993, final session, every test image against every class)\n')
    rows = []
    for ds, nm in (('imageneta', 'ImageNet-A'), ('imagenetr', 'ImageNet-R'), ('cub200', 'CUB-200')):
        if not os.path.exists(f'{E.OUT}/exact_check_{ds}.json'): rows.append([nm, 'not finished']+['']*8); continue
        for r in J(f'exact_check_{ds}.json'):
            rows.append([nm, r['K'], REGNAME[r['reg'], r['lam']], e(r['max_abs_vs_iterative']), e(r.get('max_abs_vs_nnls', float('nan'))) if 'max_abs_vs_nnls' in r else '-', e(r['max_abs_coef_vs_nnls']) if 'max_abs_coef_vs_nnls' in r else '-',
                         e(r['max_abs_float32_vs_float64']), f"{r['pred_disagree_float64_vs_iterative']} / {r.get('pred_disagree_vs_nnls', '-')} / {r.get('pred_disagree_vs_A1_saved', '-')}", r['pred_disagree_float32_vs_float64'], f"{r['accuracy_float64']:.2f}"])
    say(md(['dataset', 'K', 'penalty', 'score vs iterative', 'score vs NNLS', 'coef. vs NNLS', 'float32 vs float64', 'predictions differing: iterative / NNLS / A1 saved', 'float32 vs float64', 'accuracy (%)'], rows))
    if os.path.exists(f'{E.OUT}/latency.json'):
        L = J('latency.json'); say(f"\n## Latency and memory\n\n{L['gpu']}, PyTorch {L['torch']}. {L['classes']} classes (ImageNet-R, seed 1993, final session). Medians after warm-up, CUDA-synchronised. "
                                     f"Encoder: {L['encoder']}, {L['encoder_params']/1e6:.1f} M parameters ({L['encoder_mb_float32']:.0f} MB float32; LoRA {L['lora_params']/1e3:.0f} k). "
                                     "Scoring starts from the 768-d feature and ends with a label. The shared whitening metric adds 2.36 MB to every method.\n")
        for B in sorted({r['batch'] for r in L['rows']}):
            say(f'\n### Batch {B}\n'); rr = [r for r in L['rows'] if r['batch'] == B]
            say(md(['method', 'precision', 'scoring (ms)', 'per image (us)', 'end to end (ms)', 'images/s end to end', 'precompute (ms)', 'peak working (MB)', 'stored vectors (MB)'],
                   [[r['method'], r['dtype'], f"{r['scoring_ms']:.3f}", f"{1000*r['scoring_ms']/B:.1f}", f"{r['end_to_end_ms']:.2f}", f"{r['throughput_end_to_end_per_s']:.0f}", f"{r['precompute_ms']:.2f}", f"{r['peak_working_mb']:.1f}", f"{r['stored_vectors_mb']:.2f}"] for r in rr]))
            say(f"\nEncoder alone: {rr[0]['encoder_ms']:.2f} ms, peak working memory {rr[0]['encoder_peak_mb']:.0f} MB.\n")
    open(f'{ROOT}/a2_exact_solver.md', 'w').write('\n'.join(out))


if __name__ == '__main__':
    os.makedirs(ROOT, exist_ok=True); invariance(); exact(); print('written', os.path.abspath(ROOT))
