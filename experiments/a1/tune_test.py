"""Phase A1: cone settings tuned ON THE TEST SET (exploratory; the winner's accuracy is optimistically biased).

Same memories, shared transported metric and scoring as evaluate.py, at every 10th session. Besides the biased winner it
reports a split-half estimate: choose on a random half of the test images, score on the other half, 500 repeats.
Score of a setting: accuracy averaged over SESSIONS and over cone_static / cone_transported.
Usage: python -m experiments.a1.tune_test --dataset imageneta --seed 1993
"""
import argparse
import json
import os

import numpy as np
import torch

from experiments.a1.common import paths
from utils import cones as M

SESSIONS = tuple(range(10, 101, 10)); RAYS = (3, 4, 6, 8, 12, 16, 24); LAMS = (.01, .1, .3, 1., 3., 10.)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--seed', type=int, required=True); o = p.parse_args()
    cache, _, out = paths(o.dataset, o.seed); out += '/tuned_on_test'; os.makedirs(out, exist_ok=True)
    with open(f'{cache}/meta.json') as f: meta = json.load(f)
    a = meta['settings']; order = meta['class_order']; inc = a['increment']; y = np.array(meta['y_test']); grid = [(b, l) for b in RAYS for l in LAMS]
    names = [('mean', v) for v in ('static', 'transported')]+[(b, l, v) for b, l in grid for v in ('static', 'transported')]
    ok = {k: np.full((len(SESSIONS), len(y)), np.nan) for k in names}
    S = 0.; count = 0; A = {}; mean = {}; cone = {b: {} for b in RAYS}; I = torch.eye(768, dtype=torch.double); base = M.Options(members=1)
    for t in range(1, max(SESSIONS)+1):
        d = torch.load(f'{cache}/task_{t:03d}.pt'); x = M.normalize(d['new'].double()); yt = d['y']
        if t > 1:
            W = M.ridge(M.normalize(d['old'].double()), x, 1.); A = {c: m@W for c, m in A.items()}; S = W.T@S@W
        s, n = M.scatter(x, yt, d['classes']); S = S+s; count += n; L = M.metric(S, count, a['shrinkage'])
        for c in d['classes']:
            A[c] = I; z = x[yt == c]; mean[c] = z.mean(0, keepdim=True)
            for b in RAYS: cone[b][c] = M.build_cones(z, yt[yt == c], [c], L, b, a['router_rank'], a['seed'], base)[0].double()
        if t not in SESSIONS: continue
        seen = order[:t*inc]; rows = d['test_rows'].numpy(); q = M.normalize(d['test'].double()).cuda(); Lc = L.cuda(); i = SESSIONS.index(t)
        def run(mem, lam, key):
            D = M.score(q, [[r.cuda() for r in mem]], Lc, M.Options(members=1, lam=lam, eval_batch=1024, max_iter=50000, tolerance=1e-7))
            ok[key][i, rows] = np.array(seen)[D.argmin(1).cpu().numpy()] == y[rows]
        run([mean[c] for c in seen], .01, ('mean', 'static')); run([mean[c]@A[c] for c in seen], .01, ('mean', 'transported'))
        for b, l in grid:
            run([cone[b][c] for c in seen], l, (b, l, 'static')); run([cone[b][c]@A[c] for c in seen], l, (b, l, 'transported'))
        print('session', t, 'done', flush=True)
    sess = {k: np.nanmean(v, 1)*100 for k, v in ok.items()}
    score = lambda g, r=slice(None): np.mean([np.nanmean(ok[(*g, v)][:, r], 1).mean() for v in ('static', 'transported')])*100
    table = [dict(rays=b, lam=l, score=float(score((b, l))), **{f'{m}_{v}': float(f(sess[b, l, v])) for v in ('static', 'transported') for m, f in (('last', lambda z: z[-1]), ('avg10', np.mean))}) for b, l in grid]
    best = max(grid, key=score); rng = np.random.default_rng(0); gain = []; picks = {}
    for _ in range(500):
        r = rng.permutation(len(y)); u, w = r[:len(y)//2], r[len(y)//2:]; g = max(grid, key=lambda g: score(g, u)); picks[str(g)] = picks.get(str(g), 0)+1
        gain.append((score(g, u)-score(('mean',), u), score(g, w)-score(('mean',), w)))
    res = dict(sessions=SESSIONS, mean={v: sess['mean', v].tolist() for v in ('static', 'transported')}, mean_score=float(score(('mean',))), grid=table, best=best,
               best_minus_mean=float(score(best)-score(('mean',))), split_half=dict(gap_to_mean_on_chosen_half=float(np.mean(gain, 0)[0]), gap_to_mean_on_other_half=float(np.mean(gain, 0)[1]), picks=picks))
    with open(f'{out}/tune.json', 'w') as f: json.dump(res, f, indent=1)
    np.savez_compressed(f'{out}/correct.npz', **{str(k): v for k, v in ok.items()})
    for name in ('score', 'last_static', 'last_transported'):
        print(name, '(%), rows = rays, columns = lam', LAMS)
        for b in RAYS: print(f'{b:3d}', ' '.join(f"{next(g for g in table if (g['rays'], g['lam']) == (b, l))[name]:6.2f}" for l in LAMS))
    print('mean: score', round(res['mean_score'], 2), 'last', {v: round(float(sess['mean', v][-1]), 2) for v in ('static', 'transported')})
    print('best', best, 'minus mean', res['best_minus_mean'], res['split_half'])


if __name__ == '__main__':
    main()
