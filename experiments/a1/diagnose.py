"""Why do cones trail class means on ImageNet-A but not ImageNet-R? Final session, transported memories, seed 1993.

Only the images used to build the class memories (means and rays) are subsampled; router, metric L and ridge maps stay
those of the full run, so a condition changes nothing but the number of images per class memory.
Usage: python -m experiments.a1.diagnose
"""
import json
import os

import numpy as np
import torch

from experiments.a1.common import RESEARCH, paths
from utils import cones as M

LAMS = (.01, 1.); REPEATS = 3; UNIFORM = (2, 5, 10, 20, 40)


def load(ds):
    cache, _, _ = paths(ds, 1993)
    with open(f'{cache}/meta.json') as f: m = json.load(f)
    return cache, m, np.bincount(m['y_train'], minlength=200)


def boot(diff, n=2000):
    w = np.random.default_rng(0).integers(len(diff), size=(n, len(diff))); return [round(float(v), 2) for v in (100*diff.mean(), *np.percentile(100*diff[w].mean(1), [2.5, 97.5]))]


def main():
    counts = {d: load(d)[2] for d in ('imageneta', 'imagenetr')}; res = {}
    for ds in ('imageneta', 'imagenetr'):
        cache, meta, n = load(ds); a = meta['settings']; order = meta['class_order']; y = np.array(meta['y_test']); pos = {c: i for i, c in enumerate(order)}
        cond = {('full', 0): n.copy()}
        for r in range(REPEATS):
            for u in UNIFORM: cond[f'max {u} images', r] = np.minimum(n, u)
            if ds == 'imagenetr': cond['ImageNet-A class sizes', r] = np.minimum(n, np.random.default_rng(r).permutation(counts['imageneta']))
        S = 0.; cnt = 0; A = {}; mem = {k: ({}, {}) for k in cond}; spread = {}; opt = M.Options(members=1); I = torch.eye(768, dtype=torch.double)
        for t in range(1, 101):
            d = torch.load(f'{cache}/task_{t:03d}.pt'); x = M.normalize(d['new'].double()); yt = d['y']
            if t > 1:
                W = M.ridge(M.normalize(d['old'].double()), x, 1.); A = {c: m@W for c, m in A.items()}; S = W.T@S@W
            s, k_ = M.scatter(x, yt, d['classes']); S = S+s; cnt += k_; L = M.metric(S, cnt, a['shrinkage'])
            for c in d['classes']:
                A[c] = I; z = x[yt == c]; wz = M.normalize(z@L)
                if len(z) > 1: g = wz@wz.T; spread[c] = float((g.sum()-len(z))/(len(z)*(len(z)-1)))
                for key, size in cond.items():
                    sub = z if size[c] >= len(z) else z[torch.as_tensor(np.random.default_rng([key[1], c]).permutation(len(z))[:size[c]])]
                    mem[key][0][c] = sub.mean(0, keepdim=True)
                    mem[key][1][c] = M.build_cones(sub, torch.full((len(sub),), c), [c], L, a['budget'], a['router_rank'], a['seed'], opt)[0].double()
        q = M.normalize(d['test'].double()).cuda(); rows = d['test_rows'].numpy(); yy = y[rows]; Lc = L.cuda(); out = {}; keep = {}
        for key in cond:
            P = {}
            for name, i, lam in [('mean', 0, .01)]+[(f'cone{l:g}', 1, l) for l in LAMS]:
                D = M.score(q, [[(mem[key][i][c]@A[c]).cuda() for c in order]], Lc, M.Options(members=1, lam=lam, eval_batch=1024, max_iter=50000))
                P[name] = np.array(order)[D.argmin(1).cpu().numpy()]
            keep.setdefault(key[0], []).append(P)
        print(f'\n##### {ds}: train images per class: min {n.min()}, quartiles {np.percentile(n, [25, 50, 75])}, max {n.max()}; mean whitened cosine between images of a class {np.mean(list(spread.values())):.3f}')
        print('condition | mean acc | cone-mean lam .01 [CI] | cone-mean lam 1 [CI]   (points, averaged over subsamples)')
        for k, ps in keep.items():
            f = lambda m: np.mean([(p[m] == yy).astype(float) for p in ps], 0); out[k] = dict(mean=100*f('mean').mean(), **{f'cone{l:g}': boot(f(f'cone{l:g}')-f('mean')) for l in LAMS})
            print(k, '|', round(out[k]['mean'], 2), '|', out[k]['cone0.01'], '|', out[k]['cone1'])
        p = keep['full'][0]; edges = np.unique(np.r_[0, np.percentile(n, [25, 50, 75]), n.max()]); out['bins'] = []
        print('full run by class size: images/class | test images | mean acc | gaps | predictions per true test image (mean, cone.01, cone1)')
        for lo, hi in zip(edges[:-1], edges[1:]):
            cl = np.flatnonzero((n > lo) & (n <= hi)); m = np.isin(yy, cl); e = dict(range=[int(lo)+1, int(hi)], test=int(m.sum()), mean=round(100*float((p['mean'] == yy)[m].mean()), 2),
                **{k: boot((p[k] == yy)[m].astype(float)-(p['mean'] == yy)[m]) for k in ('cone0.01', 'cone1')}, share=[round(float(np.isin(p[k], cl).sum()/m.sum()), 3) for k in p]); out['bins'].append(e); print(e)
        for k in ('cone0.01', 'cone1'):
            lost = (p['mean'] == yy) & (p[k] != yy); won = (p['mean'] != yy) & (p[k] == yy)
            print(k, 'lost', lost.sum(), 'won', won.sum(), '| lost images went to a class with more train images:', round(float((n[p[k][lost]] > n[yy[lost]]).mean()), 3), '| won images came from a bigger class:', round(float((n[yy[won]] > n[p['mean'][won]]).mean()), 3))
        res[ds] = out
    with open(f'{RESEARCH}/logs/phaseA1/diagnose.json', 'w') as f: json.dump(res, f, indent=1)
    print('FINISHED')


if __name__ == '__main__':
    main()
