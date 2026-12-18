"""Cones vs means with the ray count controlled, on finished 100-task trajectories (shared transported metric).

all12    up to 12 rays, all classes (the original setting; small classes get fewer rays)
equal2   exactly 2 rays for every class, all classes (2 = smallest ImageNet-A class)
equal12  exactly 12 rays, only classes with >= 12 training images, as candidates and as test images, for means too
Scored at every 10th session. Usage: python -m experiments.a1.equal_rays imageneta:1993 ...
"""
import json
import os
import sys

import numpy as np
import torch

from experiments.a1.common import RESEARCH, paths
from experiments.a1.diagnose import boot
from utils import cones as M

SESSIONS = tuple(range(10, 101, 10)); LAMS = (.01, 1.)


def one(ds, seed):
    cache, _, logs = paths(ds, seed)
    with open(f'{cache}/meta.json') as f: meta = json.load(f)
    a = meta['settings']; order = meta['class_order']; inc = a['increment']; y = np.array(meta['y_test']); n = np.bincount(meta['y_train'], minlength=200); big = n >= 12
    S = 0.; cnt = 0; A = {}; mean = {}; cone = {2: {}, 12: {}}; base = M.Options(members=1); I = torch.eye(768, dtype=torch.double); acc = {}; last = {}
    for t in range(1, 101):
        d = torch.load(f'{cache}/task_{t:03d}.pt'); x = M.normalize(d['new'].double()); yt = d['y']
        if t > 1:
            W = M.ridge(M.normalize(d['old'].double()), x, 1.); A = {c: m@W for c, m in A.items()}; S = W.T@S@W
        s, k_ = M.scatter(x, yt, d['classes']); S = S+s; cnt += k_; L = M.metric(S, cnt, a['shrinkage'])
        for c in d['classes']:
            A[c] = I; z = x[yt == c]; mean[c] = z.mean(0, keepdim=True)
            for k in cone:
                cone[k][c] = M.build_cones(z, yt[yt == c], [c], L, k, a['router_rank'], a['seed'], base)[0].double(); assert len(cone[k][c]) == min(k, n[c])
        if t not in SESSIONS: continue
        seen = np.array(order[:t*inc]); rows = d['test_rows'].numpy(); yy = y[rows]; q = M.normalize(d['test'].double()).cuda(); Lc = L.cuda(); col = np.flatnonzero(big[seen]); m = big[yy]
        for u in ('static', 'transported'):
            for name, mem, lam in [('mean', mean, .01)]+[(f'cone{k}_lam{l:g}', cone[k], l) for k in cone for l in LAMS]:
                D = M.score(q, [[(mem[c]@A[c] if u == 'transported' else mem[c]).cuda() for c in seen]], Lc, M.Options(members=1, lam=lam, eval_batch=1024, max_iter=50000)).cpu().numpy()
                hits = {'all': (seen[D.argmin(1)] == yy).astype(float), 'big': (seen[col][D[:, col].argmin(1)] == yy)[m].astype(float)}
                for g, h in hits.items(): acc.setdefault(f'{g}|{name}|{u}', []).append(100*h.mean()); last[f'{g}|{name}|{u}'] = h
    with open(f'{logs}/results.json') as f: ref = json.load(f)['policies']['shared_transported']['variants']
    for u in ('static', 'transported'):   # must reproduce evaluate.py
        assert abs(acc[f'all|mean|{u}'][-1]-100*ref[f'mean_{u}']['last']) < 1e-6 and abs(acc[f'all|cone12_lam0.01|{u}'][-1]-100*ref[f'cone_{u}']['last']) < 1e-6
    gap = {}
    for label, g, k in (('all12', 'all', 12), ('equal2', 'all', 2), ('equal12', 'big', 12)):
        for l in LAMS:
            for u in ('static', 'transported'): gap[f'{label}|lam{l:g}|{u}'] = boot(last[f'{g}|cone{k}_lam{l:g}|{u}']-last[f'{g}|mean|{u}'])
    return dict(classes_with_12=int(big.sum()), test_all=len(y), test_big=int(big[y].sum()), last={k: v[-1] for k, v in acc.items()}, avg10={k: float(np.mean(v)) for k, v in acc.items()}, gap_last=gap)


def main():
    path = f'{RESEARCH}/logs/phaseA1/equal_rays.json'; res = {}
    for job in sys.argv[1:]:
        ds, seed = job.split(':'); r = res[job] = one(ds, int(seed)); print('#####', job, {k: r[k] for k in ('classes_with_12', 'test_all', 'test_big')})
        for k in r['last']: print('  ', k, round(r['last'][k], 2), round(r['avg10'][k], 2))
        for k, v in r['gap_last'].items(): print('   gap', k, v)
        sys.stdout.flush()
        with open(path+'.tmp', 'w') as f: json.dump(res, f, indent=1)
        os.replace(path+'.tmp', path)
    print('FINISHED')


if __name__ == '__main__':
    main()
