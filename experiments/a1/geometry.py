"""Steps 2, 3, 5 and the regulariser grid on one trajectory: predictions of every memory at 20/40/60/80/100 % of the tasks.

Keys: mean|vec-V|met-M and cone12|build-B|vec-V|met-M (V, M, B in {tr, st}: transported or static vectors / scatter used for scoring /
scatter used when the rays were built); g|KIND|K|REG|LAM on transported vectors and scatters (nearest and soft: REG = '-', LAM = tau).
--cv: 5-fold CV over training images, final router only (needs train_under_<T>.pt from train_features.py).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from experiments.a1 import core

KS = (1, 2, 4, 8, 12, 24); LAMS = (.01, .1, 1.); TAUS = (.01, .03, .1, .3, 1.)
OUT = f'{core.RESEARCH}/logs/phaseA1/attribution'


def configs():
    for K in KS:
        yield 'nearest', K, '-', 0.
        for tau in TAUS: yield 'soft', K, '-', tau
        for kind in ('subspace', 'affine', 'cone', 'convex'):
            yield kind, K, 'none', 0.
            for lam in LAMS: yield kind, K, 'l2', lam
        for reg in ('kl2', 'l1', 'l1sq'):
            for lam in LAMS: yield 'cone', K, reg, lam


def grid(scorer, bank, seen, put):
    for K in KS:
        scorer.prepare(bank.get(f'r{K}', seen))
        for kind, k, reg, lam in configs():
            if k == K: put(f'g|{kind}|{K}|{reg}|{lam:g}', scorer.pred(seen, kind, lam, reg))


def main():
    p = argparse.ArgumentParser(); p.add_argument('job'); p.add_argument('--cv', action='store_true'); o = p.parse_args()
    ds, seed, T = o.job.split(':'); run = core.Run(ds, int(seed), int(T)); t0 = time.time(); os.makedirs(OUT, exist_ok=True); s0 = run.a['seed']
    def build(c, x, Ltr, Lst):
        r = core.rays(x, Ltr, KS, s0+c); return [('mean', x.mean(0, keepdim=True))]+[(f'r{k}', v) for k, v in r.items()]+([] if o.cv else [('st12', core.rays(x, Lst, [12], s0+c)[12])])
    worst = 0.
    if o.cv:
        F = torch.load(f'{run.cache}/train_under_{run.T:03d}.pt'); y = run.ytr; rng = np.random.default_rng(0); fold = np.empty(len(y), int); pred = {}
        for c in np.unique(y): r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(5)) % 5
        for k in range(5):
            for t, d, Ltr, Lst, bank in core.replay(run, build, fit=fold != k): pass
            val = np.flatnonzero(fold == k); s = core.Scorer(F[val], Ltr)
            def put(key, v): pred.setdefault(key, np.full(len(y), -1, np.int16))[val] = v
            put('mean|vec-tr|met-tr', s.prepare(bank.get('mean', run.order)).pred(run.order, 'nearest')); grid(s, bank, run.order, put); worst = max(worst, s.worst); print(o.job, 'cv fold', k+1, f'{time.time()-t0:.0f}s', flush=True)
        np.savez_compressed(f'{OUT}/cv_{ds}_{seed}_t{T}.npz', y=y, fold=fold, **pred)
    else:
        pred = {}; act = {}
        for t, d, Ltr, Lst, bank in core.replay(run, build):
            if t not in run.sessions: continue
            i = run.sessions.index(t); seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy()
            def put(key, v): pred.setdefault(key, np.full((5, len(run.y)), -1, np.int16))[i, rows] = v
            for m, L in (('tr', Ltr), ('st', Lst)):
                s = core.Scorer(d['test'], L)
                for v in ('tr', 'st'):
                    put(f'mean|vec-{v}|met-{m}', s.prepare(bank.get('mean', seen, v == 'tr')).pred(seen, 'nearest'))
                    for b, name in (('tr', 'r12'), ('st', 'st12')): put(f'cone12|build-{b}|vec-{v}|met-{m}', s.prepare(bank.get(name, seen, v == 'tr')).pred(seen, 'cone', .01))
            s = core.Scorer(d['test'], Ltr); grid(s, bank, seen, put); worst = max(worst, s.worst)
            if t == run.T:   # active coefficients (> 1e-6) of the predicted and of all classes
                pos = {c: j for j, c in enumerate(seen)}; yy = torch.tensor([pos[c] for c in run.y[rows]], device=core.DEV)
                for K in KS:
                    s.prepare(bank.get(f'r{K}', seen)); sizes = [len(v) for v in bank.get(f'r{K}', seen)]
                    for kind, reg, lam in (('cone', 'none', 0.), ('cone', 'l2', .01), ('cone', 'l2', 1.), ('cone', 'l1', .01), ('convex', 'l2', .01), ('convex', 'none', 0.), ('subspace', 'l2', .01), ('affine', 'l2', .01)):
                        D, a = s.dist(kind, lam, reg, stats=True); a = a.double()
                        act[f'{kind}|{K}|{reg}|{lam:g}'] = dict(predicted=float(a.gather(1, D.argmin(1, keepdim=True)).mean()), true=float(a.gather(1, yy[:, None]).mean()), all=float(a.mean()), stored_rays=float(np.mean(sizes)), classes_below_K=int(sum(v < K for v in sizes)))
            print(o.job, 'session', t, f'{time.time()-t0:.0f}s', 'worst KKT', f'{worst:.1e}', flush=True)
        np.savez_compressed(f'{OUT}/geometry_{ds}_{seed}_t{T}.npz', y=run.y, sessions=np.array(run.sessions), **pred)
        with open(f'{OUT}/active_{ds}_{seed}_t{T}.json', 'w') as f: json.dump(act, f, indent=1)
    with open(f'{OUT}/{"cv" if o.cv else "geometry"}_{ds}_{seed}_t{T}.done', 'w') as f: json.dump(dict(seconds=time.time()-t0, worst_kkt=worst), f)
    print('DONE', o.job, 'cv' if o.cv else 'geometry', f'{time.time()-t0:.0f}s', 'worst KKT residual', f'{worst:.1e}')


if __name__ == '__main__':
    main()
