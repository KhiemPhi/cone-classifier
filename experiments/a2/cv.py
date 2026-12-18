"""Training-image CV (PROTOCOL.md section 3): seed 1993, 100 tasks, A1's folds. Usage: cv.py STAGE DATASET, or cv.py select STAGE."""
import json
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.engine import OUT
from experiments.a2.policies import predict, replay

SEL = ('imageneta', 'imagenetr'); LAM = (.01, .1, 1.); EW = (.01/12, .1/12, 1/12, 10/12); TAU = (.01, .03, .1, .3); MS = (5, 10, 20, 40); KS = (1, 2, 4, 6, 8, 12)
PEN = [('none', 0.)]+[(r, l) for r in ('l2', 'kl2') for l in LAM]+[('ew', l) for l in EW]
SIMPLE = [('nearest',)]+[('soft', t) for t in TAU]+[('subspace', 'none', 0.)]+[('subspace', 'l2', l) for l in LAM]; REF = (('A', 12), ('l2', .01))


def grid(stage):
    if stage == 1: return [(('mean',), ('nearest',))]+[(m, s) for m in [('A', k) for k in KS]+[('B', m) for m in MS] for s in PEN+SIMPLE]
    s1 = json.load(open(f'{OUT}/select1.json')); out = []
    for reg in ('l2', 'ew'):
        mem, sc = s1[f'B {reg}']['arm']; out += [(('C', *sc, mem[1], g), tuple(sc)) for g in (0, .5, 1, 2)]+[(('D', *sc, mem[1], b), tuple(sc)) for b in (2, 4, 6)]
    return out


def main(stage, ds):
    run = core.Run(ds, 1993); F = torch.load(f'{run.cache}/train_under_100.pt'); y = run.ytr; rng = np.random.default_rng(0); fold = np.empty(len(y), int); t0 = time.time(); worst = 0.
    for c in np.unique(y): r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(5)) % 5
    arms = grid(stage); pred = {json.dumps(a): np.full(len(y), -1, np.int16) for a in arms}; K = {}
    for k in range(5):
        for t, d, L, bank, store in replay(run, [a[0] for a in arms if a[0][0] != 'mean'], fit=fold != k): pass
        val = np.flatnonzero(fold == k); mm = store['']; print(ds, 'fold', k+1, 'built', f'{time.time()-t0:.0f}s', flush=True)
        for mem, sc in arms: p, w = predict(F[val], L, mm.get(bank, mem, run.order), run.order, sc); pred[json.dumps((mem, sc))][val] = p; worst = max(worst, w, mm.worst)
        for mem in mm.mems: K[f'K|{k}|{json.dumps(mem)}'] = np.array([mm.K[mem][c] for c in range(200)])
        print(ds, 'fold', k+1, 'scored', f'{time.time()-t0:.0f}s worst KKT {worst:.1e}', flush=True)
    np.savez_compressed(f'{OUT}/cv{stage}_{ds}.npz', y=y, fold=fold, worst=worst, **pred, **K); print('DONE cv', stage, ds, f'{time.time()-t0:.0f}s')


def tup(a): return tuple(tup(x) if isinstance(x, list) else x for x in a)


def table(stage):
    z = {d: np.load(f'{OUT}/cv{stage}_{d}.npz') for d in SEL}; out = {}
    for a in grid(stage):
        j = json.dumps(a); acc = [100*float((z[d][j] == z[d]['y']).mean()) for d in SEL]
        K = 1. if a[0][0] == 'mean' else float(np.mean([np.minimum(z[d][f'K|{k}|{json.dumps(a[0])}'], np.bincount(z[d]['y'][z[d]['fold'] != k], minlength=200)).mean() for d in SEL for k in range(5)])); out[a] = dict(arm=a, per=acc, score=float(np.mean(acc)), vectors=K)
    return out


def pick(tab, f):
    """Highest mean accuracy; within 0.1 points of it, fewer stored vectors, then larger lam."""
    c = [v for a, v in tab.items() if f(*a)]; top = max(v['score'] for v in c); return min((v for v in c if v['score'] >= top-.1), key=lambda v: (round(v['vectors'], 3), -float(v['arm'][1][-1]) if len(v['arm'][1]) > 1 else 0, -v['score']))


def select(stage):
    t = table(1); hull = lambda r: (lambda m, s: s[0] == r); s = {}
    for r in ('l2', 'kl2', 'ew'):
        s[f'B {r}'] = pick(t, lambda m, q: m[0] == 'B' and q[0] == r); s[f'K12 {r}'] = pick(t, lambda m, q: m == ('A', 12) and q[0] == r); s[f'K2 {r}'] = pick(t, lambda m, q: m == ('A', 2) and q[0] == r)
    s['K2 soft'] = pick(t, lambda m, q: m == ('A', 2) and q[0] == 'soft')
    for n in ('soft', 'subspace'): s[f'B {n}'] = pick(t, lambda m, q: m[0] == 'B' and q[0] == n)
    s['mean'] = t[('mean',), ('nearest',)]; s['reference'] = t[REF]
    if stage == 1: json.dump(s, open(f'{OUT}/select1.json', 'w'), indent=1)
    else:
        t2 = table(2)
        for r in ('l2', 'ew'):
            s[f'C {r}'] = pick(t2, lambda m, q: m[0] == 'C' and q[0] == r)
            for b in (2, 4, 6): s[f'D{b} {r}'] = pick(t2, lambda m, q: m[0] == 'D' and m[-1] == b and q[0] == r); s[f'U{b} {r}'] = t[('A', b), tuple(s[f'B {r}']['arm'][1])]
        ad = {'8': 'B l2', '9': 'C l2', '10B': 'B ew', '10C': 'C ew'}; top = max(s[v]['score'] for v in ad.values()); s['best adaptive'] = dict(name=min((v for v in ad.values() if s[v]['score'] >= top-.1), key=lambda v: (round(s[v]['vectors'], 3), -s[v]['score'])))
        json.dump(s, open(f'{OUT}/selected.json', 'w'), indent=1); t = {**t, **t2}
    json.dump([dict(v) for v in sorted(t.values(), key=lambda v: -v['score'])], open(f'{OUT}/cv_table{stage}.json', 'w'), indent=1)
    for k, v in s.items(): print(k, v if 'name' in v else (v['arm'], [round(x, 2) for x in v['per']], round(v['score'], 2), round(v['vectors'], 2)))


if __name__ == '__main__':
    select(int(sys.argv[2])) if sys.argv[1] == 'select' else main(int(sys.argv[1]), sys.argv[2])
