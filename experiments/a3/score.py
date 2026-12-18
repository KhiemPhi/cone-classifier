"""Phase A3, controlled experiment: matched two-ray memories, one scoring entry point, development selection.

Usage: score.py select LEVEL    development objects only; writes OUT/controlled_settings.json
All methods of a run share the training images, the metric (shrinkage 0.5, as released) and the k-means rays (rank-8 subspace, K = 2)."""
import hashlib
import json
import os
import sys

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.engine import WScorer, rays_w, weights
from experiments.a3.stimuli import OUT
from utils import cones as M

DEV = core.DEV; SPACES = ('linear', 'tone', 'vit'); LAMS = (('none', 0.), ('l2', .01), ('l2', .1), ('l2', 1.))
EW = ('ew', 1/12)                                  # frozen Minimal SoftHull: K = 2, evidence weights, lam 1/12, exact solver
REF = ('l2', .01)                                  # frozen original SoftHull: K = 12
# method: (stored rays, grid of settings). Methods with one setting are frozen.
METHODS = {'class mean': ('mean', [('nearest',)]), 'nearest': (2, [('nearest',)]), 'soft': (2, [('soft', t) for t in (.01, .03, .1, .3)]), 'subspace': (2, [('subspace', *r) for r in LAMS]), 'affine': (2, [('affine', *r) for r in LAMS]),
           'convex': (2, [('convex', *r) for r in LAMS]), 'cone, no penalty': (2, [('none', 0.)]), 'SoftHull, uniform': (2, [('l2', x) for x in (.01, .1, 1.)]), 'Minimal SoftHull': (2, [EW]), 'Minimal SoftHull, tuned': (2, [('ew', x/12) for x in (.01, .1, 1., 10.)]), 'original SoftHull': (12, [REF])}
# memory condition: {training set: images used}; test splits (ordinary first)
MEMS = {'balanced': (dict(tr_v1l1=8, tr_v1l2=8), ('A', 'B', 'Ci', 'Ce')), 'unbalanced': (dict(tr_v1l1=12, tr_v1l2=4), ('A', 'B', 'Ci', 'Ce')), 'views': (dict(tr_v1l1=8, tr_v2l2=8), ('D0', 'D'))}


def build(z, space, mem, seed, whiten=True):
    """Rays, class means and metric from the training images of one memory condition."""
    want, _ = MEMS[mem]; keep = np.zeros(len(z['obj']), bool)
    for s, n in want.items(): keep |= (z['set'] == s) & (z['j'] < n)
    X = M.normalize(z[space].double()).to(DEV); y = torch.as_tensor(z['obj'], device=DEV); k = torch.as_tensor(keep, device=DEV); C = list(range(int(z['obj'].max())+1)); S, n = M.scatter(X[k], y[k], C); L = M.metric(S, n, .5) if whiten else torch.eye(X.shape[1], dtype=torch.double, device=DEV)
    st = {'mean': [], 2: [], 12: []}
    for c in C:
        x = X[k & (y == c)]; r, dropped = rays_w(x, L, (2, 12), seed+c); assert dropped == 0; st['mean'].append((x.mean(0, keepdim=True), np.ones(1)))
        for K in (2, 12): st[K].append((r[K][0], weights(r[K][1])))
    return X, L, st


def distances(q, L, stored, sc):
    """Queries x classes. Hulls: penalised squared residual; nearest / soft: one minus (soft) maximum cosine."""
    if sc[0] in ('ew', 'l2', 'none'): s = WScorer(q, L).prepare(stored); d = s.dist(sc[0], sc[1], 1e-7)
    else:
        s = core.Scorer(q, L).prepare([r for r, _ in stored])
        if sc[0] == 'nearest': d = s.dist('nearest')
        elif sc[0] == 'soft': d = s.dist('soft', sc[1])
        else: d = s.dist(sc[0], sc[2], sc[1])
    return d.cpu().numpy()


def run(z, space, mem, seed, settings, whiten=True, splits=None):
    """{(method, setting): {split: (distances, object)}}"""
    X, L, st = build(z, space, mem, seed, whiten); out = {}
    for m, sc in settings:
        out[m, sc] = {}
        for s in splits or MEMS[mem][1]: i = np.flatnonzero(z['set'] == s); out[m, sc][s] = (distances(X[i], L, st[METHODS[m][0]], sc), z['obj'][i])
    return out


def acc(d, y): return 100*float((d.argmin(1) == y).mean())


def auroc(g, e):
    """P(genuine distance < negative distance), ties count half."""
    from scipy.stats import rankdata
    r = rankdata(np.r_[g, e]); return 100*(1-(r[:len(g)].sum()-len(g)*(len(g)+1)/2)/(len(g)*len(e)))


def negatives(z, space, mem, seed, m, sc, whiten=True):
    """Distances to the target class: genuine images (A, B) and the out-of-gallery look-alike under the same lighting (EA, EB)."""
    r = run(z, space, mem, seed, [(m, sc)], whiten, ('A', 'B', 'EA', 'EB'))[m, sc]; return {k: d[np.arange(len(y)), y] for k, (d, y) in r.items()}


def select(level):
    z = torch.load(f'{OUT}/stim_dev_80_0_L{level}.pt', weights_only=False); assert z['obj'].max() == 159; res = {}; S = [(m, sc) for m, (_, g) in METHODS.items() for sc in g]
    for sp in SPACES:
        for mem in MEMS:
            for (m, sc), r in run(z, sp, mem, 0, S).items(): res[sp, m, sc, mem] = {s: acc(*v) for s, v in r.items()}
    pick = {}
    for sp in SPACES:
        for m, (_, g) in METHODS.items():
            f = {sc: np.mean([v for mem in MEMS for v in res[sp, m, sc, mem].values()]) for sc in g}; top = max(f.values()); ok = [sc for sc in g if f[sc] >= top-.1]; pick[f'{sp}|{m}'] = max(ok, key=lambda s: s[-1] if len(s) > 1 else 0)   # ties within 0.1: larger lam / tau
    txt = json.dumps(pick, sort_keys=True); json.dump(dict(level=int(level), settings=pick, hash=hashlib.sha1(txt.encode()).hexdigest()[:12], table=[[sp, m, list(sc), mem, v] for (sp, m, sc, mem), v in res.items()]), open(f'{OUT}/controlled_settings.json', 'w'), indent=1)
    print('hash', hashlib.sha1(txt.encode()).hexdigest()[:12])
    for sp in SPACES:
        print(f'\n{sp}: development accuracy at the selected setting (160 classes = 80 look-alike pairs, render seed 0)'); cols = [(mem, s) for mem in MEMS for s in MEMS[mem][1]]; print('| method | setting | '+' | '.join(f'{a[:5]} {b}' for a, b in cols)+' |')
        for m in METHODS: sc = pick[f'{sp}|{m}']; print(f'| {m} | {sc} | '+' | '.join(f'{res[sp, m, sc, a][b]:.1f}' for a, b in cols)+' |')


if __name__ == '__main__': select(sys.argv[2])
