"""Development only: expected precision of the primary contrasts, and how well each B image is fitted by its own class's two rays."""
import json
import sys

import numpy as np
import torch

from experiments.a1 import core
from experiments.a3.score import METHODS, MEMS, OUT, auroc, build, negatives, run
from utils import cones as M

S = json.load(open(f'{OUT}/controlled_settings.json')); z = torch.load(f"{OUT}/stim_dev_80_0_L{S['level']}.pt", weights_only=False); st = lambda sp, m: tuple(S['settings'][f'{sp}|{m}']); rng = np.random.default_rng(0)
pair = {int(o): int(p) for o, p in zip(z['obj'], z['pair'])}; fam = np.arange(80) % 4; draws = np.concatenate([rng.choice(np.flatnonzero(fam == f), (2000, 20)) for f in range(4)], 1)


def by_pair(d, y): ok = d.argmin(1) == y; p = np.array([pair[int(c)] for c in y]); return 100*np.bincount(p, ok, 80)/np.bincount(p, minlength=80)


def ci(v): b = v[draws].mean(1); return f'{v.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]'


X = 'Minimal SoftHull'
for sp in ('vit', 'linear', 'tone'):
    print(f'\n{sp}\n| contrast (memory) | on mixtures (G_comp) | on ordinary (G_ord) | Delta_comp |\n|---|---|---|---|')
    for mem, bs in (('balanced', ('class mean', 'soft', 'subspace', 'convex', 'affine', 'SoftHull, uniform', 'original SoftHull')), ('unbalanced', ('SoftHull, uniform',))):
        r = run(z, sp, mem, 0, [(m, st(sp, m)) for m in (X, *bs)], splits=('A', 'B')); acc = {m: {s: by_pair(*v) for s, v in d.items()} for (m, _), d in r.items()}
        for b in bs: c, o = (acc[X][s]-acc[b][s] for s in 'BA'); print(f'| minus {b} ({mem}) | {ci(c)} | {ci(o)} | {ci(c-o)} |')
    print('outsider rejection, AUROC ordinary / mixture:', {m: tuple(round(auroc(n[a], n[b]), 1) for a, b in (('A', 'EA'), ('B', 'EB'))) for m in (X, 'soft', 'subspace', 'class mean') for n in [negatives(z, sp, 'balanced', 0, m, st(sp, m))]})
    for wh in (True, False):
        Q, L, mm = build(z, sp, 'balanced', 0, wh); q = M.normalize(Q@L); G = torch.stack([M.normalize(r@L) for r, _ in mm[2]]); out = {}
        for s in 'AB':
            i = np.flatnonzero(z['set'] == s); g = G[torch.as_tensor(z['obj'][i], device=G.device)]; b = torch.einsum('nd,nkd->nk', q[i], g); a = torch.linalg.solve(g@g.transpose(1, 2)+1e-10*torch.eye(2, device=G.device, dtype=G.dtype), b[..., None])[..., 0]
            res = 1-(a*b).sum(1); near = 1-b.amax(1).clamp_min(0)**2; out[s] = f'two-ray residual {res.mean():.3f}, one-ray {near.mean():.3f}, both coefficients > 0: {100*(a > 0).all(1).double().mean():.0f}%'
        print('whitened' if wh else 'not whitened', '| own class |', out)
