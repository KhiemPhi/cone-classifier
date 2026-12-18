"""Training-image CV of the PLAN.md design against equally upgraded rivals. Usage: explore.py DATASET:SEED ... (full grid), or
explore.py --picks DATASET:SEED ... (only the frozen settings of picks.json)."""
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.engine import WScorer, rays_w, weights
from utils import cones as M

DEV = core.DEV; OUT = f'{core.RESEARCH}/logs/explore'; KS = (2, 12); KAP = (0, 2, 5, 10, 20); LAM = (0., 1/12, 10/12); GAM = (0., .25, .5, .75, 1.); BET = (0., .5, 1., 2.)
TAU = (.01, .02, .03, .05, .07, .1, .15, .2, .3); SUB = (0., .01, .1, 1.)


def unit(v, L): return v/(v@L).norm(dim=1, keepdim=True)


def single(s, lam):
    """Best single-ray objective under the evidence penalty, every query and class."""
    out = torch.empty(len(s.q), s.C, dtype=torch.double, device=DEV)
    for ix, G, w in s.groups: out[:, ix] = 1-(torch.einsum('nd,ckd->nck', s.q, G).clamp_min(0)**2/(1+lam/w)[None]).amax(-1)
    return out


def main(job, only=None):
    need = lambda pre: only is None or any(k == pre or k.startswith(pre+'|') for k in only)
    ds, seed = job.split(':'); f = f'{OUT}/cv_{ds}_{seed}.npz'
    if os.path.exists(f): print('exists', f); return
    run = core.Run(ds, int(seed)); F = torch.load(f'{run.cache}/train_under_100.pt'); y = run.ytr; rng = np.random.default_rng(0); fold = np.empty(len(y), int); hit = {}; t0 = time.time(); o = run.order; oa = np.array(o)
    for c in np.unique(y): r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(5)) % 5
    for k in range(5):
        cnt = {}; val = np.flatnonzero(fold == k); pos = np.empty(200, int); pos[o] = np.arange(200); yy = torch.as_tensor(pos[y[val]], device=DEV)
        def build(c, x, Ltr, Lst):
            r, _ = rays_w(x, Ltr, KS, run.a['seed']+c)
            for K, (_, n) in r.items(): cnt[K, c] = n
            return [('mean', unit(x.mean(0, keepdim=True), Ltr))]+[(K, unit(v, Ltr)) for K, (v, _) in r.items()]
        for t, d, L, _, bank in core.replay(run, build, fit=fold != k): pass
        def put(key, D):
            if not need(key): return
            hit.setdefault(key, np.zeros(len(y), bool))[val] = (D.argmin(1) == yy).cpu().numpy()
        mean = bank.get('mean', o); put('mean', core.Scorer(F[val], L).prepare(mean).dist('nearest'))
        for K in KS:
            for kap in KAP:
                if not any(need(f'{z}|{K}|{kap}') for z in ('soft', 'subspace', 'hull')): continue
                w = [weights(cnt[K, c]) for c in o]; rays = [cnt[K, c].to(DEV)[:, None]*r+kap*m for c, r, m in zip(o, bank.get(K, o), mean)]; s = core.Scorer(F[val], L).prepare(rays); tag = f'{K}|{kap}'
                cos = [(ix, torch.einsum('nd,ckd->nck', s.q, G), torch.stack([w[i] for i in ix.tolist()]).to(DEV).log()) for ix, G in s.groups]
                for tau in TAU:
                    for nm in ('uniform', 'count'):
                        if not need(f'soft|{tag}|{nm}|{tau:g}'): continue
                        D = torch.empty(len(val), 200, dtype=torch.double, device=DEV)
                        for ix, b, lw in cos: D[:, ix] = -tau*torch.logsumexp(b/tau+(lw[None] if nm == 'count' else -np.log(b.shape[-1])), -1)
                        put(f'soft|{tag}|{nm}|{tau:g}', D)
                for lam in SUB:
                    if need(f'subspace|{tag}|{lam:g}'): put(f'subspace|{tag}|{lam:g}', s.dist('subspace', lam, 'l2'))
                ws = WScorer(F[val], L).prepare(list(zip(rays, w))); R = torch.cat(rays); own = torch.cat([torch.full((len(r),), i, device=DEV) for i, r in enumerate(rays)]); wr = WScorer(R, L).prepare(list(zip(rays, w)))
                for lam in LAM:
                    if not need(f'hull|{tag}|{lam:.4f}'): continue
                    dr = single(ws, lam); G = dr-ws.dist('ew', lam, 1e-7); nG = single(wr, lam)-wr.dist('ew', lam, 1e-7); nG[torch.arange(len(R), device=DEV), own] = 0; b = nG.sum(0)/(len(R)-torch.bincount(own, minlength=200)); assert float(G.min()) > -1e-5
                    for be in BET:
                        e = (G-be*b[None]).clamp_min(0)
                        for ga in GAM: put(f'hull|{tag}|{lam:.4f}|{ga}|{be}', dr-ga*e)
            print(job, 'fold', k+1, 'K', K, f'{time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(f, y=y, keys=np.array(list(hit)), hits=np.packbits(np.stack(list(hit.values())), axis=1), seconds=time.time()-t0); print('DONE', job, len(hit), 'settings', f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--picks':
        only = set(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'picks.json'))).values())
        for j in sys.argv[2:]: main(j, only)
    else:
        for j in sys.argv[1:]: main(j)
