"""Round 2 of PLAN.md. round2.py run DATASET:SEED | round2.py dev"""
import os
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.engine import WScorer, rays_w, weights
from experiments.explore.explore import KS, OUT, unit

DEV = core.DEV; LAM = (.03, .1, .3, 1., 3.); KAP = (0, 5, 10); TAU = (.01, .03, .05, .1); ETA = (.25, .5, .75)


def centred(G, w, q, lam, signed):
    """Objective for every class (C) and query (B); P = H + lam (diag(1/w) - 11')."""
    P = G@G.transpose(1, 2)+lam*(torch.diag_embed(1/w)-1); c = torch.einsum('bd,ckd->cbk', q, G)
    if signed: a, res = core.solve(P, c, 'cone', 1e-7)
    else: a = torch.linalg.solve(P+1e-9*torch.eye(P.shape[-1], dtype=P.dtype, device=DEV), c.transpose(1, 2)).transpose(1, 2); res = 0.
    return 1+((a@P)*a).sum(-1)-2*(a*c).sum(-1), res


def run(job):
    ds, seed = job.split(':'); f = f'{OUT}/cv2_{ds}_{seed}.npz'
    if os.path.exists(f): print('exists', f); return
    r0 = core.Run(ds, int(seed)); F = torch.load(f'{r0.cache}/train_under_100.pt'); y = r0.ytr; rng = np.random.default_rng(0); fold = np.empty(len(y), int); hit = {}; t0 = time.time(); o = r0.order; worst = 0.
    for c in np.unique(y): r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(5)) % 5
    pos = np.empty(200, int); pos[o] = np.arange(200)
    for k in range(5):
        cnt = {}; val = np.flatnonzero(fold == k); yy = torch.as_tensor(pos[y[val]], device=DEV)
        def build(c, x, Ltr, Lst):
            r, _ = rays_w(x, Ltr, KS, r0.a['seed']+c)
            for K, (_, n) in r.items(): cnt[K, c] = n
            return [('mean', unit(x.mean(0, keepdim=True), Ltr))]+[(K, unit(v, Ltr)) for K, (v, _) in r.items()]
        for t, d, L, _, bank in core.replay(r0, build, fit=fold != k): pass
        def put(key, D): hit.setdefault(key, np.zeros(len(y), bool))[val] = (D.argmin(1) == yy).cpu().numpy()
        sq = lambda cos: 1-cos.clamp_min(0)**2; mean = bank.get('mean', o); Dm = sq(1-core.Scorer(F[val], L).prepare(mean).dist('nearest')); put('mean', Dm)
        for K in KS:
            for kap in KAP:
                w = [weights(cnt[K, c]) for c in o]; rays = [cnt[K, c].to(DEV)[:, None]*r+kap*m for c, r, m in zip(o, bank.get(K, o), mean)]; s = WScorer(F[val], L).prepare(list(zip(rays, w))); S = {}
                for tau in TAU:
                    D = torch.empty(len(val), 200, dtype=torch.double, device=DEV)
                    for ix, G, ww in s.groups: D[:, ix] = sq(tau*torch.logsumexp(torch.einsum('nd,ckd->nck', s.q, G)/tau+ww.log()[None], -1))
                    S[tau] = D; put(f'soft|{K}|{kap}|{tau}|0', D)
                    for e in ETA: put(f'soft|{K}|{kap}|{tau}|{e}', (1-e)*D+e*Dm)
                for lam in LAM:
                    for nm in ('cone', 'subspace'):
                        D = torch.empty(len(val), 200, dtype=torch.double, device=DEV)
                        for ix, G, ww in s.groups:
                            for lo in range(0, len(val), 2048): v, res = centred(G, ww, s.q[lo:lo+2048], lam, nm == 'cone'); worst = max(worst, res); D[lo:lo+2048, ix] = v.T
                        put(f'{nm}|{K}|{kap}|{lam}', D)
                        for tau in TAU:
                            for e in ETA: put(f'{nm}+soft|{K}|{kap}|{lam}|{tau}|{e}', (1-e)*D+e*S[tau])
            print(job, 'fold', k+1, 'K', K, f'{time.time()-t0:.0f}s worst {worst:.1e}', flush=True)
    assert worst < 1e-5; np.savez_compressed(f, y=y, keys=np.array(list(hit)), hits=np.packbits(np.stack(list(hit.values())), axis=1), seconds=time.time()-t0); print('DONE', job, len(hit), flush=True)


def dev():
    from experiments.explore.summary import ci
    ld = lambda f: (lambda z: (z['y'], dict(zip(z['keys'].tolist(), np.unpackbits(z['hits'], axis=1, count=len(z['y'])).astype(float)))))(np.load(f))
    R = []
    for d in ('imageneta', 'imagenetr'):
        y, a = ld(f'{OUT}/cv_{d}_1993.npz'); y2, b = ld(f'{OUT}/cv2_{d}_1993.npz'); assert (y == y2).all() and (a['mean'] == b['mean']).all(); R.append((y, {**{'r1|'+k: v for k, v in a.items()}, **{'r2|'+k: v for k, v in b.items()}}))
    m = {k: np.mean([100*h[k].mean() for _, h in R]) for k in R[0][1]}; P = {}
    for nm, pre in (('soft, rounds 1-2', ('r1|soft', 'r2|soft')), ('subspace, rounds 1-2', ('r1|subspace', 'r2|subspace|')), ('SoftHull, round 1', ('r1|hull',)), ('SoftHull, centred', ('r2|cone|',)), ('subspace + soft', ('r2|subspace+soft',)), ('SoftHull centred + soft', ('r2|cone+soft',))):
        ks = [k for k in m if k.startswith(pre)]; b = max(ks, key=m.get); P[nm] = b; print(f'{nm:26s} {m[b]:.2f}  A {100*R[0][1][b].mean():.2f} R {100*R[1][1][b].mean():.2f} of {len(ks)}  {b}')
    for a in ('SoftHull, centred', 'SoftHull centred + soft'):
        for b in ('soft, rounds 1-2', 'subspace, rounds 1-2', 'subspace + soft'): print(f'{a} minus {b}:', *(ci(y, h[P[a]]-h[P[b]]) for y, h in R))


if __name__ == '__main__':
    dev() if sys.argv[1] == 'dev' else [run(j) for j in sys.argv[2:]]
