"""core.py against utils/cones.py, the stored predictions, and brute-force solutions. Exits non-zero on a mismatch."""
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from utils import cones as M

torch.manual_seed(0); G = M.normalize(torch.randn(3, 5, 8).double()+.7); q = M.normalize(torch.randn(40, 8).double()+.7); H = G@G.transpose(1, 2); b = torch.einsum('bd,ckd->cbk', q, G)
from scipy.optimize import minimize
for kind in ('subspace', 'affine', 'cone', 'convex'):
    for reg, lam in (('none', 0.), ('l2', .1), ('l1', .1), ('l1sq', .1), ('kl2', .1)):
        a, o, w = core.coefficients(H, b, kind, lam, reg); worst = 0.
        for c in range(3):
            for i in range(0, 40, 13):
                pen = dict(none=lambda z: 0, l2=lambda z: lam*z@z, kl2=lambda z: lam*5/12*z@z, l1=lambda z: lam*z.sum(), l1sq=lambda z: lam*z.sum()**2)[reg]; g, qq = G[c].numpy(), q[i].numpy()
                f = lambda z: ((qq-z@g)**2).sum()+pen(z)
                r = minimize(f, np.full(5, .2), method='SLSQP', bounds=[(0, None)]*5 if kind in ('cone', 'convex') else None, constraints=[dict(type='eq', fun=lambda z: z.sum()-1)] if kind in ('affine', 'convex') else (), options=dict(ftol=1e-14, maxiter=1000))
                worst = max(worst, abs(f(r.x)-float(1+o[c, i])))
        print(kind, reg, f'max |objective - SLSQP| {worst:.1e}'); assert worst < 1e-6
bad = 0
for ds, seed in (('imageneta', 1993), ('imagenetr', 1994), ('cub200', 1993)):
    run = core.Run(ds, seed); t0 = time.time(); ref = np.load(f'{run.logs}/predictions.npz'); same = []
    def build(c, x, Ltr, Lst): return [('mean', x.mean(0, keepdim=True)), ('tr', core.rays(x, Ltr, [12], run.a['seed']+c)[12]), ('st', core.rays(x, Lst, [12], run.a['seed']+c)[12])]
    for t, d, Ltr, Lst, bank in core.replay(run, build):
        if t not in (50, 100): continue
        seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy()
        for pol, L, nm in (('shared_transported', Ltr, 'tr'), ('shared_static', Lst, 'st')):
            s = core.Scorer(d['test'], L)
            for v, name, tr in (('mean_static', 'mean', 0), ('mean_transported', 'mean', 1), ('cone_static', nm, 0), ('cone_transported', nm, 1)):
                p = s.prepare(bank.get(name, seen, bool(tr))).pred(seen, 'cone'); same.append((t, pol, v, int((p != ref[f'{pol}__{v}__pred'][t-1, rows]).sum())))
    tot = sum(x[3] for x in same); bad = max(bad, tot/(len(rows)*len(same))); print(ds, seed, 'predictions that differ from evaluate.py:', tot, 'of about', len(rows)*len(same), [x for x in same if x[3]], f'{time.time()-t0:.0f}s', flush=True)
print('OK' if bad < 2e-3 else 'MISMATCH'); sys.exit(bad >= 2e-3)
