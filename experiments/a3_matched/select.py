"""Settings of every scoring rule for each ray configuration, from saved training-image cross-validation only (no test file is opened).

Rule, the same for all methods: highest CV accuracy averaged over ImageNet-A and ImageNet-R (seed 1993, 100 tasks, 5 folds); an exact tie goes to the
earlier grid entry. Two datasets because evidence weights were never cross-validated on CUB-200. No tie margin: A2's margin (0.1 points, towards the
larger value) moved the soft multi-prototype to a temperature below its best CV score."""
import hashlib
import json
import os

import numpy as np

from experiments.a1.common import RESEARCH

LOGS = f'{RESEARCH}/logs'; OUT = f'{LOGS}/phaseA3m'; SEL = ('imageneta', 'imagenetr'); KS = (2, 12); LAM = (.01, .1, 1.); EWL = (.01/12, .1/12, 1/12, 10/12)
REG = [('none', 0.)]+[('l2', l) for l in LAM]
GRID = dict(nearest=[('-', 0.)], soft=[('-', t) for t in (.01, .03, .1, .3, 1.)], subspace=REG, affine=REG, convex=REG, uniform=REG, ew=[('ew', l) for l in EWL])


def cv(kind, K, reg, lam):
    r = []
    for d in SEL:
        if kind == 'ew': z = np.load(f'{LOGS}/phaseA2/cv1_{d}.npz'); p = z[json.dumps([['A', K], ['ew', lam]])]
        else: z = np.load(f'{LOGS}/phaseA1/attribution/cv_{d}_1993_t100.npz'); p = z[f"g|{'cone' if kind == 'uniform' else kind}|{K}|{reg}|{lam:g}"]
        r.append(100*float((p == z['y']).mean()))
    return r


if __name__ == '__main__':
    out = {}; tab = []
    for K in KS:
        for m, g in GRID.items():
            s = [cv(m, K, *c) for c in g]; j = int(np.argmax([round(np.mean(x), 9) for x in s])); out[f'{m}|{K}'] = list(g[j])
            for c, x in zip(g, s): tab.append(dict(method=m, K=K, reg=c[0], value=c[1], imageneta=x[0], imagenetr=x[1], mean=float(np.mean(x)), selected=c == g[j]))
            print(f'K={K:2d} {m:9s}', '  '.join(f"{c[0]}{c[1]:.3g}:{np.mean(x):.2f}{'*' if c == g[j] else ''}" for c, x in zip(g, s)))
        out[f'original|{K}'] = ['l2', .01]   # registered reference, never tuned
    os.makedirs(OUT, exist_ok=True); h = hashlib.sha1(json.dumps(out, sort_keys=True).encode()).hexdigest()[:12]
    json.dump(dict(settings=out, hash=h, table=tab), open(os.path.join(os.path.dirname(__file__), 'frozen_settings.json'), 'w'), indent=1); print('hash', h)
