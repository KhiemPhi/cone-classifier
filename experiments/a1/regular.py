"""Step 6: does the penalty depend on how a cone is written down? Final session, transported memories, cone scoring.

dup-all|m     every ray of every class repeated m times: the cone is unchanged, so any change comes from the penalty.
dup-half|r    a random half of the classes repeated 4 times (3 draws).
uneven|r      47 random classes keep only 2-11 rays, the counts of ImageNet-A's small classes; the others keep 12 (5 draws, as rays.py).
Penalties on a >= 0: none; l2 lam|a|^2; kl2 lam (K/12)|a|^2 (K = rays of the class); l1 lam sum(a); l1sq lam (sum a)^2.
"""
import os
import sys
import time

import numpy as np

from experiments.a1 import core
from experiments.a1.geometry import OUT

REGS = [('none', 0.)]+[(r, l) for r in ('l2', 'kl2', 'l1', 'l1sq') for l in (.01, .1, 1.)]


def main():
    ds, seed, T = sys.argv[1].split(':'); run = core.Run(ds, int(seed), int(T)); nA = core.Run('imageneta', 1993).n; small = nA[nA < 12]; t0 = time.time(); s0 = run.a['seed']
    few = []; half = []
    for r in range(5): g = np.random.default_rng(r); k = np.full(200, 12); k[g.choice(200, len(small), replace=False)] = g.permutation(small); few.append(k)
    for r in range(3): m = np.zeros(200, bool); m[np.random.default_rng(100+r).choice(200, 100, replace=False)] = True; half.append(m)
    ks = {c: sorted({12, *(int(k[c]) for k in few)}) for c in range(200)}
    def build(c, x, Ltr, Lst): return list(core.rays(x, Ltr, ks[c], s0+c).items())
    for t, d, Ltr, Lst, bank in core.replay(run, build): pass
    s = core.Scorer(d['test'], Ltr, chunk=1024); pred = {}; o = run.order; full = bank.get(12, o)
    cond = {f'dup-all|{m}': [v.repeat(m, 1) for v in full] for m in (1, 2, 4)}
    cond.update({f'dup-half|{r}': [v.repeat(4 if h[c] else 1, 1) for c, v in zip(o, full)] for r, h in enumerate(half)})
    cond.update({f'uneven|{r}': [bank.get(int(k[c]), [c])[0] for c in o] for r, k in enumerate(few)})
    for name, mem in cond.items():
        s.prepare(mem)
        for reg, lam in REGS: pred[f'{name}|{reg}|{lam:g}'] = s.pred(o, 'cone', lam, reg)
        print(sys.argv[1], name, f'{time.time()-t0:.0f}s', f'worst KKT {s.worst:.1e}', flush=True)
    os.makedirs(OUT, exist_ok=True); np.savez_compressed(f'{OUT}/regular_{ds}_{seed}_t{T}.npz', y=run.y, half=np.array(half), few=np.array(few), worst_kkt=s.worst, **pred); print('DONE', sys.argv[1], 'regular', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
