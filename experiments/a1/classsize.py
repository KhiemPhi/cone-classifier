"""Step 4: class-size interventions. Only the images behind the class memories (mean and rays) are subsampled; router, ridge maps,
metric and test images stay those of the full run. Draws 0-2 of seed 1993 repeat diagnose.py. Final session, transported memories.
Keys: COND|draw|MEMORY with COND full, max10/20/40, Asizes (ImageNet-A's 200 class sizes, randomly assigned, capped at the class size).
"""
import os
import sys
import time

import numpy as np

from experiments.a1 import core
from experiments.a1.geometry import OUT

DRAWS = 5; CAPS = (10, 20, 40)


def main():
    ds, seed, T = sys.argv[1].split(':'); run = core.Run(ds, int(seed), int(T)); nA = core.Run('imageneta', 1993).n; t0 = time.time(); s0 = run.a['seed']
    size = {('full', 0): run.n.copy()}
    for r in range(DRAWS):
        for u in CAPS: size[f'max{u}', r] = np.minimum(run.n, u)
        size['Asizes', r] = np.minimum(run.n, np.random.default_rng(r).permutation(nA))
    def build(c, x, Ltr, Lst):
        out = []
        for key, n in size.items():
            sub = x if n[c] >= len(x) else x[np.random.default_rng([key[1], c]).permutation(len(x))[:n[c]]]
            r = core.rays(sub, Ltr, (2, 12), s0+c); out += [((*key, 'mean'), sub.mean(0, keepdim=True)), ((*key, 2), r[2]), ((*key, 12), r[12])]
        return out
    for t, d, Ltr, Lst, bank in core.replay(run, build): pass
    s = core.Scorer(d['test'], Ltr); pred = {}
    for c, r in size:
        pred[f'{c}|{r}|mean'] = s.prepare(bank.get((c, r, 'mean'), run.order)).pred(run.order, 'nearest')
        for K in (2, 12):
            s.prepare(bank.get((c, r, K), run.order))
            for lam in (.01, 1.): pred[f'{c}|{r}|cone{K}|{lam:g}'] = s.pred(run.order, 'cone', lam)
            pred[f'{c}|{r}|nearest{K}'] = s.pred(run.order, 'nearest')
    os.makedirs(OUT, exist_ok=True); np.savez_compressed(f'{OUT}/classsize_{ds}_{seed}_t{T}.npz', y=run.y, **pred); print('DONE', sys.argv[1], 'classsize', f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
