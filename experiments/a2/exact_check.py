"""Phase 3, agreement on real features: exact K <= 2 solver (float64 and float32) against the iterative solver, the NNLS reference
and the predictions saved in A1. Final session, seed 1993, transported memories, every test query and every class."""
import json
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2 import engine as E

REGS = [('none', 0.), ('l2', .01), ('l2', 1.), ('kl2', .01), ('kl2', 1.), ('ew', .01/12), ('ew', 1/12), ('l1', .01)]
A1KEY = {('none', 0.): 'g|cone|{K}|none|0', ('l2', .01): 'g|cone|{K}|l2|0.01', ('l2', 1.): 'g|cone|{K}|l2|1', ('kl2', .01): 'g|cone|{K}|kl2|0.01', ('kl2', 1.): 'g|cone|{K}|kl2|1', ('l1', .01): 'g|cone|{K}|l1|0.01'}


def main(ds):
    m = E.final_memory(ds, 1993); L = m['L'].to(core.DEV); o = np.array(m['order']); y = m['y']; t0 = time.time(); rows = []
    a1 = np.load(f'{core.RESEARCH}/logs/phaseA1/attribution/geometry_{ds}_1993_t100.npz'); s = E.WScorer(m['test'], L, chunk=1024); q = s.q
    for K in (1, 2):
        mem = [(r.to(core.DEV), E.weights(n)) for r, n in zip(m['rays'][K], m['counts'][K])]; s.prepare(mem); assert len(s.groups) == 1, 'mixed ray counts'; _, G, w = s.groups[0]
        for reg, lam in REGS:
            ex64 = E.Exact(G, w, reg, lam, torch.float64); ex32 = E.Exact(G, w, reg, lam, torch.float32)
            v64, a64 = ex64.solve(q, coef=True); v32 = ex32.solve(q).double(); s.worst = 0.; D = s.dist(reg, lam, tol=1e-10, exact=False)-1; it = s.worst
            p64, p32, pit = (o[x.argmin(0).cpu().numpy()] for x in (v64, v32, D.T))
            r = dict(dataset=ds, K=K, reg=reg, lam=lam, queries=len(y), classes=len(o), max_abs_vs_iterative=float((v64-D.T).abs().max()), iterative_worst_kkt=it,
                     max_abs_float32_vs_float64=float((v32-v64).abs().max()), pred_disagree_float64_vs_iterative=int((p64 != pit).sum()), pred_disagree_float32_vs_float64=int((p32 != p64).sum()),
                     accuracy_float64=float(100*(p64 == y).mean()), accuracy_float32=float(100*(p32 == y).mean()))
            key = A1KEY.get((reg, lam), '').format(K=K)
            if key in a1: r['pred_disagree_vs_A1_saved'] = int((a1[key][-1] != p64).sum())
            if reg != 'l1':   # NNLS reference on every query and class (CPU)
                vr = np.empty((len(o), len(y))); ar = np.empty((len(o), len(y), K)); qc = q.cpu()
                for c in range(len(o)): vr[c], ar[c] = E.reference(G[c], w[c], qc, reg, lam)
                r['max_abs_vs_nnls'] = float(np.abs(v64.cpu().numpy()-vr).max()); r['pred_disagree_vs_nnls'] = int((o[vr.argmin(0)] != p64).sum())
                if lam > 0: r['max_abs_coef_vs_nnls'] = float(np.abs(a64.cpu().numpy()-ar).max())
            rows.append(r); print(ds, K, reg, lam, {k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in r.items() if k not in ('dataset', 'K', 'reg', 'lam', 'queries', 'classes')}, f'{time.time()-t0:.0f}s', flush=True)
    with open(f'{E.OUT}/exact_check_{ds}.json', 'w') as f: json.dump(rows, f, indent=1)
    print('DONE', ds, f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main(sys.argv[1])
