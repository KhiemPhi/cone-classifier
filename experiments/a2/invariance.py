"""Phase 2: does the score change when a cone is written with duplicated generators? Synthetic problems (NNLS reference, exact) and
real final-session memories (12 rays, seed 1993, transported). Writes OUT/invariance_<name>.json (+ .npz predictions).

Conditions (support weights follow the copies; `equal` gives each of m copies w/m, `unequal` a Dirichlet split of w):
  base; all-xM equal (M = 2, 4, 8); all-x4 unequal; sel-xM equal (a random half of every class's rays); sel-x4 unequal;
  classes-x4 (all rays of a random half of the classes, as A1); perturb-E (all-x2 equal, copies moved by relative noise E);
  support-x2 (sel-x2 with every copy keeping the full count: the total support of those directions doubles);
  uniform (same rays, uniform weights).
"""
import json
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2 import engine as E

REGS = [('none', 0.), ('l2', .01), ('l2', 1.), ('kl2', .01), ('kl2', 1.), ('ew', .01/12), ('ew', 1/12), ('l1', .01), ('l1', .1)]
CONDS = ['base', 'all-x2', 'all-x4', 'all-x8', 'all-x4u', 'sel-x2', 'sel-x4', 'sel-x8', 'sel-x4u', 'classes-x4', 'perturb-1e-06', 'perturb-0.001', 'perturb-0.01', 'support-x2', 'uniform']


def transform(rays, w, cond, seed):
    """rays: list of K x d, w: list of K weights (sum 1). Returns new lists and the mask of altered classes."""
    g = np.random.default_rng(seed); R, W, alt = [], [], []
    half = g.choice(len(rays), len(rays)//2, replace=False) if cond == 'classes-x4' else None
    for i, (r, v) in enumerate(zip(rays, w)):
        K = len(r); v = torch.as_tensor(v, dtype=torch.double); m = np.ones(K, int); split = 'equal'; full = False; noise = 0.
        if cond.startswith('all-x'): m[:] = int(cond[5]); split = 'unequal' if cond.endswith('u') else 'equal'
        elif cond.startswith('sel-x'): m[g.choice(K, K//2, replace=False)] = int(cond[5]); split = 'unequal' if cond.endswith('u') else 'equal'
        elif cond == 'classes-x4' and i in half: m[:] = 4
        elif cond.startswith('perturb'): m[:] = 2; noise = float(cond.split('-', 1)[1])
        elif cond == 'support-x2': m[g.choice(K, K//2, replace=False)] = 2; full = True
        elif cond == 'uniform': R.append(r); W.append(torch.full((K,), 1/K, dtype=torch.double)); alt.append(True); continue
        rr, ww = [], []
        for k in range(K):
            p = np.full(m[k], 1/m[k]) if split == 'equal' else g.dirichlet(np.ones(m[k]))
            for j in range(m[k]):
                x = r[k]
                if noise and j: x = x+noise*x.norm()*torch.as_tensor(g.standard_normal(x.shape), dtype=x.dtype, device=x.device)/np.sqrt(x.numel()); x = x/x.norm()*r[k].norm()
                rr.append(x); ww.append(v[k] if full else v[k]*p[j])
        ww = torch.stack(ww); R.append(torch.stack(rr)); W.append(ww/ww.sum()); alt.append(bool((m > 1).any()))
    return R, W, np.array(alt)


def synthetic():
    """Exact comparison with the NNLS reference on random cones (whitened space directly)."""
    torch.manual_seed(1); rng = np.random.default_rng(1); C, K, d, B = 40, 6, 64, 100; rows = []
    base = torch.randn(C, 1, d, dtype=torch.double); rays = [x/x.norm(dim=1, keepdim=True) for x in base+.7*torch.randn(C, K, d, dtype=torch.double)]
    w = [torch.as_tensor(rng.dirichlet(np.ones(K))) for _ in range(C)]; q = torch.randn(B, d, dtype=torch.double); q = q/q.norm(dim=1, keepdim=True)
    ref = {}
    for cond in CONDS:
        R, W, alt = transform(rays, w, cond, 7)
        for reg, lam in REGS:
            if reg == 'l1': continue   # NNLS reformulation needs c in the range of P; l1 is covered by the real-feature test
            v = np.stack([E.reference(r, ww, q, reg, lam)[0] for r, ww in zip(R, W)])
            if cond == 'base': ref[reg, lam] = v
            dlt = np.abs(v-ref[reg, lam]); rows.append(dict(cond=cond, reg=reg, lam=lam, max_abs_diff=float(dlt.max()), mean_abs_diff=float(dlt.mean())))
    return dict(classes=C, rays=K, dim=d, queries=B, rows=rows)


def _ref(args): return E.reference(*args)[0]


EXACT = {('none', 0.), ('l2', .01), ('kl2', .01), ('ew', .01/12), ('ew', 1/12)}


def real(ds):
    import multiprocessing as mp; pool = mp.get_context('spawn').Pool(3)
    m = E.final_memory(ds, 1993); L = m['L'].to(core.DEV); rays = [r.to(core.DEV) for r in m['rays'][12]]; w = [E.weights(n) for n in m['counts'][12]]; o = m['order']; y = m['y']
    sub = torch.randperm(len(m['test']), generator=torch.Generator().manual_seed(0))[:300]; s_all = E.WScorer(m['test'], L, chunk=1024); s_sub = E.WScorer(m['test'][sub], L, chunk=300)
    rows = []; pred = {}; base = {}; nb = {}; t0 = time.time(); pos = {c: j for j, c in enumerate(o)}
    for cond in CONDS:
        R, W, alt = transform(rays, w, cond, 7); mem = list(zip(R, W)); s_all.prepare(mem); s_sub.prepare(mem); altc = set(np.array(o)[alt].tolist()); on_alt = np.isin(y, list(altc))
        for reg, lam in REGS:
            s_sub.worst = s_all.worst = 0.; D = s_sub.dist(reg, lam, tol=1e-10, exact=False).cpu().numpy(); p = s_all.pred(o, reg, lam, tol=1e-9); key = (reg, lam); pred[f'{cond}|{reg}|{lam:g}'] = p
            if cond == 'base': base[key] = (D, p)
            if (reg, lam) in EXACT:   # exact NNLS on 10 queries x all classes, 3 worker processes
                qq = s_sub.q[:10].cpu(); V = np.stack(list(pool.map(_ref, [(E.M.normalize(rr.double()@L).cpu(), ww, qq, reg, lam) for rr, ww in zip(R, W)], chunksize=8)))
                if cond == 'base': nb[key] = V
                nnls_diff = float(np.abs(V-nb[key]).max())
            else: nnls_diff = None
            D0, p0 = base[key]; dlt = np.abs(D-D0); acc = 100*(p == y).mean(); acc0 = 100*(p0 == y).mean()
            rows.append(dict(cond=cond, reg=reg, lam=lam, nnls_max_abs_score_diff=nnls_diff, max_abs_score_diff=float(dlt.max()), mean_abs_score_diff=float(dlt.mean()), predictions_changed_pct=float(100*(p != p0).mean()),
                             accuracy=float(acc), accuracy_change=float(acc-acc0), accuracy_change_altered_classes=float(100*((p == y)[on_alt].mean()-(p0 == y)[on_alt].mean())) if on_alt.any() else 0.,
                             altered_classes=int(alt.sum()), rays_per_class=float(np.mean([len(r) for r in R])), worst_kkt_scores=s_sub.worst, worst_kkt_predictions=s_all.worst))
            print(ds, cond, reg, lam, f"diff {rows[-1]['max_abs_score_diff']:.1e} changed {rows[-1]['predictions_changed_pct']:.2f}% acc {rows[-1]['accuracy_change']:+.2f}", f'{time.time()-t0:.0f}s', flush=True)
    pool.close(); np.savez_compressed(f'{E.OUT}/invariance_{ds}.npz', y=y, **pred); return dict(dataset=ds, seed=1993, queries_for_scores=300, test_queries=len(y), score_tol=1e-10, prediction_tol=1e-9, rows=rows)


if __name__ == '__main__':
    name = sys.argv[1]; t0 = time.time(); res = synthetic() if name == 'synthetic' else real(name); res['seconds'] = time.time()-t0
    with open(f'{E.OUT}/invariance_{name}.json', 'w') as f: json.dump(res, f, indent=1)
    print('DONE', name, f'{time.time()-t0:.0f}s')
