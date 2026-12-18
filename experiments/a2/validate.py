"""Phase 1 checks: rays and populations, scale equivalences, and every solver against the NNLS reference. Writes OUT/validate.json."""
import json
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2 import engine as E
from utils import cones as M

torch.manual_seed(0); rng = np.random.default_rng(0); R = {}


def unit(x): return x/x.norm(dim=-1, keepdim=True)


def problem(K, d=64, B=40, spread=.6):
    """Random cone: rays around a common direction (as real class rays are), queries near and far from it, Dirichlet weights."""
    base = unit(torch.randn(d, dtype=torch.double)); G = unit(base+spread*torch.randn(K, d, dtype=torch.double))
    q = unit(torch.cat([base+.8*torch.randn(B//2, d, dtype=torch.double), torch.randn(B-B//2, d, dtype=torch.double)]))
    w = torch.as_tensor(rng.dirichlet(np.ones(K))).clamp_min(1e-3); return G, w/w.sum(), q


def check_rays():
    """rays_w gives exactly core.rays, populations sum to the class size."""
    run = core.Run('imagenetr', 1993); worst = 0.; ok = True; n = 0
    for t in (1, 2, 3):
        d = run.task(t); x = M.normalize(d['new'].double()).to(core.DEV); s, k = M.scatter(x, d['y'].to(core.DEV), d['classes']); L = M.metric(s, k, .5)
        for c in d['classes']:
            xc = x[d['y'].to(core.DEV) == c]; a = core.rays(xc, L, (1, 2, 12), run.a['seed']+c); b, dr = E.rays_w(xc, L, (1, 2, 12), run.a['seed']+c)
            for K in a: worst = max(worst, float((a[K]-b[K][0]).abs().max())); ok &= int(b[K][1].sum()) == len(xc) and dr == 0 and bool((b[K][1] > 0).all()); n += 1
    R['rays'] = dict(classes_checked=n, max_abs_difference_from_core_rays=worst, counts_sum_to_class_size_and_positive=ok)


def check_scales():
    """Uniform weights: ew at lam equals l2 at K lam and kl2 at 12 lam."""
    out = []
    for K in (1, 2, 4, 12):
        G, _, q = problem(K); w = torch.full((K,), 1/K, dtype=torch.double)
        for lam in (.01/12, .1/12, 1/12):
            v = {name: E.reference(G, w, q, reg, l) for name, reg, l in (('ew', 'ew', lam), ('l2', 'l2', K*lam), ('kl2', 'kl2', 12*lam))}
            out.append(dict(K=K, lam_ew=lam, max_obj_diff_l2=float(np.abs(v['ew'][0]-v['l2'][0]).max()), max_obj_diff_kl2=float(np.abs(v['ew'][0]-v['kl2'][0]).max()), max_coef_diff=float(np.abs(v['ew'][1]-v['l2'][1]).max())))
    R['uniform_weight_equivalence'] = dict(rows=out, worst=max(max(r['max_obj_diff_l2'], r['max_obj_diff_kl2'], r['max_coef_diff']) for r in out))


def check_solvers():
    """Iterative solver (core.solve via WScorer) and the exact K <= 2 solver against NNLS, synthetic problems, float64 and float32."""
    rows = []
    for K in (1, 2, 3, 6, 12):
        for reg, lam in (('none', 0.), ('l2', .01), ('l2', 1.), ('kl2', .01), ('kl2', 1.), ('ew', .01/12), ('ew', 1/12), ('l1', .01)):
            for rep in range(5):
                G, w, q = problem(K); P, sh = E.penalty((G@G.T)[None], w[None], reg, lam); c = (q@G.T)[None]-sh
                if reg == 'l1':   # the NNLS reformulation needs c in the range of P: use the iterative solver at 1e-13 as reference
                    a0, _ = core.solve(P.to(core.DEV), c.to(core.DEV), 'cone', 1e-13, cap=200000); a0 = a0[0].cpu().numpy(); v0 = ((a0@P[0].numpy())*a0).sum(-1)-2*(a0*c[0].numpy()).sum(-1)
                else: v0, a0 = E.reference(G, w, q, reg, lam)
                a1, _ = core.solve(P.to(core.DEV), c.to(core.DEV), 'cone', 1e-9); a1 = a1[0].cpu().numpy(); v1 = ((a1@P[0].numpy())*a1).sum(-1)-2*(a1*c[0].numpy()).sum(-1)
                pd = bool(torch.linalg.eigvalsh(P[0])[0] > 1e-8); r = dict(K=K, reg=reg, lam=lam, rep=rep, identifiable=pd, iter_obj=float(np.abs(v1-v0).max()), iter_coef=float(np.abs(a1-a0).max()) if pd else None)
                if K <= 2:
                    for dt in (torch.float64, torch.float32):
                        v2, a2 = E.Exact(G[None].to(core.DEV), w[None].to(core.DEV), reg, lam, dt).solve(q.to(core.DEV), coef=True); v2 = v2[0].double().cpu().numpy(); a2 = a2[0].double().cpu().numpy()
                        r[f'exact_obj_{str(dt)[6:]}'] = float(np.abs(v2-v0).max()); r[f'exact_coef_{str(dt)[6:]}'] = float(np.abs(a2-a0).max()) if pd else None
                rows.append(r)
    agg = lambda k, f=lambda r: True: max((r[k] for r in rows if k in r and r[k] is not None and f(r)), default=None)
    R['solvers'] = dict(problems=len(rows), queries_each=40, iterative_tol=1e-9, worst_iter_obj=agg('iter_obj'), worst_iter_coef=agg('iter_coef'),
                        worst_exact_obj_float64=agg('exact_obj_float64'), worst_exact_coef_float64=agg('exact_coef_float64'), worst_exact_obj_float32=agg('exact_obj_float32'), worst_exact_coef_float32=agg('exact_coef_float32'),
                        by_reg={reg: dict(iter_obj=agg('iter_obj', lambda r: r['reg'] == reg), exact64=agg('exact_obj_float64', lambda r: r['reg'] == reg), exact32=agg('exact_obj_float32', lambda r: r['reg'] == reg)) for reg in E.REGS})


def check_degenerate():
    """Two-ray edge cases: identical, opposite and nearly collinear rays, with and without a penalty."""
    rows = []; d = 64
    for name, ang in (('identical', 0.), ('opposite', np.pi), ('angle 1e-8', 1e-8), ('angle 1e-6', 1e-6), ('angle 1e-4', 1e-4), ('angle 1e-2', 1e-2), ('angle 0.5', .5)):
        e1 = unit(torch.randn(d, dtype=torch.double)); e2 = unit(torch.randn(d, dtype=torch.double)); e2 = unit(e2-(e2@e1)*e1); g2 = np.cos(ang)*e1+np.sin(ang)*e2
        G = torch.stack([e1, g2]); q = unit(torch.cat([e1+.3*torch.randn(30, d, dtype=torch.double), (np.cos(ang/2)*e1+np.sin(ang/2)*e2)[None]+1e-3*torch.randn(30, d, dtype=torch.double)])); w = torch.tensor([.3, .7], dtype=torch.double)
        for reg, lam in (('none', 0.), ('l2', .01), ('ew', .01/12)):
            v0, _ = E.reference(G, w, q, reg, lam); r = dict(case=name, reg=reg, lam=lam)
            if reg == 'none':   # analytic: the cone is a planar wedge of angle ang (a line when ang = pi)
                x, y = q@e1, q@e2; phi = torch.atan2(y, x); edge = torch.maximum((q@e1).clamp_min(0)**2, (q@G[1]).clamp_min(0)**2)
                inside = (x*x+y*y) if ang == np.pi else torch.where((phi >= 0) & (phi <= ang), x*x+y*y, edge)
                exact = -(x*x if ang == np.pi else inside).numpy(); r['nnls_vs_analytic'] = float(np.abs(v0-exact).max()); v0 = exact
            for dt in (torch.float64, torch.float32):
                v = E.Exact(G[None].to(core.DEV), w[None].to(core.DEV), reg, lam, dt).solve(q.to(core.DEV))[0].double().cpu().numpy(); r[str(dt)[6:]] = float(np.abs(v-v0).max())
            rows.append(r)
    R['degenerate_two_ray'] = rows


def check_transport():
    """Support weights travel with their rays: after 100 tasks of transport every class keeps one weight per ray, unchanged."""
    m = E.final_memory('imagenetr', 1993); ok = all(len(r) == len(n) for K in m['rays'] for r, n in zip(m['rays'][K], m['counts'][K]))
    same = all(torch.equal(torch.as_tensor(a), torch.as_tensor(b)) for K in m['counts'] for a, b in zip(m['counts'][K], m['counts'][K]))
    R['transport'] = dict(rays_and_weights_aligned=ok, counts_set_at_arrival_and_never_transported=same, rays_dropped_for_empty_clusters=m['dropped'],
                          min_images_per_ray_K12=int(min(int(n.min()) for n in m['counts'][12])), classes_with_fewer_than_12_rays=int(sum(len(n) < 12 for n in m['counts'][12])))


if __name__ == '__main__':
    t0 = time.time()
    for f in (check_rays, check_scales, check_solvers, check_degenerate, check_transport): f(); print(f.__name__, f'{time.time()-t0:.0f}s', flush=True)
    with open(f'{E.OUT}/validate.json', 'w') as f: json.dump(R, f, indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != 'degenerate_two_ray'}, indent=1)[:4000]); [print(r) for r in R['degenerate_two_ray']]
