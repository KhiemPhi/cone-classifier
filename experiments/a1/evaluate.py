"""Phase A1, step 2: 2x2 factorial (geometry: mean | cone) x (update: static | transported) on one saved trajectory.

Every variant is scored by the same cone distance, on the same test features, with the same metric L; a class mean is a
one-ray memory, for which the distance is a decreasing function of the whitened cosine. Means are the averages of
L2-normalised features. Static memories keep their arrival-space vectors, transported ones are multiplied by the chain
of ridge maps R_{t-1} -> R_t fitted on the images of task t only.
Whitening policies:
  shared_transported (primary)  one L for all four variants, from the transported within-class scatters
  shared_static                 one L for all four variants, from the untransported scatters
  native                        transported variants use the transported L, static variants the static L
Usage: python -m experiments.a1.evaluate --dataset imageneta --seed 1993 [--tasks 3]
"""
import argparse
import json
import os

import numpy as np
import torch

from experiments.a1.common import paths
from utils import cones as M

VARIANTS = ('mean_static', 'mean_transported', 'cone_static', 'cone_transported')
POLICIES = ('shared_transported', 'shared_static', 'native')


def effects(v):
    """Main effects and interaction of a 2x2 table given as {variant: value or array}."""
    ms, mt, cs, ct = (np.asarray(v[k]) for k in VARIANTS)
    return dict(geometry=((cs-ms)+(ct-mt))/2, transport=((mt-ms)+(ct-cs))/2, interaction=(ct-cs)-(mt-ms),
                geometry_static=cs-ms, geometry_transported=ct-mt, transport_mean=mt-ms, transport_cone=ct-cs)


def measures(pred, y, order, inc):
    """pred: tasks x test images, -1 where the class is not seen yet."""
    T = len(pred); ok = pred == y[None]; seen = pred >= 0
    session = (ok & seen).sum(1)/seen.sum(1)
    per_class = np.full((T, len(order)), np.nan); per_task = np.full((T, T), np.nan)
    for j, c in enumerate(order[:T*inc]):
        per_class[j//inc:, c] = ok[j//inc:, y == c].mean(1)
    for j in range(T):
        per_task[j:, j] = ok[j:, np.isin(y, order[j*inc:(j+1)*inc])].mean(1)
    f = lambda A: float(np.nanmean([np.nanmax(A[:-1, j])-A[-1, j] for j in range(A.shape[1]) if not np.isnan(A[:-1, j]).all()])) if T > 1 else 0.
    return dict(last=float(session[-1]), avg=float(session.mean()), forgetting=f(per_task), forgetting_class=f(per_class)), session, per_class, per_task


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--tasks', type=int, default=None)
    p.add_argument('--from-search', action='store_true', help='use the setting chosen by search.py; writes to <logs>/tuned')
    p.add_argument('--min-rays', type=int, default=1, help='with --from-search: best setting with at least this many rays; writes to <logs>/tuned_min<N>')
    p.add_argument('--lam', type=float, help='override lam; writes to <logs>/lam<value>'); o = p.parse_args()
    cache, _, out = paths(o.dataset, o.seed)
    with open(f'{cache}/meta.json') as f: meta = json.load(f)
    a = meta['settings']; order = meta['class_order']; y = np.array(meta['y_test']); T = o.tasks or meta['nb_tasks']; inc = a['increment']
    if o.from_search:
        with open(f'{out}/search/search.json') as f: g = max((g for g in json.load(f)['grid'] if g['budget'] >= o.min_rays and g['tolerance'] == 1e-7), key=lambda g: g['score'])
        a['lam'], a['budget'] = g['lam'], g['budget']; print('setting: lam', a['lam'], 'rays', a['budget'], flush=True)
        a['max_iter'] = 50000; out += '/tuned' + (f'_min{o.min_rays}' if o.min_rays > 1 else '')
    if o.lam is not None: a['lam'] = o.lam; out += f'/lam{o.lam:g}'
    a['max_iter'] = max(a['max_iter'], 50000)   # solver cap only; the stopping tolerance is unchanged
    if o.tasks: out += f'/partial_{T}'
    os.makedirs(out, exist_ok=True)
    opt = M.Options(members=1, lam=a['lam'], eval_batch=1024, max_iter=a['max_iter'], tolerance=1e-7)
    S = dict(transported=0., static=0.); count = 0; mean = {}; cone = dict(transported={}, static={}); A = {}; drift = []
    pred = {(q, v): np.full((T, len(y)), -1, np.int16) for q in POLICIES[:2] for v in VARIANTS}; final = {}; memory = {}
    for t in range(T):
        d = torch.load(f'{cache}/task_{t+1:03d}.pt'); classes = d['classes']; assert classes == order[t*inc:(t+1)*inc]
        x = M.normalize(d['new'].double()); yt = d['y']; seen = order[:(t+1)*inc]; I = torch.eye(x.shape[1], dtype=torch.double)
        if t:
            xo = M.normalize(d['old'].double()); W = M.ridge(xo, x, 1.)
            A = {c: m@W for c, m in A.items()}; S['transported'] = W.T@S['transported']@W
            dd = (x-xo).square().sum(1).mean(); drift.append(dict(task=t+1, drift=float(dd), unexplained_fraction=float((x-xo@W).square().sum(1).mean()/dd)))
        s, n = M.scatter(x, yt, classes); count += n
        for k in S: S[k] = S[k]+s
        for c in classes: A[c] = I; mean[c] = x[yt == c].mean(0, keepdim=True)
        q = M.normalize(d['test'].double()).cuda(); rows = d['test_rows'].numpy(); seen_np = np.array(seen)
        for k in S:
            L = M.metric(S[k], count, a['shrinkage'])
            for c in classes: cone[k][c] = M.build_cones(x[yt == c], yt[yt == c], [c], L, a['budget'], a['router_rank'], a['seed'], opt)[0].double()
            mem = dict(mean_static=[mean[c] for c in seen], mean_transported=[mean[c]@A[c] for c in seen],
                       cone_static=[cone[k][c] for c in seen], cone_transported=[cone[k][c]@A[c] for c in seen])
            for v in VARIANTS:
                D = M.score(q, [[r.cuda() for r in mem[v]]], L.cuda(), opt).cpu()
                pred[f'shared_{k}', v][t, rows] = seen_np[D.argmin(1).numpy()]
                if t == T-1: final[f'shared_{k}__{v}'] = D.float().numpy(); memory[f'shared_{k}__{v}'] = mem[v]
            if t == T-1: memory[f'L_{k}'] = L
        if (t+1) % 10 == 0 or t == T-1: print(o.dataset, o.seed, 'session', t+1, {v: round(100*float((pred[POLICIES[0], v][t, rows] == y[rows]).mean()), 2) for v in VARIANTS}, flush=True)
    for v in VARIANTS: pred['native', v] = pred['shared_static' if v.endswith('static') else 'shared_transported', v]
    res = dict(dataset=o.dataset, seed=o.seed, tasks=T, drift=drift, policies={}); arrays = {}
    for q in POLICIES:
        r = {}; ses = {}; unit = {}
        for v in VARIANTS:
            r[v], ses[v], pc, pt = measures(pred[q, v], y, order, inc)
            arrays[f'{q}__{v}__class_acc'] = pc; arrays[f'{q}__{v}__task_acc'] = pt; arrays[f'{q}__{v}__pred'] = pred[q, v]
        # paired bootstrap over test images (within one seed)
        rng = np.random.default_rng(0); w = rng.multinomial(len(y), np.ones(len(y))/len(y), size=2000).T.astype(np.float64)
        for v in VARIANTS:
            sn = (pred[q, v] >= 0).astype(np.float64); den = np.maximum(sn@w, 1); unit[v] = ((pred[q, v] == y[None])*sn@w)/den
        e = {}
        for m, g in (('last', lambda z: z[-1]), ('avg', lambda z: z.mean(0))):
            b = effects({v: g(unit[v]) for v in VARIANTS}); pt = effects({v: r[v][m] for v in VARIANTS})
            e[m] = {k: dict(value=float(pt[k]), ci95=np.percentile(b[k], [2.5, 97.5]).tolist()) for k in pt}
        for m in ('forgetting', 'forgetting_class'): e[m] = {k: dict(value=float(z)) for k, z in effects({v: r[v][m] for v in VARIANTS}).items()}
        res['policies'][q] = dict(variants=r, effects=e, sessions={v: ses[v].tolist() for v in VARIANTS},
                                  session_effects={k: z.tolist() for k, z in effects(ses).items()})
    np.savez_compressed(f'{out}/predictions.npz', y_test=y, class_order=np.array(order), test_rows_final=rows, seen_final=seen_np, **arrays,
                        **{f'{k}__final_distance': z for k, z in final.items()})
    torch.save(memory, f'{out}/final_memory.pt')
    with open(f'{out}/results.json', 'w') as f: json.dump(res, f, indent=1)
    for q in POLICIES:
        print(q, {v: {k: round(100*z, 2) for k, z in r.items()} for v, r in res['policies'][q]['variants'].items()})


if __name__ == '__main__':
    main()
