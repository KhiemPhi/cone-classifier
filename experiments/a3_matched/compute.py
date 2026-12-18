"""Composition gain, distances and coefficients per query (PROTOCOL.md section 2). Usage: compute.py run DATASET:SEED:TASKS | edges DATASET"""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import nnls

from experiments.a1 import core
from experiments.a2.engine import WScorer, penalty, rays_w, weights
from experiments.a3_matched.select import KS, LOGS, OUT
from utils import cones as M

DEV = core.DEV; S = json.load(open(os.path.join(os.path.dirname(__file__), 'frozen_settings.json'))); SET = {k: tuple(v) for k, v in S['settings'].items()}


def final(run, fit=None):
    """Transported rays and counts of every class after the last task, class means, metric, last task's record."""
    cnt = {}
    def build(c, x, Ltr, Lst):
        r, _ = rays_w(x, Ltr, KS, run.a['seed']+c)
        for k, (_, n) in r.items(): cnt[k, c] = n
        return [('mean', x.mean(0, keepdim=True))]+[(k, v) for k, (v, _) in r.items()]
    for t, d, L, _, bank in core.replay(run, build, fit=fit): pass
    return d, L, bank, cnt


def cone_free(q, G, all_classes=False):
    """Unpenalised cone and best-ray distances^2. q: N x d; G: N x K x d (one class per query)."""
    H = G@G.transpose(1, 2); c = (G@q[..., None])[..., 0]; a, w = core.solve(H, c[:, None], 'cone', 1e-9); a = a[:, 0]
    ray = 1-c.amax(1).clamp_min(0)**2; return ray, 1+(a*(H@a[..., None])[..., 0]).sum(1)-2*(a*c).sum(1), a, w


def gains(q, mem, L, yy):
    """Per query, for the true class: d_ray^2, d_cone^2, unpenalised coefficients; and the smallest of each over the other classes."""
    s = WScorer(q, L).prepare([(r, np.ones(len(r))/len(r)) for r in mem]); N = len(s.q); Kmax = max(len(r) for r in mem); ray = torch.empty(N, dtype=torch.double, device=DEV); con = ray.clone(); co = torch.zeros(N, Kmax, dtype=torch.double, device=DEV); worst = 0.
    R = torch.empty(N, len(mem), dtype=torch.double, device=DEV)
    for ix, G, _ in s.groups:
        R[:, ix] = 1-torch.einsum('nd,ckd->nck', s.q, G).amax(-1).clamp_min(0)**2; j = torch.full((len(mem),), -1, device=DEV); j[ix] = torch.arange(len(ix), device=DEV); r = (j[yy] >= 0).nonzero()[:, 0]
        for p in (r.split(2000) if len(r) else ()): ray[p], con[p], a, w = cone_free(s.q[p], G[j[yy[p]]]); co[p, :a.shape[1]] = a; worst = max(worst, w)
    C = s.dist('none', 0., 1e-7); worst = max(worst, s.worst); own = yy[:, None]
    chk = float((C.gather(1, own)[:, 0]-con).abs().max()); rr = R.scatter(1, own, float('inf')).amin(1); cr = C.scatter(1, own, float('inf')).amin(1)
    # independent solver on a random sample of 200 queries
    pick = np.random.default_rng(0).choice(N, min(200, N), replace=False); e = 0.
    for i in pick: g = M.normalize(mem[int(yy[i])]@L).cpu().numpy(); e = max(e, abs(nnls(g.T, s.q[i].cpu().numpy())[1]**2-float(con[i])))
    return dict(ray=ray, cone=con, ray_rival=rr, cone_rival=cr, coef=co), dict(worst_kkt=worst, two_solves=chk, nnls=e, min_gain=float((ray-con).min()), min_gain_all_classes=float((R-C).min()))


def run_job(job):
    f = f"{OUT}/q_{job.replace(':', '_')}.npz"
    if os.path.exists(f): print('exists', job); return
    ds, seed, T = job.split(':'); t0 = time.time(); run = core.Run(ds, int(seed), int(T)); d, L, bank, cnt = final(run); o = run.order; rows = d['test_rows'].numpy(); q = d['test'][np.argsort(rows)]; assert len(rows) == len(run.y); y = run.y
    pos = np.empty(200, int); pos[o] = np.arange(200); yy = torch.as_tensor(pos[y], device=DEV); out = dict(y=y, n=run.n, order=np.array(o)); chk = {}; A1 = np.load(f'{LOGS}/phaseA1/attribution/geometry_{ds}_{seed}_t{T}.npz'); A2 = np.load(f'{LOGS}/phaseA2/results/main_{ds}_{seed}_{T}.npz')
    def store(name, D, saved):
        p = np.array(o)[D.argmin(1).cpu().numpy()]; own = D.gather(1, yy[:, None])[:, 0]; E = D.scatter(1, yy[:, None], float('inf')); out[f'own|{name}'] = own.cpu().numpy(); out[f'rival|{name}'] = E.amin(1).cpu().numpy(); out[f'pred|{name}'] = p.astype(np.int16); chk[f'diff|{name}'] = int((p != saved[-1]).sum())
    s = core.Scorer(q, L); store('mean', s.prepare(bank.get('mean', o)).dist('nearest'), A1['mean|vec-tr|met-tr'])
    for K in KS:
        rays = bank.get(K, o); w = [weights(cnt[K, c]) for c in o]; s.prepare(rays); out[f'K|{K}'] = np.array([len(bank.get(K, [c])[0]) for c in range(200)]); Kmax = max(len(r) for r in rays)
        for m in ('nearest', 'soft', 'subspace'):
            reg, v = SET[f'{m}|{K}']; store(f'{m}|{K}', s.dist(m, v, reg), A1[f'g|{m}|{K}|{reg}|{v:g}'])
        store(f'subspace0.01|{K}', s.dist('subspace', .01, 'l2'), A1[f'g|subspace|{K}|l2|0.01'])
        ws = WScorer(q, L).prepare(list(zip(rays, w)))
        for m in ('original', 'ew'):
            reg, v = SET[f'{m}|{K}']; D = ws.dist(reg, v, 1e-9); store(f'{m}|{K}', D, A1[f'g|cone|{K}|l2|0.01'] if m == 'original' else A2['pred|U2 ew' if K == 2 else 'pred|7 ew K12']); top = D.argmin(1); co = torch.zeros(len(q), Kmax, dtype=torch.double, device=DEV)
            for ix, G, W in ws.groups:
                P, _ = penalty(G@G.transpose(1, 2), W, reg, v); j = torch.full((200,), -1, device=DEV); j[ix] = torch.arange(len(ix), device=DEV); r = (j[top] >= 0).nonzero()[:, 0]
                for p in (r.split(2000) if len(r) else ()): g = j[top[p]]; a, _ = core.solve(P[g], (G[g]@ws.q[p][..., None])[..., 0][:, None], 'cone', 1e-9); co[p, :a.shape[2]] = a[:, 0]
            out[f'coef|{m}|{K}'] = co.float().cpu().numpy()
        g, c = gains(q, rays, L, yy); chk.update({f'{k}|{K}': v for k, v in c.items()})
        for k, v in g.items(): out[f'{k}|{K}'] = v.float().cpu().numpy() if k == 'coef' else v.cpu().numpy()
    bad = {k: v for k, v in chk.items() if k.startswith('diff|') and v > .001*len(y)}; print(job, f'{time.time()-t0:.0f}s', json.dumps(chk), flush=True); assert not bad, bad
    np.savez_compressed(f+'.tmp.npz', check=json.dumps(chk), settings_hash=S['hash'], seconds=time.time()-t0, **out); os.replace(f+'.tmp.npz', f); print('DONE', job, flush=True)


def edges(ds):
    f = f'{OUT}/edges_{ds}.npz'
    if os.path.exists(f): print('exists', f); return
    run = core.Run(ds, 1993); F = torch.load(f'{run.cache}/train_under_100.pt'); y = run.ytr; rng = np.random.default_rng(0); fold = np.empty(len(y), int); t0 = time.time(); G = {K: np.full(len(y), np.nan) for K in KS}; chk = {}
    for c in np.unique(y): r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(5)) % 5   # A1's folds
    pos = np.empty(200, int); pos[run.order] = np.arange(200)
    for k in range(5):
        _, L, bank, _ = final(run, fit=fold != k); val = np.flatnonzero(fold == k); yy = torch.as_tensor(pos[y[val]], device=DEV); s = WScorer(F[val], L)
        for K in KS:
            s.prepare([(r, np.ones(len(r))/len(r)) for r in bank.get(K, run.order)]); g = torch.empty(len(val), dtype=torch.double, device=DEV)
            for ix, R, _ in s.groups:
                j = torch.full((200,), -1, device=DEV); j[ix] = torch.arange(len(ix), device=DEV); r = (j[yy] >= 0).nonzero()[:, 0]
                for p in (r.split(2000) if len(r) else ()): a, b, _, w = cone_free(s.q[p], R[j[yy[p]]]); g[p] = a-b; chk['worst'] = max(chk.get('worst', 0), w)
            G[K][val] = g.cpu().numpy()
        print(ds, 'fold', k+1, f'{time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(f, y=y, fold=fold, check=json.dumps(chk), seconds=time.time()-t0, **{f'G|{K}': G[K] for K in KS}, **{f'edges|{K}': np.quantile(G[K], [.2, .4, .6, .8]) for K in KS}); print('DONE edges', ds, {K: np.quantile(G[K], [.2, .4, .6, .8]).round(5).tolist() for K in KS}, chk, flush=True)


if __name__ == '__main__':
    for a in sys.argv[2:]: (run_job if sys.argv[1] == 'run' else edges)(a)
