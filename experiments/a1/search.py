"""Phase A1 cone-setting search on a finished trajectory: 5-fold CV over TRAINING images; the test set is never read.

For each fold, memories, scatters and ridge maps use only the other folds. Held-out images are scored under the routers
of the sessions in SESSIONS (features recomputed from the checkpoints). Caveat: the router itself was adapted on all
training images, so CV accuracies are optimistic in level; they are for comparing settings only.
Selection rule (fixed in advance): highest accuracy averaged over SESSIONS and over cone_static / cone_transported.
Usage: python -m experiments.a1.search --dataset imageneta --seed 1993
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.a1.common import paths
from utils import cones as M
from utils.data_manager import DataManager
from utils.inc_net import NetConfig, initialize

SESSIONS = (25, 50, 75, 100); FOLDS = 5
LAMS = (.001, .01, .03, .1, .3, 1., 3.); BUDGETS = (1, 2, 4, 8, 12, 24); TOLS = (1e-5, 1e-9)


@torch.no_grad()
def train_features(meta, cache, ckpt):
    """All training images under R_t for t in SESSIONS (raw float32), cached on disk."""
    a = meta['settings']; todo = [t for t in SESSIONS if not os.path.exists(f'{cache}/train_under_{t:03d}.pt')]
    if todo:
        dm = DataManager(a['dataset'], a['shuffle'], a['seed'], a['init_cls'], a['increment'], a)
        assert dm._class_order == meta['class_order'] and dm.y_train.tolist() == meta['y_train']
        cfg = NetConfig(**meta['router']); model, _, params = initialize(cfg); params = list(params); model.eval()
        for t in todo:
            for q, v in zip(params, torch.load(f'{ckpt}/task_{t:03d}.pt')): q.copy_(v)
            z = torch.cat([model(b[0].to(cfg.device)).float().cpu() for b in DataLoader(dm.train_eval, batch_size=64, num_workers=4)])
            d = torch.load(f'{cache}/task_{t:03d}.pt')
            err = float((z[d['rows']]-d['new']).norm()/d['new'].norm()); print(f'features R_{t}: rel. difference from saved {err:.2e}', flush=True)
            assert err < 1e-2
            torch.save(z, f'{cache}/train_under_{t:03d}.pt.tmp'); os.replace(f'{cache}/train_under_{t:03d}.pt.tmp', f'{cache}/train_under_{t:03d}.pt')
    return {t: torch.load(f'{cache}/train_under_{t:03d}.pt') for t in SESSIONS}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--tolerance-check', type=float, nargs='+', help='after a finished search: compare these tolerances with 1e-7 at the default and best settings, same folds'); o = p.parse_args()
    cache, ckpt, out = paths(o.dataset, o.seed); out += '/search'; os.makedirs(out, exist_ok=True)
    with open(f'{cache}/meta.json') as f: meta = json.load(f)
    a = meta['settings']; order = meta['class_order']; inc = a['increment']; y = np.array(meta['y_train']); default = (a['lam'], a['budget'])
    F = train_features(meta, cache, ckpt); tasks = [torch.load(f'{cache}/task_{t+1:03d}.pt') for t in range(max(SESSIONS))]
    rng = np.random.default_rng(0); fold = np.empty(len(y), int)
    for c in np.unique(y):
        r = rng.permutation(np.flatnonzero(y == c)); fold[r] = (np.arange(len(r))+rng.integers(FOLDS)) % FOLDS
    grid = [(l, b, 1e-7) for b in BUDGETS for l in LAMS]+[(*default, tol) for tol in TOLS]
    budgets = BUDGETS
    if o.tolerance_check:
        with open(f'{out}/search.json') as f: best = tuple(json.load(f)['best'][:2])
        settings = list(dict.fromkeys([default, best])); budgets = sorted({b for _, b in settings})
        grid = [(*g, tol) for g in settings for tol in [1e-7]+o.tolerance_check]
    ok = {}; I = torch.eye(768, dtype=torch.double)
    for k in range(FOLDS):
        S = 0.; count = 0; A = {}; mean = {}; cone = {b: {} for b in budgets}
        for ti, d in enumerate(tasks):
            rows = d['rows'].numpy(); keep = torch.as_tensor(fold[rows] != k); x = M.normalize(d['new'][keep].double()); yt = d['y'][keep]
            if ti:
                W = M.ridge(M.normalize(d['old'][keep].double()), x, 1.); A = {c: m@W for c, m in A.items()}; S = W.T@S@W
            s, n = M.scatter(x, yt, d['classes']); S = S+s; count += n; L = M.metric(S, count, a['shrinkage'])
            base = M.Options(members=1)
            for c in d['classes']:
                A[c] = I; z = x[yt == c]; mean[c] = z.mean(0, keepdim=True)
                for b in budgets: cone[b][c] = M.build_cones(z, yt[yt == c], [c], L, b, a['router_rank'], a['seed'], base)[0].double()
            t = ti+1
            if t not in SESSIONS: continue
            seen = order[:t*inc]; val = np.flatnonzero((fold == k) & np.isin(y, seen)); q = M.normalize(F[t][val].double()).cuda(); Lc = L.cuda()
            def run(key, mem, lam, tol):
                opt = M.Options(members=1, lam=lam, eval_batch=1024, max_iter=50000, tolerance=tol)
                D = M.score(q, [[r.cuda() for r in mem]], Lc, opt).argmin(1).cpu().numpy()
                ok.setdefault(key, np.full((len(SESSIONS), len(y)), np.nan))[SESSIONS.index(t), val] = np.array(seen)[D] == y[val]
            run('mean_static', [mean[c] for c in seen], *(default[0], 1e-7)); run('mean_transported', [mean[c]@A[c] for c in seen], default[0], 1e-7)
            for l, b, tol in grid:
                run(('cone_static', l, b, tol), [cone[b][c] for c in seen], l, tol); run(('cone_transported', l, b, tol), [cone[b][c]@A[c] for c in seen], l, tol)
            print(f'fold {k+1}/{FOLDS} session {t} done', flush=True)
    acc = {k: np.nanmean(v, 1)*100 for k, v in ok.items()}; both = lambda g: (acc[('cone_static', *g)]+acc[('cone_transported', *g)])/2
    if o.tolerance_check:
        res = []
        for l, b, tol in grid:
            pair = [(ok[v, l, b, tol], ok[v, l, b, 1e-7]) for v in ('cone_static', 'cone_transported')]
            res.append(dict(lam=l, budget=b, tolerance=tol, static=acc['cone_static', l, b, tol].tolist(), transported=acc['cone_transported', l, b, tol].tolist(),
                            score=float(both((l, b, tol)).mean()), correctness_changed=int(sum(((u != v) & ~np.isnan(u)).sum() for u, v in pair)), scored=int(sum((~np.isnan(u)).sum() for u, _ in pair))))
            print({k: res[-1][k] for k in ('lam', 'budget', 'tolerance', 'score', 'correctness_changed', 'scored')})
        with open(f'{out}/tolerance_check.json', 'w') as f: json.dump(res, f, indent=1)
        return
    table = [dict(lam=g[0], budget=g[1], tolerance=g[2], static=acc[('cone_static', *g)].tolist(), transported=acc[('cone_transported', *g)].tolist(), score=float(both(g).mean())) for g in grid]
    best = max(grid[:-len(TOLS)], key=lambda g: both(g).mean()); ref = (*default, 1e-7)
    # paired bootstrap over training images for the score difference
    w = np.random.default_rng(0).multinomial(len(y), np.ones(len(y))/len(y), size=1000).T.astype(float)
    def boot(u, v):
        z = np.mean([ok[i] for i in u], 0)-np.mean([ok[i] for i in v], 0); m = ~np.isnan(z)
        b = ((np.nan_to_num(z)@w)/(m@w)).mean(0)*100
        return dict(value=float(np.nanmean(z, 1).mean()*100), ci95=np.percentile(b, [2.5, 97.5]).tolist())
    cones = lambda g: [('cone_static', *g), ('cone_transported', *g)]; means = ['mean_static', 'mean_transported']
    res = dict(sessions=SESSIONS, means={m: acc[m].tolist() for m in means}, mean_score=float(np.mean([acc[m] for m in means])), grid=table,
               default=ref, best=best, best_vs_default=boot(cones(best), cones(ref)), best_vs_mean=boot(cones(best), means), default_vs_mean=boot(cones(ref), means))
    with open(f'{out}/search.json', 'w') as f: json.dump(res, f, indent=1)
    np.savez_compressed(f'{out}/correct.npz', fold=fold, **{str(k): v for k, v in ok.items()})
    print('CV score (%), rows = rays, columns = lam', LAMS)
    for b in BUDGETS: print(f'{b:3d}', ' '.join(f'{both((l, b, 1e-7)).mean():6.2f}' for l in LAMS))
    print('mean', round(res['mean_score'], 2), 'tolerance check', {g[2]: round(float(both(g).mean()), 3) for g in [ref]+grid[-len(TOLS):]})
    for k in ('best', 'best_vs_default', 'best_vs_mean', 'default_vs_mean'): print(k, res[k])


if __name__ == '__main__':
    main()
