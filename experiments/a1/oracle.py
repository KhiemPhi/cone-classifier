"""Experiment 2 (PROTOCOL_ORACLE.md): static, transported and oracle class memories on one trajectory. Evaluation only."""
import json
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader

from experiments.a1 import core
from utils import cones as M
from utils.data_manager import DataManager
from utils.inc_net import NetConfig, initialize

OUT = f'{core.RESEARCH}/logs/phaseA1/oracle'; TAU = .03


@torch.no_grad()
def reencode(run):
    """Every training image under the router of each session at which its class has been seen. Images are decoded once."""
    a = run.a; dm = DataManager(a['dataset'], a['shuffle'], a['seed'], a['init_cls'], a['increment'], a); assert dm._class_order == run.order and dm.y_train.tolist() == run.meta['y_train']
    cfg = NetConfig(**run.meta['router']); model, _, params = initialize(cfg); params = list(params); model.eval(); ck = run.cache.replace('/cache/', '/checkpoints/')
    P = [[v.to(core.DEV) for v in torch.load(f'{ck}/task_{t:03d}.pt')] for t in run.sessions]; first = np.empty(200, int); first[run.order] = np.arange(200)//run.inc+1
    F = torch.full((len(run.sessions), len(run.ytr), 768), float('nan')); lo = 0
    for x, _ in DataLoader(dm.train_eval, batch_size=64, num_workers=3):
        x = x.to(core.DEV); r = np.arange(lo, lo+len(x)); lo += len(x)
        for i, t in enumerate(run.sessions):
            m = first[run.ytr[r]] <= t
            if not m.any(): continue
            for q, v in zip(params, P[i]): q.copy_(v)
            F[i, r[m]] = model(x[torch.as_tensor(m)]).float().cpu()
    err = max(float((F[i, d['rows']]-d['new']).norm()/d['new'].norm()) for i, d in ((i, run.task(t)) for i, t in enumerate(run.sessions))); assert err < 1e-2; return F, err


def basis(x, L):
    z = M.normalize(x@L); ev, U = torch.linalg.eigh(z@z.T); keep = ev > 1e-12*ev[-1]; keep[:-core.RANK] = False; sd = ev[keep].sqrt(); return U[:, keep]*sd, (z.T@U[:, keep])/sd


def from_labels(x, L, lab):
    """Rays of core.rays with a given cluster assignment instead of k-means."""
    c, V = basis(x, L); lab = torch.as_tensor(lab, device=x.device).long(); k = int(lab.max())+1
    s = torch.zeros(k, c.shape[1], dtype=c.dtype, device=c.device).index_add_(0, lab, c); return M.inverse_directions(M.normalize(s)@V.T, L).double()


def cone_error(stored, oracle, L):
    out = np.empty(len(stored)); g = {}
    for i, (s, o) in enumerate(zip(stored, oracle)): g.setdefault((len(s), len(o)), []).append(i)
    for ix in g.values():
        G, Q = (M.normalize(torch.stack([z[i] for i in ix])@L) for z in (stored, oracle)); a, o, _ = core.coefficients(G@G.transpose(1, 2), Q@G.transpose(1, 2), 'cone', 0., 'none'); out[ix] = (1+o).mean(1).cpu().numpy()
    return out


def main():
    ds, seed, T = sys.argv[1].split(':'); run = core.Run(ds, int(seed), int(T)); os.makedirs(OUT, exist_ok=True); t0 = time.time(); F, err = reencode(run); te = time.time()-t0
    print(sys.argv[1], f'encoded in {te:.0f}s, relative difference from cached features {err:.1e}', flush=True); s0 = run.a['seed']; labels = {}; check = []; arrive = torch.empty(len(run.ytr), 768)
    def build(c, x, Ltr, Lst):
        r = core.rays(x, Ltr, (2, 12), s0+c); coord, _ = basis(x, Ltr); labels[c] = KMeans(min(12, len(x)), n_init=4, random_state=s0+c).fit(coord.cpu().float().numpy()).labels_
        check.append(float((M.normalize(from_labels(x, Ltr, labels[c])@Ltr)*M.normalize(r[12]@Ltr)).sum(1).min())); return [('mean', x.mean(0, keepdim=True)), ('r2', r[2]), ('r12', r[12])]
    state = {}; pred = {}; cls = {k: np.full((5, 200), np.nan) for k in ('drift', 'age', 'mean_st', 'mean_tr', 'meancos_st', 'meancos_tr', 'ray_st', 'ray_tr', 'rayopt_st', 'rayopt_tr', 'rayopt_floor', 'cone_st', 'cone_tr', 'cone_floor')}; glob = []
    for t, d, Ltr, Lst, bank in core.replay(run, build, on_stats=lambda t, P, a, b, n: state.update(tr=a, st=b, n=n)):
        arrive[d['rows']] = d['new']
        if t not in run.sessions: continue
        i = run.sessions.index(t); seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy(); row = {c: np.flatnonzero(run.ytr == c) for c in seen}; X = {c: M.normalize(F[i, row[c]].double()).to(core.DEV) for c in seen}
        S = sum((lambda z: z.T@z)(x-x.mean(0)) for x in X.values()); Lor = M.metric(S, state['n'], run.a['shrinkage'])
        glob.append({f'scatter_{k}': float((state[k]-S).norm()/S.norm()) for k in ('tr', 'st')})
        def put(key, v): pred.setdefault(key, np.full((5, len(run.y)), -1, np.int16))[i, rows] = v
        rb = {c: core.rays(X[c], Ltr, (2, 12), s0+c) for c in seen}; rf = {c: core.rays(X[c], Lor, (2, 12), s0+c) for c in seen}; mo = [X[c].mean(0, keepdim=True) for c in seen]; mt = [from_labels(X[c], Ltr, labels[c]) for c in seen]
        st, tr = ({k: bank.get(k, seen, w) for k in ('mean', 'r2', 'r12')} for w in (False, True)); ora = dict(mean=mo, r2=[rb[c][2] for c in seen], r12=[rb[c][12] for c in seen]); full = dict(mean=mo, r2=[rf[c][2] for c in seen], r12=[rf[c][12] for c in seen])
        for arm, mem, L in (('static', st, Ltr), ('transported', tr, Ltr), ('oracle', ora, Ltr), ('matched', dict(r12=mt), Ltr), ('full', full, Lor), ('native', st, Lst)):
            s = core.Scorer(d['test'], L)
            for k, v in mem.items():
                s.prepare(v)
                if k == 'mean': put(f'mean|{arm}', s.pred(seen, 'nearest'))
                else: put(f'cone{k[1:]}|{arm}', s.pred(seen, 'cone', .01))
                if k == 'r12': put(f'soft12|{arm}', s.pred(seen, 'soft', TAU, '-'))
        w = lambda z: M.normalize(z@Lor)
        for nm, B in (('st', st), ('tr', tr)):
            e = cone_error(B['r12'], ora['r12'], Lor)
            for j, c in enumerate(seen):
                cls[f'mean_{nm}'][i, c] = float((B['mean'][j]-mo[j]).norm()); cls[f'meancos_{nm}'][i, c] = float((w(B['mean'][j])*w(mo[j])).sum()); cls[f'cone_{nm}'][i, c] = e[j]
                cls[f'ray_{nm}'][i, c] = float((w(B['r12'][j])*w(mt[j])).sum(1).mean()); C = (w(B['r12'][j])@w(ora['r12'][j]).T).cpu().numpy(); cls[f'rayopt_{nm}'][i, c] = C[linear_sum_assignment(-C)].mean()
        e = cone_error(mt, ora['r12'], Lor)   # what re-clustering alone does: matched oracle against fresh oracle
        for j, c in enumerate(seen):
            C = (w(mt[j])@w(ora['r12'][j]).T).cpu().numpy(); cls['rayopt_floor'][i, c] = C[linear_sum_assignment(-C)].mean(); cls['cone_floor'][i, c] = e[j]
            cls['drift'][i, c] = float((X[c]-M.normalize(arrive[row[c]].double()).to(core.DEV)).square().sum(1).mean()); cls['age'][i, c] = t-(j//run.inc+1)
        print(sys.argv[1], 'session', t, f'{time.time()-t0:.0f}s', flush=True)
    np.savez_compressed(f'{OUT}/oracle_{ds}_{seed}_t{T}.npz', y=run.y, n=run.n, sessions=np.array(run.sessions), **pred, **{f'cls_{k}': v for k, v in cls.items()})
    with open(f'{OUT}/oracle_{ds}_{seed}_t{T}.json', 'w') as f: json.dump(dict(encode_seconds=te, seconds=time.time()-t0, feature_check=err, label_rebuild_min_cosine=min(check), scatter=glob), f, indent=1)
    print('DONE', sys.argv[1], f'{time.time()-t0:.0f}s', 'arrival rays rebuilt from their labels, min cosine', round(min(check), 6))


if __name__ == '__main__':
    main()
