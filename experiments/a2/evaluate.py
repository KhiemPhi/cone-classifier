"""Frozen A2 arms (OUT/selected.json) on test data. Usage: evaluate.py main|scarcity|oracle DATASET:SEED:TASKS

main: predictions of every arm at 20/40/60/80/100 % of the tasks, ray counts, and final-session margins, active coefficients and
rare-mode membership. Also the duplication contrast P6 (every 2nd class's rays copied 4 times).
scarcity: final session, class memories built from subsampled images (conditions and draws of a1/classsize.py); router, ridge maps and
metric stay those of the full run. oracle: static, transported and oracle memories; evaluation only, re-encodes old training images."""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.cv import tup
from experiments.a2.engine import OUT, WScorer, penalty, rays_w, weights
from experiments.a2.policies import TOL, predict, replay
from utils import cones as M

RES = f'{OUT}/results'


def arms(which='all'):
    s = json.load(open(f'{OUT}/selected.json')); g = lambda k: tup(s[k]['arm']); best = g(s['best adaptive']['name'])
    a = {'1 class mean': g('mean'), '2 nearest K2': (('A', 2), ('nearest',)), '3 soft K2': g('K2 soft'), '4 SoftHull K2 l2': g('K2 l2'), '5 reference': g('reference'), '6 kl2 K12': g('K12 kl2'), '7 ew K12': g('K12 ew'),
         '8 B l2': g('B l2'), '9 C l2': g('C l2'), '10 B ew': g('B ew'), '10 C ew': g('C ew'), '11 soft matched': (best[0], g('B soft')[1]), '12 subspace matched': (best[0], g('B subspace')[1])}
    for r in ('l2', 'ew'):
        for b in (2, 4, 6): a[f'D{b} {r}'] = g(f'D{b} {r}'); a[f'U{b} {r}'] = g(f'U{b} {r}')
    name = {'B l2': '8 B l2', 'C l2': '9 C l2', 'B ew': '10 B ew', 'C ew': '10 C ew'}[s['best adaptive']['name']]
    if which == 'all': return a, name
    keep = ['1 class mean', '3 soft K2', '4 SoftHull K2 l2', '5 reference', '7 ew K12', name, '11 soft matched', '12 subspace matched']
    if which == 'scarcity': keep += ['8 B l2', '9 C l2', '10 B ew', '10 C ew']
    if which == 'oracle': keep = ['1 class mean', '5 reference', '7 ew K12', name, '11 soft matched']
    return {k: a[k] for k in a if k in keep}, name


def save(kind, job, A, best, t0, **z):
    os.makedirs(RES, exist_ok=True); spec = json.dumps(A); f = f"{RES}/{kind}_{job.replace(':', '_')}"; tmp = f+'.tmp.npz'
    np.savez_compressed(tmp, spec=spec, config_hash=hashlib.sha1(spec.encode()).hexdigest()[:12], best=best, seconds=time.time()-t0, **z); os.replace(tmp, f+'.npz'); print('DONE', kind, job, f'{time.time()-t0:.0f}s', flush=True)


def k_array(mm, mems): return {f'K|{json.dumps(m)}': np.array([min(mm.K[m].get(c, 0), mm.n.get(c, 0)) for c in range(200)]) for m in mems}


def main_run(job, run):
    A, best = arms(); t0 = time.time(); pred = {}; worst = 0.; extra = {}
    for t, d, L, bank, store in replay(run, [m for m, _ in A.values() if m[0] != 'mean']):
        if t not in run.sessions: continue
        mm = store['']; i = run.sessions.index(t); seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy()
        for name, (mem, sc) in A.items(): p, w = predict(d['test'], L, mm.get(bank, mem, seen), seen, sc); pred.setdefault(name, np.full((5, len(run.y)), -1, np.int16))[i, rows] = p; worst = max(worst, w)
        print(job, 'session', t, f'{time.time()-t0:.0f}s', flush=True)
    o = seen; pos = np.empty(200, int); pos[o] = np.arange(len(o)); yy = torch.as_tensor(pos[run.y[rows]], device=core.DEV); q = d['test']
    # margins (best other minus true distance) and active coefficients, hull arms
    for name in dict.fromkeys(('4 SoftHull K2 l2', '5 reference', '7 ew K12', '8 B l2', '10 B ew', best)):
        mem, sc = A[name]; s = WScorer(q, L).prepare(mm.get(bank, mem, o)); D = s.dist(*sc, TOL); own = D.gather(1, yy[:, None])[:, 0]; E = D.clone(); E.scatter_(1, yy[:, None], float('inf')); m = np.full(len(run.y), np.nan); m[rows] = (E.amin(1)-own).cpu().numpy(); extra[f'margin|{name}'] = m.astype(np.float32)
        act = np.zeros(len(run.y), np.int16); top = D.argmin(1)
        for ix, G, w in s.groups:
            P, _ = penalty(G@G.transpose(1, 2), w, *sc)
            for j, c in enumerate(ix.tolist()):
                r = (top == c).nonzero()[:, 0]
                if len(r): a, _ = core.solve(P[j:j+1], (s.q[r]@G[j].T)[None], 'cone', TOL); act[rows[r.cpu().numpy()]] = (a[0] > 1e-6).sum(-1).cpu().numpy()
        extra[f'active|{name}'] = act
    # rare modes: nearest of the true class's 12 rays; rare = least-populated rays holding at most a third of the images together
    full = mm.get(bank, ('A', 12), o); s = M.normalize(M.normalize(q.double().to(core.DEV))@L); rare = np.zeros(len(run.y), bool)
    for j, (r, w) in enumerate(full):
        ix = (yy == j).nonzero()[:, 0]; w = np.asarray(w); od = np.argsort(w, kind='stable'); small = np.zeros(len(w), bool); small[od[np.cumsum(w[od]) <= 1/3+1e-12]] = True
        rare[rows[ix.cpu().numpy()]] = small[(s[ix]@M.normalize(r@L).T).argmax(1).cpu().numpy()]
    # P6: copy the rays of every second class four times
    for name in ('5 reference', '7 ew K12', '6 kl2 K12'):
        mem, sc = A[name]; st = mm.get(bank, mem, o); dup = [(r.repeat(4, 1), w.repeat(4)/4) if j % 2 else (r, w) for j, (r, w) in enumerate(st)]; p, _ = predict(q, L, dup, o, sc); z = np.full(len(run.y), -1, np.int16); z[rows] = p; extra[f'dup|{name}'] = z
        if name == '5 reference':
            mem, _ = A['7 ew K12']; p, _ = predict(q, L, dup, o, A['4 SoftHull K2 l2'][1]); p0, _ = predict(q, L, st, o, A['4 SoftHull K2 l2'][1])
            for k, v in (('dup|l2 selected', p), ('base|l2 selected', p0)): z = np.full(len(run.y), -1, np.int16); z[rows] = v; extra[k] = z
    save('main', job, A, best, t0, y=run.y, n=run.n, sessions=np.array(run.sessions), worst=max(worst, mm.worst), rare=rare, **{f'pred|{k}': v for k, v in pred.items()}, **extra, **k_array(mm, mm.mems))


def scarcity(job, run):
    A, best = arms('scarcity'); t0 = time.time(); nA = core.Run('imageneta', 1993).n; conds = {'full|0': (run.n.copy(), 0)}
    for r in range(5):
        for u in (10, 20, 40): conds[f'max{u}|{r}'] = (np.minimum(run.n, u), r)
        conds[f'Asizes|{r}'] = (np.minimum(run.n, np.random.default_rng(r).permutation(nA)), r)
    for t, d, L, bank, store in replay(run, [m for m, _ in A.values() if m[0] != 'mean'], conds=conds):
        if t % 20 == 0: print(job, 'task', t, f'{time.time()-t0:.0f}s', flush=True)
    z = {}; rows = d['test_rows'].numpy(); worst = 0.; seen = run.order[:t*run.inc]
    for g, mm in store.items():
        z.update({f'{k}|{g}': v for k, v in k_array(mm, mm.mems).items()}); z[f'n|{g}'] = conds[g][0]
        for name, (mem, sc) in A.items(): p, w = predict(d['test'], L, mm.get(bank, mem, seen), seen, sc); v = np.full(len(run.y), -1, np.int16); v[rows] = p; z[f'pred|{name}|{g}'] = v; worst = max(worst, w, mm.worst)
    save('scarcity', job, A, best, t0, y=run.y, worst=worst, **z)


def oracle(job, run):
    from experiments.a1.oracle import reencode
    A, best = arms('oracle'); t0 = time.time(); F, err = reencode(run); te = time.time()-t0; print(job, f'encoded {te:.0f}s, feature check {err:.1e}', flush=True); pred = {}; s0 = run.a['seed']
    for t, d, L, bank, store in replay(run, [m for m, _ in A.values() if m[0] != 'mean']):
        if t not in run.sessions: continue
        mm = store['']; i = run.sessions.index(t); seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy(); ora = {}
        for c in seen:
            x = M.normalize(F[i, np.flatnonzero(run.ytr == c)].double()).to(core.DEV); r, _ = rays_w(x, L, sorted({mm.K[m][c] for m in mm.mems}), s0+c); ora['mean', c] = (x.mean(0, keepdim=True), np.ones(1)); ora.update({(k, c): (v, weights(n)) for k, (v, n) in r.items()})
        bank.S, live = bank.S, bank.Tr
        for name, (mem, sc) in A.items():
            tr = mm.get(bank, mem, seen); bank.Tr = bank.S; st = mm.get(bank, mem, seen); bank.Tr = live; om = [ora['mean' if mem[0] == 'mean' else mm.K[mem][c], c] for c in seen]
            for arm, B in (('static', st), ('transported', tr), ('oracle', om)): p, _ = predict(d['test'], L, B, seen, sc); pred.setdefault(f'pred|{name}|{arm}', np.full((5, len(run.y)), -1, np.int16))[i, rows] = p
        print(job, 'session', t, f'{time.time()-t0:.0f}s', flush=True)
    save('oracle', job, A, best, t0, y=run.y, encode_seconds=te, feature_check=err, sessions=np.array(run.sessions), **pred)


if __name__ == '__main__':
    kind, job = sys.argv[1:]; d, s, T = job.split(':'); dict(main=main_run, scarcity=scarcity, oracle=oracle)[kind](job, core.Run(d, int(s), int(T)))
