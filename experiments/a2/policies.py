"""Adaptive ray counts (PROTOCOL.md, policies A-D) decided at class arrival, and one scoring entry point for every arm.

An arm is (memory, scoring). Memory: ('mean',), ('A', K), ('B', m), ('C', reg, lam, m, gamma), ('D', reg, lam, m, budget).
Scoring: ('nearest',), ('soft', tau), ('subspace', reg, lam), (reg, lam) for SoftHull. The bank holds every ray set once, under
(tag, K, class); a memory is only a map class -> K, so arms that pick the same K share the same rays."""
import itertools

import numpy as np
import torch
import torch.nn.functional as Fn

from experiments.a1 import core
from experiments.a2.engine import WScorer, rays_w, weights
from utils import cones as M

KC = (1, 2, 4, 8, 12); KMAX = 12; T_LOSS = .03; MIN_N = 20; TOL = 1e-7; DEV = core.DEV


def k_b(n, m): return max(1, min(KMAX, n//m))


class Memory:
    """Policies and stored rays of one condition (tag) along one trajectory."""

    def __init__(self, mems, s0, tag=''):
        self.mems = list(dict.fromkeys(mems)); self.s0 = s0; self.tag = tag; self.K = {m: {} for m in self.mems}; self.n = {}; self.counts = {}; self.loss = {}; self.worst = 0.
        self.fixed = sorted({m[1] for m in self.mems if m[0] == 'A'}); self.seq = [m for m in self.mems if m[0] in 'CD']; self.ms = sorted({m[1] for m in self.mems if m[0] == 'B'} | {m[3] for m in self.seq})
        self.pen = sorted({m[1:4] for m in self.seq})

    def get(self, bank, mem, classes):
        if mem[0] == 'mean': return [(v, np.ones(1)) for v in bank.get((self.tag, 'mean'), classes)]
        return [(bank.get((self.tag, self.K[mem][c]), [c])[0], weights(self.counts[self.K[mem][c], c])) for c in classes]

    def task(self, X, L, bank, seen):
        """X: {class: images of the arriving task}. Returns the bank items; freezes K for every memory."""
        n = {c: len(x) for c, x in X.items()}; self.n.update(n); tab = self.table(X, L) if self.seq else None
        for mem in self.mems:
            if mem[0] == 'A': self.K[mem].update({c: mem[1] for c in X})
            if mem[0] == 'B': self.K[mem].update({c: k_b(n[c], mem[1]) for c in X})
        for mem in self.seq: self.decide(mem, X, n, L, bank, seen, tab[mem[1:4]])
        items = []
        for c, x in X.items():
            ks = sorted(set(self.fixed) | {self.K[m][c] for m in self.mems if m[0] != 'mean'}); r, dropped = rays_w(x, L, ks, self.s0+c); assert dropped == 0
            items.append(((self.tag, 'mean'), c, x.mean(0, keepdim=True)))
            for k, (v, cnt) in r.items(): items.append(((self.tag, k), c, v)); self.counts[k, c] = cnt
        return items

    def table(self, X, L):
        """Half-split distances of the task's images to candidates and to the policy-B proxies, for every penalty setting."""
        half = {}; proxy = {}; cand = {}
        for c, x in X.items():
            p = np.random.default_rng([c, 77]).permutation(len(x)); half[c] = np.zeros(len(x), int); half[c][p[len(x)//2:]] = 1
        out = {}; q = torch.cat(list(X.values())); lab = np.concatenate([np.full(len(x), c) for c, x in X.items()]); h = np.concatenate([half[c] for c in X])
        for f in (0, 1):
            for c, x in X.items():
                tr = x[torch.as_tensor(half[c] == f)] if len(x) > 1 else x; ks = sorted({k for k in KC if k <= len(x)//2 and len(x) >= MIN_N} | {min(k_b(len(x), m), len(tr)) for m in self.ms}); r, _ = rays_w(tr, L, ks, self.s0+c)
                for k in ks: (cand if k in KC and len(x) >= MIN_N else proxy)[f, c, k] = (r[k][0], weights(r[k][1]))
        al = {**proxy, **cand}; s = {f: (WScorer(q, L), [key for key in al if key[0] == f]) for f in (0, 1)}
        for f in (0, 1): s[f][0].prepare([al[key] for key in s[f][1]])
        for reg, lam, m in self.pen:
            D = {}
            for f in (0, 1):
                d = s[f][0].dist(reg, lam, TOL); self.worst = max(self.worst, s[f][0].worst); D.update({key: d[:, i] for i, key in enumerate(s[f][1])})
            out[reg, lam, m] = dict(D=D, lab=lab, half=h, q=q)
        return out

    def decide(self, mem, X, n, L, bank, seen, tab):
        kind, reg, lam, m, par = mem; K = self.K[mem]; D, lab, h = tab['D'], tab['lab'], tab['half']; q = tab['q']; inf = torch.full((len(q),), float('inf'), dtype=torch.double, device=DEV); old = inf
        if seen:
            s = WScorer(q, L).prepare(self.get(bank, mem, seen)); old = 1+s.best(reg, lam, TOL)[0]; self.worst = max(self.worst, s.worst)
        size = lambda c, f: int((h[lab == c] == f).sum()) if n[c] > 1 else 1; px = lambda f, c: D[f, c, min(k_b(n[c], m), size(c, f))]; J = {}
        for c in X:
            if n[c] < MIN_N: continue
            for k in KC:
                if k > n[c]//2: continue
                pos = []; neg = []
                for f in (0, 1):
                    held = torch.as_tensor((h != f) & (lab == c), device=DEV); rival = old
                    for j in X:
                        if j != c: rival = torch.minimum(rival, px(f, j))
                    pos.append(Fn.softplus((D[f, c, k]-rival)[held]/T_LOSS))
                    for j in X:
                        if j != c and n[j] > 1: o = torch.as_tensor((h != f) & (lab == j), device=DEV); neg.append(Fn.softplus((px(f, j)-D[f, c, k])[o]/T_LOSS))
                a = torch.cat(pos).mean(); J[c, k] = float((a+torch.cat(neg).mean())/2 if neg else a)
        self.loss[mem] = {**self.loss.get(mem, {}), **J}; free = [c for c in X if n[c] >= MIN_N]; dec = {c: k_b(n[c], m) for c in X if n[c] < MIN_N}
        if kind == 'C':
            for c in free: dec[c] = min((k for k in KC if (c, k) in J), key=lambda k: (round(J[c, k]+par*k/n[c], 9), k))
        else:
            left = par*(len(seen)+len(X))-sum(K.values())
            for i, c in enumerate(list(dec)): dec[c] = max(1, min(dec[c], left-(len(X)-i-1))); left -= dec[c]
            opts = [o for o in itertools.product(*[[k for k in KC if (c, k) in J] for c in free]) if sum(o) <= left]
            if free: dec.update(zip(free, min(opts, key=lambda o: (round(sum(J[c, k] for c, k in zip(free, o)), 9), sum(o)))))
        K.update(dec)


def replay(run, mems, fit=None, conds=None):
    """core.replay with task-level policies. conds: {tag: size per class} or None. Yields (t, data, L_tr, bank, {tag: Memory})."""
    S = 0.; n = 0; bank = core.Bank(); s0 = run.a['seed']; store = {g: Memory(mems, s0, g) for g in (conds or {'': None})}
    for t in range(1, run.T+1):
        d = run.task(t); keep = torch.ones(len(d['y']), dtype=torch.bool) if fit is None else torch.as_tensor(fit[d['rows'].numpy()]); x = M.normalize(d['new'][keep].double()).to(DEV); yt = d['y'][keep].to(DEV)
        if t > 1:
            xo = M.normalize(d['old'][keep].double()).to(DEV); P = core.ridge_factor(xo); E = x-xo; bank.step(P, E); Z = S+(S@P.T)@E; S = Z+E.T@(P@Z)
        s, k = M.scatter(x, yt, d['classes']); S = S+s; n += k; L = M.metric(S, n, run.a['shrinkage']); items = []; seen = run.order[:(t-1)*run.inc]
        for g, mm in store.items():
            X = {}
            for c in d['classes']:
                z = x[yt == c]; u = len(z) if conds is None or conds[g] is None else int(conds[g][0][c])
                X[c] = z if u >= len(z) else z[np.random.default_rng([conds[g][1], c]).permutation(len(z))[:u]]
            items += mm.task(X, L, bank, seen)
        bank.add([((key, c), v) for key, c, v in items]); yield t, d, L, bank, store


def predict(q, L, stored, classes, scoring):
    """One arm on queries q. stored: [(rays, weights)]. Returns (predictions, worst KKT residual)."""
    if scoring[0] in ('nearest', 'soft', 'subspace'):
        s = core.Scorer(q, L).prepare([r for r, _ in stored]); a = dict(nearest=('nearest',), soft=('soft', *scoring[1:]), subspace=('subspace', scoring[-1], scoring[1]) if scoring[0] == 'subspace' else None)[scoring[0]]; return s.pred(classes, *a), s.worst
    s = WScorer(q, L).prepare(stored); return s.pred(classes, *scoring, TOL), s.worst
