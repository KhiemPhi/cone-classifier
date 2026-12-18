"""Shared engine for the attribution experiments: replays a cached trajectory and scores class memories. No encoder is run."""
import json

import numpy as np
import torch
from sklearn.cluster import KMeans

from experiments.a1.common import RESEARCH
from utils import cones as M

DEV = 'cuda'; RANK = 8; ORIG = M.Options(members=1)


class Run:
    def __init__(self, ds, seed, tasks=100):
        self.ds, self.seed, self.T = ds, seed, tasks; tag = f'phaseA1/{ds}_t{tasks}/{seed}'
        self.cache, self.logs = f'{RESEARCH}/cache/{tag}', f'{RESEARCH}/logs/{tag}'
        with open(f'{self.cache}/meta.json') as f: m = self.meta = json.load(f)
        self.a = m['settings']; self.order = m['class_order']; self.inc = self.a['increment']; self.y = np.array(m['y_test']); self.ytr = np.array(m['y_train'])
        self.n = np.bincount(self.ytr, minlength=200); assert m['nb_tasks'] == tasks and self.a['router_rank'] == RANK
        self.sessions = [tasks*k//5 for k in range(1, 6)]

    def task(self, t): return torch.load(f'{self.cache}/task_{t:03d}.pt')


def ridge_factor(xo, a=1.):
    """P with ridge(xo, x, a) = I + P^T (x - xo); needs only an n x n solve."""
    k = xo@xo.T; return torch.linalg.solve(k+a*torch.trace(k)/xo.shape[1]*torch.eye(len(xo), dtype=xo.dtype, device=xo.device), xo)


def rays(x, L, ks, seed):
    """utils.cones.build_class for several ray counts at once; PCA through the n x n Gram matrix (same rays, much faster)."""
    z = M.normalize(x@L); ev, U = torch.linalg.eigh(z@z.T); keep = ev > 1e-12*ev[-1]; keep[:-RANK] = False
    sd = ev[keep].sqrt(); coord = (U[:, keep]*sd).cpu().float().numpy(); V = (z.T@U[:, keep])/sd; out = {}
    for k in ks:
        kk = min(k, len(x)); c = torch.as_tensor(KMeans(kk, n_init=4, random_state=seed).fit(coord).cluster_centers_, dtype=torch.float32)
        c = (c/c.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(x.device).double()@V.T; bad = c.norm(dim=1) < 1e-10
        if bad.any(): c[bad] = z[:1]
        out[k] = M.inverse_directions(c, L).double()
    return out


class Bank:
    """Stored class vectors, kept both as stored (static) and moved by every later ridge map (transported)."""
    def __init__(self): self.S = self.Tr = None; self.at = {}
    def step(self, P, D):
        if self.Tr is not None: self.Tr = self.Tr+(self.Tr@P.T)@D
    def add(self, items):
        i = 0 if self.S is None else len(self.S); vs = []
        for key, v in items: self.at[key] = (i, i+len(v)); i += len(v); vs.append(v)
        v = torch.cat(vs); self.S = v if self.S is None else torch.cat([self.S, v]); self.Tr = v.clone() if self.Tr is None else torch.cat([self.Tr, v])
    def get(self, name, classes, transported=True):
        B = self.Tr if transported else self.S; return [B[slice(*self.at[name, c])] for c in classes]


def replay(run, build, fit=None, on_stats=None):
    """Yields (t, d, L_tr, L_st, bank) after each task. build(c, x, L_tr, L_st) -> [(name, vectors)]; fit: mask over training rows."""
    Str = Sst = 0.; n = 0; bank = Bank()
    for t in range(1, run.T+1):
        d = run.task(t); keep = torch.ones(len(d['y']), dtype=torch.bool) if fit is None else torch.as_tensor(fit[d['rows'].numpy()])
        x = M.normalize(d['new'][keep].double()).to(DEV); yt = d['y'][keep].to(DEV); P = None
        if t > 1:
            xo = M.normalize(d['old'][keep].double()).to(DEV); P = ridge_factor(xo); D = x-xo; bank.step(P, D)
            Z = Str+(Str@P.T)@D; Str = Z+D.T@(P@Z)
        s, k = M.scatter(x, yt, d['classes']); Str = Str+s; Sst = Sst+s; n += k
        Ltr, Lst = M.metric(Str, n, run.a['shrinkage']), M.metric(Sst, n, run.a['shrinkage'])
        bank.add([((name, c), v) for c in d['classes'] for name, v in build(c, x[yt == c], Ltr, Lst)])
        if on_stats: on_stats(t, P, Str, Sst, n)
        yield t, d, Ltr, Lst, bank


# ---------------------------------------------------------------- scoring
def simplex(v):
    u = v.sort(-1, descending=True).values; css = u.cumsum(-1)-1; k = torch.arange(1, v.shape[-1]+1, device=v.device, dtype=v.dtype)
    r = (u-css/k > 0).sum(-1, keepdim=True); return (v-css.gather(-1, r-1)/r).clamp_min(0)


def solve(P, b, kind, tol=1e-7, cap=20000, lip=None):
    """argmin a'Pa - 2b'a over kind = cone (a >= 0) or convex (a >= 0, sum 1). P: C x K x K, b: C x B x K. FISTA with restarts."""
    proj = simplex if kind == 'convex' else (lambda z: z.clamp_min(0)); out = torch.zeros_like(b); ids = torch.arange(len(P), device=b.device)
    if lip is None: lip = torch.linalg.eigvalsh(P)[:, -1].clamp_min(1e-12)
    lip = lip[:, None, None]; a = proj(torch.zeros_like(b)); v = a; th = torch.ones_like(b[..., :1]); worst = 0.
    for i in range(1, cap+1):
        nxt = proj(v-(v@P-b)/lip); step = nxt-a; bad = ((v-nxt)*step).sum(-1, keepdim=True) > 0
        th = torch.where(bad, torch.ones_like(th), th); t2 = (1+(1+4*th*th).sqrt())/2; v = nxt+torch.where(bad, torch.zeros_like(th), (th-1)/t2)*step; a = nxt; th = t2
        if i % 20 == 0 or i == cap:
            res = (a-proj(a-(a@P-b))).abs().amax((1, 2)); done = res <= tol
            if i == cap: worst = float(res.max()); done[:] = True
            if done.any():
                out[ids[done]] = a[done]; k = ~done
                if not k.any(): break
                ids, P, b, lip, a, v, th = ids[k], P[k], b[k], lip[k], a[k], v[k], th[k]
    return out, worst


def penalised(H, b, lam, reg):
    """(P, c) with objective a'Pa - 2c'a (+ 1) for a >= 0."""
    K = H.shape[-1]; I = torch.eye(K, dtype=H.dtype, device=H.device)
    P = {'none': lambda: H, 'l2': lambda: H+lam*I, 'kl2': lambda: H+lam*K/12*I, 'l1': lambda: H, 'l1sq': lambda: H+lam}[reg]()
    return P, b-lam/2 if reg == 'l1' else b


def coefficients(H, b, kind, lam, reg):
    """Returns (a, objective without the constant ||q||^2 = 1, worst KKT residual)."""
    K = H.shape[-1]; I = torch.eye(K, dtype=H.dtype, device=H.device); P, c = penalised(H, b, lam, reg); worst = 0.
    if kind in ('cone', 'convex'): a, worst = solve(P, c, kind, 1e-7 if reg == 'l2' else 1e-6)
    else:
        if kind == 'subspace': N = I; a0 = torch.zeros(K, dtype=H.dtype, device=H.device)
        else:
            a0 = torch.full((K,), 1/K, dtype=H.dtype, device=H.device); N = torch.linalg.qr(torch.cat([a0[:, None], I], 1))[0][:, 1:K]   # basis of 1-perp
        if N.shape[1]:
            R = N.T@P@N; w, E = torch.linalg.eigh(R); inv = torch.where(w > 1e-10, 1/w.clamp_min(1e-300), torch.zeros_like(w))
            a = a0+((((c-(P@a0)[:, None])@N)@E)*inv[:, None])@E.transpose(1, 2)@N.T
        else: a = a0.expand_as(b).clone()
    return a, ((a@P)*a).sum(-1)-2*(a*c).sum(-1), worst


class Scorer:
    """Whitened unit queries against per-class generator lists. Classes are grouped by ray count, so no padding is ever scored."""
    def __init__(self, q, L, chunk=2048): self.q = M.normalize(M.normalize(q.double().to(DEV))@L); self.L = L; self.chunk = chunk; self.worst = 0.; self.solved = 0
    def prepare(self, mem):
        g = {}
        for i, r in enumerate(mem): g.setdefault(len(r), []).append(i)
        self.groups = [(torch.tensor(ix, device=DEV), M.normalize(torch.stack([mem[i] for i in ix])@self.L)) for k, ix in sorted(g.items())]; self.C = len(mem); return self
    def dist(self, kind, lam=.01, reg='l2', stats=False):
        out = torch.empty(len(self.q), self.C, dtype=torch.double, device=DEV); act = torch.zeros(len(self.q), self.C, dtype=torch.int16, device=DEV) if stats else None
        for ix, G in self.groups:
            H = G@G.transpose(1, 2)
            for lo in range(0, len(self.q), self.chunk):
                q = self.q[lo:lo+self.chunk]; b = torch.einsum('bd,ckd->cbk', q, G)
                if kind == 'nearest': o = 1-b.amax(-1)
                elif kind == 'soft': o = 1-lam*(torch.logsumexp(b/lam, -1)-np.log(b.shape[-1]))
                else:
                    a, o, w = coefficients(H, b, kind, lam, reg); o = 1+o; self.worst = max(self.worst, w)
                    if stats: act[lo:lo+self.chunk, ix] = (a.abs() > 1e-6).sum(-1).T.to(torch.int16)
                out[lo:lo+self.chunk, ix] = o.T
        return (out, act) if stats else out
    def _argmin(self, kind, lam, reg):
        """Exact argmin for cone / convex. A class is solved only if its lower bound (sign constraint dropped) does not exceed
        the best upper bound (a feasible point) over all classes."""
        best = []; free = 'subspace' if kind == 'cone' else 'affine'; tol = 1e-7 if reg == 'l2' else 1e-6; val = lambda a, P, c: ((a@P)*a).sum(-1)-2*(a*c).sum(-1)
        for lo in range(0, len(self.q), self.chunk):
            q = self.q[lo:lo+self.chunk]; D = torch.full((len(q), self.C), float('inf'), dtype=torch.double, device=DEV); low = D.clone(); parts = []
            for ix, G in self.groups:
                H = G@G.transpose(1, 2); b = torch.einsum('bd,ckd->cbk', q, G); P, c = penalised(H, b, lam, reg); dg = P.diagonal(dim1=1, dim2=2)[:, None]
                a, o, _ = coefficients(H, b, free, 0. if reg == 'l1' else lam, 'none' if reg == 'l1' else reg); low[:, ix] = o.T   # l1 >= 0, so the unpenalised bound holds
                if kind == 'cone':
                    a = a.clamp_min(0); up = -((a*c).sum(-1).clamp_min(0)**2/((a@P)*a).sum(-1).clamp_min(1e-300)); up = torch.minimum(up, -(c.clamp_min(0)**2/dg).amax(-1))
                else: up = torch.minimum(val(simplex(a), P, c), (dg-2*c).amin(-1))
                D[:, ix] = up.T; parts.append((ix, P, c, torch.linalg.eigvalsh(P)[:, -1].clamp_min(1e-12)))
            cut = D.amin(1, keepdim=True)+1e-9; keep = low <= cut; D[~keep] = float('inf')
            for ix, P, c, lip in parts:
                cc, bb = keep[:, ix].T.nonzero(as_tuple=True); n = max(1, int(6e7)//P.shape[-1]**2); self.solved += len(cc)
                for j in range(0, len(cc), n):
                    u, w = cc[j:j+n], bb[j:j+n]; pp, rhs = P[u], c[u, w][:, None]; a, res = solve(pp, rhs, kind, tol, lip=lip[u]); self.worst = max(self.worst, res); D[w, ix[u]] = val(a, pp, rhs)[:, 0]
            best.append(D.argmin(1))
        return torch.cat(best)
    def pred(self, classes, kind, lam=.01, reg='l2'):
        j = self._argmin(kind, lam, reg) if kind in ('cone', 'convex') else self.dist(kind, lam, reg).argmin(1)
        return np.array(classes)[j.cpu().numpy()].astype(np.int16)
