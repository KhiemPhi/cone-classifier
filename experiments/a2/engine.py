"""Phase A2 engine: SoftHull with per-generator support weights, an exact solver for K <= 2, and an NNLS reference.

The A1 engine (experiments/a1/core.py) is imported and never modified. Objective, for a whitened unit query q and whitened unit
rays G (K x d) of one class, a >= 0:
    f(a) = ||q - G^T a||^2 + pen(a) = 1 + a'Pa - 2c'a,   c = Gq (minus lam/2 for l1)
    none: P = H;  l2: P = H + lam I;  kl2: P = H + lam K/12 I;  ew: P = H + lam diag(1/w);  l1: P = H, c = Gq - lam/2
with H = GG^T and w the class's normalised support weights (n_k / n_c).
"""
import os

import numpy as np
import torch
from scipy.optimize import nnls
from sklearn.cluster import KMeans

from experiments.a1 import core
from utils import cones as M

DEV = core.DEV; OUT = f'{core.RESEARCH}/logs/phaseA2'; REGS = ('none', 'l2', 'kl2', 'ew', 'l1')


# ---------------------------------------------------------------- rays with their populations
def rays_w(x, L, ks, seed):
    """core.rays plus the k-means population of every ray. Same PCA, same KMeans call, so the rays are identical; the labels come
    from the same fit. Returns {k: (rays K x 768 float64, counts K int64)}. Zero-population rays are dropped explicitly (sklearn
    relocates empty clusters, so none is expected; the number dropped is returned as well)."""
    z = M.normalize(x@L); ev, U = torch.linalg.eigh(z@z.T); keep = ev > 1e-12*ev[-1]; keep[:-core.RANK] = False
    sd = ev[keep].sqrt(); coord = (U[:, keep]*sd).cpu().float().numpy(); V = (z.T@U[:, keep])/sd; out = {}; dropped = 0
    for k in ks:
        kk = min(k, len(x)); km = KMeans(kk, n_init=4, random_state=seed).fit(coord); c = torch.as_tensor(km.cluster_centers_, dtype=torch.float32)
        c = (c/c.norm(dim=1, keepdim=True).clamp_min(1e-12)).to(x.device).double()@V.T; bad = c.norm(dim=1) < 1e-10
        if bad.any(): c[bad] = z[:1]
        n = np.bincount(km.labels_, minlength=kk); ok = n > 0; dropped += int((~ok).sum())
        out[k] = (M.inverse_directions(c, L).double()[torch.as_tensor(ok, device=c.device)], torch.as_tensor(n[ok]))
    return out, dropped


def weights(counts):
    """Normalised support weights: strictly positive, sum to one."""
    n = torch.as_tensor(counts, dtype=torch.double); assert (n > 0).all(); return n/n.sum()


# ---------------------------------------------------------------- penalties
def penalty(H, w, reg, lam):
    """(P, shift): objective a'Pa - 2(b - shift)'a. H: C x K x K, w: C x K."""
    K = H.shape[-1]; I = torch.eye(K, dtype=H.dtype, device=H.device)
    if reg == 'none': return H, 0.
    if reg == 'l2': return H+lam*I, 0.
    if reg == 'kl2': return H+lam*K/12*I, 0.
    if reg == 'ew': return H+lam*torch.diag_embed(1/w.to(H)), 0.
    if reg == 'l1': return H, lam/2
    raise ValueError(reg)


# ---------------------------------------------------------------- exact solver, K = 1 or 2
class Exact:
    """Closed-form SoftHull for classes with one or two rays, all classes at once.

    Precomputation (float64, once per memory): P, its Cholesky factor R (P = R'R) and E = R^-T G, so that for the unconstrained
    minimiser z = R^-T c = E q - shift R^-T 1 and the minimum is -|z|^2. Computing z from E (rather than from c) avoids the
    cancellation that makes nearly collinear rays inaccurate in float32. Candidates (the problem is convex, so the smallest
    feasible candidate is the optimum): a = 0; one ray, a_k = max(c_k, 0) / P_kk; both rays, if R is well conditioned and both
    coefficients are positive. Identical or opposite rays (det(P) ~ 0, only possible without a penalty) need no interior
    candidate: the cone is then a ray or a line, which the one-ray candidates cover."""

    def __init__(self, G, w, reg, lam, dtype=torch.float64, eps=1e-14):
        G = G.double(); C, K, d = G.shape; assert K in (1, 2); H = G@G.transpose(1, 2); P, sh = penalty(H, w, reg, lam)
        self.K, self.dtype, self.shift = K, dtype, sh; self.G = G.to(dtype); self.dg = P.diagonal(dim1=1, dim2=2).to(dtype)
        if K == 2:
            det = P[:, 0, 0]*P[:, 1, 1]-P[:, 0, 1]**2; self.ok = det > eps*P[:, 0, 0]*P[:, 1, 1]
            Ps = torch.where(self.ok[:, None, None], P, torch.eye(2, dtype=P.dtype, device=P.device)); R = torch.linalg.cholesky(Ps).transpose(1, 2)
            E = torch.linalg.solve_triangular(R.transpose(1, 2), G, upper=False); s = torch.linalg.solve_triangular(R.transpose(1, 2), torch.ones(C, 2, 1, dtype=P.dtype, device=P.device), upper=False)[..., 0]
            self.E, self.zs, self.R = E.to(dtype), (sh*s).to(dtype), R.to(dtype)

    def solve(self, q, coef=False):
        """q: B x d whitened unit queries. Returns the objective minus 1 (C x B) and optionally the coefficients (C x B x K)."""
        q = q.to(self.dtype); c = torch.einsum('bd,ckd->cbk', q, self.G)-self.shift; a1 = c.clamp_min(0)/self.dg[:, None]
        v = -(a1*c.clamp_min(0)); best, j = v.min(-1)
        if self.K == 1: return (best, a1) if coef else best
        z = torch.einsum('bd,ckd->cbk', q, self.E)-self.zs[:, None]; R = self.R[:, None]
        b2 = z[..., 1]/R[..., 1, 1]; b1 = (z[..., 0]-R[..., 0, 1]*b2)/R[..., 0, 0]
        inside = (b1 > 0) & (b2 > 0) & self.ok[:, None]; vi = torch.where(inside, -(z*z).sum(-1), torch.full_like(best, float('inf')))
        use = vi < best; best = torch.where(use, vi, best)
        if not coef: return best
        one = torch.zeros_like(a1).scatter_(-1, j[..., None], a1.gather(-1, j[..., None])); a = torch.where(use[..., None], torch.stack([b1, b2], -1), one)
        return best, a


# ---------------------------------------------------------------- reference solver (CPU, float64, active set)
def reference(G, w, q, reg, lam):
    """Lawson-Hanson NNLS on the stacked least-squares problem min_{a >= 0} |[G^T; sqrt(D)] a - [q; 0]|^2 = 1 + a'Pa - 2c'a, with
    D = P - H the diagonal penalty. Uses G directly (no factorisation of P), so it stays exact when P is singular, e.g. for duplicated
    rays or more rays than the dimension they span. (A first version factorised P and lost accuracy in that case; see
    reports/a2_invariance.md.) Not for l1. G: K x d, w: K, q: B x d (unit rows). Returns (objective minus 1, coefficients)."""
    assert reg != 'l1'; G = G.double().cpu(); q = q.double().cpu(); H = (G@G.T)[None]; P, _ = penalty(H, torch.as_tensor(w)[None], reg, lam)
    D = (P-H)[0].diagonal().numpy(); A = np.vstack([G.T.numpy(), np.diag(np.sqrt(D))]); K = len(G); val = np.empty(len(q)); C = np.empty((len(q), K))
    for i, t in enumerate(q.numpy()):
        a, r = nnls(A, np.concatenate([t, np.zeros(K)]), maxiter=100*K); C[i] = a; val[i] = r*r-t@t
    return val, C


# ---------------------------------------------------------------- scorer for any K and any penalty
class WScorer:
    """Like core.Scorer, for memories given as lists of (rays, weights). Classes are grouped by ray count (no padding)."""

    def __init__(self, q, L, chunk=2048): self.q = M.normalize(M.normalize(q.double().to(DEV))@L); self.L = L; self.chunk = chunk; self.worst = 0.; self.solved = 0

    def prepare(self, mem):
        g = {}
        for i, (r, w) in enumerate(mem): g.setdefault(len(r), []).append(i)
        self.groups = [(torch.tensor(ix, device=DEV), M.normalize(torch.stack([mem[i][0].to(DEV) for i in ix]).double()@self.L), torch.stack([torch.as_tensor(mem[i][1]) for i in ix]).double().to(DEV)) for k, ix in sorted(g.items())]
        self.C = len(mem); return self

    def dist(self, reg, lam, tol=1e-9, exact=True):
        """Objective (with the constant 1) for every query and class."""
        out = torch.empty(len(self.q), self.C, dtype=torch.double, device=DEV)
        for ix, G, w in self.groups:
            if exact and G.shape[1] <= 2:
                ex = Exact(G, w, reg, lam)
                for lo in range(0, len(self.q), self.chunk): out[lo:lo+self.chunk, ix] = 1+ex.solve(self.q[lo:lo+self.chunk]).T
                continue
            P, sh = penalty(G@G.transpose(1, 2), w, reg, lam); lip = torch.linalg.eigvalsh(P)[:, -1].clamp_min(1e-12)
            for lo in range(0, len(self.q), self.chunk):
                c = torch.einsum('bd,ckd->cbk', self.q[lo:lo+self.chunk], G)-sh; a, res = core.solve(P, c, 'cone', tol, lip=lip); self.worst = max(self.worst, res)
                out[lo:lo+self.chunk, ix] = (1+((a@P)*a).sum(-1)-2*(a*c).sum(-1)).T
        return out

    def pred(self, classes, reg, lam, tol=1e-9): return np.array(classes)[self.best(reg, lam, tol)[1].cpu().numpy()].astype(np.int16)

    def best(self, reg, lam, tol=1e-9):
        """(smallest objective minus 1, its class index) per query. Exact argmin with the A1 pruning: a class is solved only if a lower bound (sign constraint dropped, penalty dropped for l1)
        does not exceed the best feasible value over all classes. K <= 2 groups are solved in closed form."""
        best = []; val = lambda a, P, c: ((a@P)*a).sum(-1)-2*(a*c).sum(-1); pre = []
        for ix, G, w in self.groups:
            if G.shape[1] <= 2: pre.append(('exact', ix, Exact(G, w, reg, lam))); continue
            H = G@G.transpose(1, 2); P, sh = penalty(H, w, reg, lam); Pl = H if reg == 'l1' else P
            ev, U = torch.linalg.eigh(Pl); inv = torch.where(ev > 1e-10*ev[:, -1:], 1/ev.clamp_min(1e-300), torch.zeros_like(ev))
            pre.append(('iter', ix, (G, P, sh, U, inv, torch.linalg.eigvalsh(P)[:, -1].clamp_min(1e-12))))
        for lo in range(0, len(self.q), self.chunk):
            q = self.q[lo:lo+self.chunk]; D = torch.full((len(q), self.C), float('inf'), dtype=torch.double, device=DEV); low = D.clone(); work = []
            for kind, ix, z in pre:
                if kind == 'exact': D[:, ix] = z.solve(q).T; low[:, ix] = D[:, ix]; continue
                G, P, sh, U, inv, lip = z; b = torch.einsum('bd,ckd->cbk', q, G); c = b-sh; cl = b if reg == 'l1' else c
                u = cl@U; low[:, ix] = -((u*u)*inv[:, None]).sum(-1).T; a = ((u*inv[:, None])@U.transpose(1, 2)).clamp_min(0)
                up = -((a*c).sum(-1).clamp_min(0)**2/((a@P)*a).sum(-1).clamp_min(1e-300)); up = torch.minimum(up, -(c.clamp_min(0)**2/P.diagonal(dim1=1, dim2=2)[:, None]).amax(-1))
                D[:, ix] = up.T; work.append((ix, P, c, lip))
            cut = D.amin(1, keepdim=True)+1e-9; keep = low <= cut
            for ix, P, c, lip in work:
                cc, bb = keep[:, ix].T.nonzero(as_tuple=True); n = max(1, int(6e7)//P.shape[-1]**2); self.solved += len(cc); D[:, ix] = torch.where(keep[:, ix], D[:, ix], torch.full_like(D[:, ix], float('inf')))
                for j in range(0, len(cc), n):
                    u, v = cc[j:j+n], bb[j:j+n]; pp, rhs = P[u], c[u, v][:, None]; a, res = core.solve(pp, rhs, 'cone', tol, lip=lip[u]); self.worst = max(self.worst, res); D[v, ix[u]] = val(a, pp, rhs)[:, 0]
            best.append(D.min(1))
        return torch.cat([b.values for b in best]), torch.cat([b.indices for b in best])


# ---------------------------------------------------------------- cached final-session memories
def final_memory(ds, seed, T=100, ks=(1, 2, 4, 8, 12)):
    """Final-session transported rays with their counts, class means, metric and test features; cached in OUT/mem_*.pt."""
    f = f'{OUT}/mem_{ds}_{seed}_t{T}.pt'
    if os.path.exists(f): return torch.load(f, weights_only=False)   # written by this function
    run = core.Run(ds, seed, T); s0 = run.a['seed']; counts = {}; info = dict(dropped=0)
    def build(c, x, Ltr, Lst):
        r, dr = rays_w(x, Ltr, ks, s0+c); info['dropped'] += dr
        for k, (_, n) in r.items(): counts[k, c] = n
        return [('mean', x.mean(0, keepdim=True))]+[(f'r{k}', v) for k, (v, _) in r.items()]
    for t, d, Ltr, Lst, bank in core.replay(run, build): pass
    o = run.order; m = dict(order=o, y=run.y, test=d['test'], L=Ltr.cpu(), mean=[v.cpu() for v in bank.get('mean', o)], dropped=info['dropped'],
                            rays={k: [v.cpu() for v in bank.get(f'r{k}', o)] for k in ks}, rays_static={k: [v.cpu() for v in bank.get(f'r{k}', o, False)] for k in ks},
                            counts={k: [counts[k, c] for c in o] for k in ks}, n=run.n)
    os.makedirs(OUT, exist_ok=True); torch.save(m, f); return m
