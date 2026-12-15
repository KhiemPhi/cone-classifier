"""Whitened cone memory: OPCA rays per class, shrinkage metric, NNLS cone distance.

A class is stored as K rays (k-means centres of its whitened, OPCA-projected features, mapped
back through the inverse whitening). A query's distance to a class is the strongly convex
non-negative least-squares residual
    d(q, c) = min_{a >= 0} ||q - G_c^T a||^2 + lam ||a||^2,
in the whitened space (q and rays L-whitened and L2-normalised).
"""
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.nn import functional as F


@dataclass
class Options:
    members: int = 3
    lam: float = .01
    tolerance: float = 1e-7
    max_iter: int = 2000
    eval_batch: int = 64


def normalize(x):
    return F.normalize(x, dim=-1)


def scatter(x, y, classes):
    out = torch.zeros(x.shape[1], x.shape[1], dtype=torch.double, device=x.device)
    for c in classes:
        z = x[y == c].double()
        if len(z):
            z = z - z.mean(0); out += z.T @ z
    return out, len(x)


def metric(s, count, shrinkage):
    """Cholesky factor L of the inverse shrunk covariance; features are whitened as x @ L."""
    cov = s / count
    scale = (torch.trace(cov) / len(cov)).clamp_min(1e-12)
    shrunk = (1-shrinkage)*cov + shrinkage*scale*torch.eye(len(cov), device=s.device, dtype=s.dtype)
    return torch.linalg.cholesky(torch.linalg.inv(shrunk))


def pack(memory, L):
    k = max(len(r) for member in memory for r in member)
    return torch.stack([torch.stack([F.pad(normalize(r.double() @ L), (0, 0, 0, k-len(r)))
                                    for r in member]) for member in memory])


def coefficients(q, g, opt):
    """Batched strongly convex NNLS (accelerated projected gradient), stopped on an absolute KKT residual.
    g: members x classes x rays x dims (zero padding is harmless: lam penalises padded coefficients)."""
    with torch.no_grad():
        h = g @ g.transpose(-1, -2)
        h = h + opt.lam*torch.eye(g.shape[-2], dtype=g.dtype, device=g.device)
        b = torch.einsum('bd,mckd->mcbk', q, g)
        lip = torch.linalg.eigvalsh(h)[..., -1, None, None]
        momentum = (lip.sqrt()-opt.lam**.5)/(lip.sqrt()+opt.lam**.5)
        project = lambda z: z.clamp_min(0)
        a = project(torch.zeros_like(b)); v = a.clone()
        for i in range(opt.max_iter):
            grad = v @ h - b
            nxt = project(v-grad/lip)
            v = nxt + momentum*(nxt-a); a = nxt
            if i % 10 == 0 or i == opt.max_iter-1:
                grad = a @ h - b
                residual = (a-project(a-grad)).abs().max().item()
                if residual <= opt.tolerance:
                    return a
        raise RuntimeError(f'NNLS failed: residual={residual:g}, cap={opt.max_iter}')


def distances(q, g, opt):
    cos = torch.einsum('bd,mckd->mcbk', q, g)
    a = coefficients(q.detach(), g.detach(), opt)
    # envelope gradient: differentiate the minimised objective holding a fixed
    h = g @ g.transpose(-1, -2)
    obj = q.square().sum(-1)[None, None, :] - 2*(a*cos).sum(-1)
    obj = obj + ((a @ h)*a).sum(-1) + opt.lam*a.square().sum(-1)
    return obj.mean(0).T


def score(q, memory, L, opt):
    """Cone distances (queries x classes) of raw features q to `memory` (list of members, each a list of per-class rays)."""
    g = pack(memory, L)
    with torch.no_grad():
        return torch.cat([distances(normalize(z.double() @ L), g, opt) for z in q.split(opt.eval_batch)])


def make_generators(x, k, seed):
    k = min(k, len(x)); c = KMeans(k, n_init=4, random_state=seed).fit(x.numpy()).cluster_centers_
    t = torch.tensor(c, dtype=torch.float32)
    return t / t.norm(dim=1, keepdim=True).clamp_min(1e-12)


def counts_for_budget(budget, members):
    return [budget//members + (m < budget % members) for m in range(members)]


def inverse_directions(z, L):
    return normalize(torch.linalg.solve_triangular(L.T, z.double().T, upper=True).T).float()


def build_class(raw, L, budget, seed, rank, opt):
    """OPCA rays of one class: k-means centres in the top-`rank` principal subspace of the whitened features."""
    x = normalize(raw.double() @ L)
    out = []
    moment = x.T @ x / len(x)
    _, eigenvectors = torch.linalg.eigh(moment)
    eigenvectors = eigenvectors[:, -min(rank, x.shape[1]):]
    for m, k in enumerate(counts_for_budget(budget, opt.members)):
        k = min(k, len(raw)); member_seed = seed + 100 * m
        z = make_generators((x @ eigenvectors).detach().cpu().float(), min(k, len(x)), member_seed).to(x.device).double() @ eigenvectors.T
        bad = z.norm(dim=1) < 1e-10
        if bad.any():
            z[bad] = x[:1]
        out.append(inverse_directions(z, L))
    return out


def build_cones(x, y, classes, L, budget, rank, seed, opt):
    """One cone (K = budget rays) per class; the k-means seed of class c is seed + c."""
    return [build_class(x[y == c], L, budget, seed+c, rank, opt)[0] for c in classes]


def zscore_valid(X, valid):
    v = valid.double(); n = v.sum(-1, keepdim=True).clamp_min(1)
    mu = (X*v).sum(-1, keepdim=True)/n; sd = (((X-mu)*v)**2).sum(-1, keepdim=True).div(n).sqrt()
    return torch.where(valid, (X-mu)/(sd+1e-9), torch.zeros_like(X))


def lowrank_scatter(st):
    """Class scatter from its stored rank-32 eigenpairs plus an isotropic remainder."""
    U, s_ = st['U'].double(), st['s'].double(); d = U.shape[0]; rest = max(st['tr']-float(s_.sum()), 0.)/(d-len(s_))
    return U@torch.diag(s_-rest)@U.T+rest*torch.eye(d, dtype=torch.float64)


def ridge(X, Y, a):
    """Ridge-to-identity linear map X -> Y: argmin ||XA - Y||^2 + lam ||A - I||^2, lam = a tr(X^T X)/d."""
    d = X.shape[1]; G = X.T @ X; lam = a * torch.trace(G) / d; I = torch.eye(d, dtype=X.dtype)
    return torch.linalg.solve(G + lam * I, X.T @ Y + lam * I)


def task_sum(stats, tasks_of, classes, Amap):
    """sum over tasks t of A_t^T S_t A_t (one stored scatter per task; all classes of a task share their map)."""
    ts = sorted({tasks_of[c] for c in classes})
    return sum(Amap(t).T@stats['St'][t]@Amap(t) for t in ts), sum(stats['nt'][t] for t in ts)


def hub_space(hub, classes, cur, A_from, shrinkage):
    """Hub-transported metric and per-class maps in the current space: classes of task `cur` use the identity,
    the others to_hub[task] @ A_from."""
    I = torch.eye(A_from.shape[0], dtype=torch.double)
    A = {c: (I if hub['task'][c] == cur else hub['to'][hub['task'][c]]@A_from) for c in classes}
    S, n = task_sum(hub, hub['task'], classes, lambda t: I if t == cur else hub['to'][t]@A_from)
    return metric(S, n, shrinkage), A
