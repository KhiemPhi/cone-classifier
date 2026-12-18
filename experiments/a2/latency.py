"""Phase 3 benchmark: scoring latency, end-to-end latency with the encoder, throughput, peak working memory and persistent memory.
ImageNet-R, seed 1993, final session (200 classes). Run on an idle GPU. Scoring starts from raw 768-d features and ends with a label.
Precomputation (whitening the stored rays, Gram matrices, factorisations) is timed separately. Medians over repeated runs after
warm-up, CUDA-synchronised. The original iterative SoftHull (experiments/a1/core.py) exists only in float64."""
import json
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2 import engine as E
from utils import cones as M
from utils.inc_net import NetConfig, initialize

BATCHES = (1, 32, 128, 512); DEV = core.DEV; TAU = .03


def clock(f, reps, warm=10):
    for _ in range(warm): f()
    ts = []
    for _ in range(reps): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
    return float(np.median(ts)), float(np.percentile(ts, 25)), float(np.percentile(ts, 75))


def peak(f):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); f(); torch.cuda.synchronize(); return (torch.cuda.max_memory_allocated()-base)/1e6


class Closed:
    """Methods with a closed form, in a chosen precision. prepare() is the precomputation; score(x) maps raw features to labels."""

    def __init__(self, kind, rays, w, L, dtype, reg='l2', lam=.01): self.kind, self.raw, self.w, self.L0, self.dtype, self.reg, self.lam = kind, rays, w, L, dtype, reg, lam

    def prepare(self):
        L = self.L0.double(); G = M.normalize(self.raw.double()@L); self.L = L.to(self.dtype)
        if self.kind in ('exact', 'subspace'):
            if self.kind == 'exact': self.ex = E.Exact(G, self.w, self.reg, self.lam, self.dtype)
            else: P, _ = E.penalty(G@G.transpose(1, 2), self.w, self.reg, self.lam); R = torch.linalg.cholesky(P); self.E = torch.linalg.solve_triangular(R, G, upper=False).to(self.dtype)
        self.G = G.to(self.dtype).reshape(-1, G.shape[-1]); self.C, self.K = G.shape[:2]; return self

    def score(self, x):
        q = M.normalize(M.normalize(x.to(self.dtype))@self.L)
        if self.kind == 'exact': return self.ex.solve(q).argmin(0)
        if self.kind == 'subspace': z = torch.einsum('bd,ckd->cbk', q, self.E); return (-(z*z).sum(-1)).argmin(0)
        b = (q@self.G.T).view(len(q), self.C, self.K)
        if self.kind == 'nearest': return b.amax(-1).argmax(1)
        return torch.logsumexp(b/TAU, -1).argmax(1)   # soft multi-mean


def main():
    m = E.final_memory('imagenetr', 1993); L = m['L'].to(DEV); rows = []; test = m['test']; g = torch.Generator().manual_seed(0)
    mem = {K: (torch.stack(m['rays'][K]).to(DEV), torch.stack([E.weights(n) for n in m['counts'][K]]).to(DEV)) for K in (1, 2, 12)}
    means = torch.stack(m['mean']).to(DEV); C = len(means)
    methods = [('class mean', 'nearest', (means, torch.ones(C, 1, device=DEV)), 'l2', .01), ('hard multi-mean K2', 'nearest', mem[2], 'l2', .01), ('soft multi-mean K2', 'soft', mem[2], 'l2', .01),
               ('subspace K2', 'subspace', mem[2], 'l2', .01), ('SoftHull K2 exact, l2', 'exact', mem[2], 'l2', .01), ('SoftHull K2 exact, ew', 'exact', mem[2], 'ew', .01/12),
               ('SoftHull K1 exact', 'exact', mem[1], 'l2', .01), ('soft multi-mean K12', 'soft', mem[12], 'l2', .01), ('subspace K12', 'subspace', mem[12], 'l2', .01)]
    cfg = NetConfig(**core.Run('imagenetr', 1993).meta['router']); model, _, params = initialize(cfg); model.eval()
    nparam = sum(p.numel() for p in model.parameters()); lora = sum(p.numel() for p in params)
    stored = lambda r, w: r.numel()*4+w.numel()*4; metric_bytes = 768*768*4
    for B in BATCHES:
        x = test[torch.randperm(len(test), generator=g)[:B]].to(DEV); img = torch.randn(B, 3, 224, 224, device=DEV)
        with torch.no_grad():
            enc = clock(lambda: model(img), 20 if B <= 128 else 10, 3); enc_peak = peak(lambda: model(img))
            for name, kind, (r, w), reg, lam in methods:
                for dt in (torch.float32, torch.float64):
                    s = Closed(kind, r, w, L, dt, reg, lam); pre = clock(lambda: s.prepare(), 5, 1); s.prepare(); t = clock(lambda: s.score(x), 50); pk = peak(lambda: s.score(x))
                    rows.append(dict(method=name, dtype=str(dt)[6:], batch=B, scoring_ms=1000*t[0], scoring_iqr_ms=[1000*t[1], 1000*t[2]], end_to_end_ms=1000*(t[0]+enc[0]), encoder_ms=1000*enc[0],
                                     throughput_scoring_per_s=B/t[0], throughput_end_to_end_per_s=B/(t[0]+enc[0]), precompute_ms=1000*pre[0], peak_working_mb=pk, encoder_peak_mb=enc_peak,
                                     stored_vectors_mb=stored(r, w)/1e6, metric_mb=metric_bytes/1e6, vectors=int(r.shape[0]*r.shape[1])))
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ('scoring_iqr_ms',)}, flush=True)
            for K in (2, 12):   # original iterative SoftHull, float64: all distances, and the pruned argmin (prediction only)
                r, w = mem[K]; sc = core.Scorer(x, L); pre = clock(lambda: core.Scorer(x, L).prepare(list(r)), 5, 1); sc.prepare(list(r)); reps = 20 if K == 2 or B <= 32 else 5
                for what, f in (('all distances', lambda: sc.dist('cone', .01, 'l2')), ('argmin, pruned', lambda: sc.pred(list(range(C)), 'cone', .01, 'l2'))):
                    t = clock(f, reps, 2); pk = peak(f)
                    rows.append(dict(method=f'SoftHull K{K} iterative ({what})', dtype='float64', batch=B, scoring_ms=1000*t[0], scoring_iqr_ms=[1000*t[1], 1000*t[2]], end_to_end_ms=1000*(t[0]+enc[0]), encoder_ms=1000*enc[0],
                                     throughput_scoring_per_s=B/t[0], throughput_end_to_end_per_s=B/(t[0]+enc[0]), precompute_ms=1000*pre[0], peak_working_mb=pk, encoder_peak_mb=enc_peak,
                                     stored_vectors_mb=stored(r, w)/1e6, metric_mb=metric_bytes/1e6, vectors=int(r.shape[0]*r.shape[1])))
                    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k not in ('scoring_iqr_ms',)}, flush=True)
    out = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, encoder='ViT-B/16 + LoRA rank 8, float32, synthetic 224x224 inputs', encoder_params=nparam, lora_params=lora,
               encoder_mb_float32=nparam*4/1e6, classes=C, rows=rows)
    with open(f'{E.OUT}/latency.json', 'w') as f: json.dump(out, f, indent=1)
    print('DONE latency')


if __name__ == '__main__':
    main()
