"""Step 5: scoring latency and storage against ray count (run on an idle machine). 200 classes, final session, seed 1993."""
import json
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a1.geometry import KS, OUT

METHODS = (('nearest', '-', 0.), ('soft', '-', .1), ('subspace', 'l2', .01), ('affine', 'l2', .01), ('convex', 'l2', .01), ('cone', 'none', 0.), ('cone', 'l2', .01), ('cone', 'l2', 1.))


def clock(f, reps):
    f(); ts = []
    for _ in range(reps): torch.cuda.synchronize(); t = time.perf_counter(); f(); torch.cuda.synchronize(); ts.append(time.perf_counter()-t)
    return float(np.median(ts))


def main():
    res = []
    for ds in sys.argv[1:] or ('imagenetr',):
        run = core.Run(ds, 1993)
        for t, d, L, _, bank in core.replay(run, lambda c, x, a, b: [('mean', x.mean(0, keepdim=True))]+[(f'r{k}', v) for k, v in core.rays(x, a, KS, run.a['seed']+c).items()]): pass
        for batch, dev in ((1024, 'cuda'), (1, 'cuda'), (1, 'cpu')):
            core.DEV = dev; q = d['test'][torch.randperm(len(d['test']), generator=torch.Generator().manual_seed(0))[:batch]]
            for name in ('mean', *(f'r{k}' for k in KS)):
                mem = [v.to(dev) for v in bank.get(name, run.order)]; s = core.Scorer(q, L.to(dev)).prepare(mem); n = sum(map(len, mem))
                for kind, reg, lam in ((('nearest', '-', 0.),) if name == 'mean' else METHODS):
                    full = clock(lambda: s.dist(kind, lam, reg), 5); pr = clock(lambda: s.pred(run.order, kind, lam, reg), 5) if kind in ('cone', 'convex') else full
                    res.append(dict(dataset=ds, device=dev, batch=batch, memory=name, kind=kind, reg=reg, lam=lam, ms_per_query_all_distances=1000*full/batch, ms_per_query_argmin=1000*pr/batch, vectors=n, vector_mb_float32=n*768*4/1e6)); print(res[-1], flush=True)
            core.DEV = 'cuda'
    with open(f'{OUT}/latency.json', 'w') as f: json.dump(dict(gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(), dtype='float64', metric_mb_float32=768*768*4/1e6, rows=res), f, indent=1)


if __name__ == '__main__':
    main()
