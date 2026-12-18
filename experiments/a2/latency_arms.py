"""Scoring latency of the frozen arms with their real ray counts (ImageNet-R, seed 1993, final session, 200 classes). Run on an idle
machine, nothing else on the GPU. From raw features to labels, prepared memories, float64, synchronised, medians after warm-up."""
import json
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a2.engine import OUT, WScorer
from experiments.a2.evaluate import arms
from experiments.a2.latency import clock, peak
from experiments.a2.policies import TOL, replay
from utils import cones as M


def main():
    A, best = arms(); run = core.Run('imagenetr', 1993); rows = []
    for t, d, L, bank, store in replay(run, [m for m, _ in A.values() if m[0] != 'mean']): pass
    mm = store['']; o = run.order; g = torch.Generator().manual_seed(0)
    for B in (1, 32, 128, 512):
        x = d['test'][torch.randperm(len(d['test']), generator=g)[:B]].to(core.DEV)
        for name, (mem, sc) in A.items():
            st = mm.get(bank, mem, o); simple = sc[0] in ('nearest', 'soft', 'subspace'); s = (core.Scorer(x, L).prepare([r for r, _ in st]) if simple else WScorer(x, L).prepare(st))
            a = {'nearest': ('nearest',), 'soft': ('soft', sc[-1]), 'subspace': ('subspace', sc[-1], sc[1]) if sc[0] == 'subspace' else None}.get(sc[0])
            def f():
                s.q = M.normalize(M.normalize(x.double())@L); return s.pred(o, *a) if simple else s.pred(o, *sc, TOL)
            q = clock(f, 20 if B <= 32 else 8, 2); n = sum(len(r) for r, _ in st); rows.append(dict(arm=name, batch=B, scoring_ms=1000*q[0], iqr_ms=[1000*q[1], 1000*q[2]], peak_working_mb=peak(f), vectors=n, vectors_mb_float32=n*768*4/1e6, weights_mb=n*4/1e6 if sc[0] == 'ew' else 0.)); print(rows[-1], flush=True)
    json.dump(dict(best=best, gpu=torch.cuda.get_device_name(), rows=rows), open(f'{OUT}/latency_arms.json', 'w'), indent=1); print('DONE latency arms')


if __name__ == '__main__':
    main()
