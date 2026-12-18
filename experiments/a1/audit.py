"""Step 1: integrity audit of one finished run; stores transport maps and scatters.

transport.pt (cache folder): P[t] float32 factors with W_t = I + P_t^T (x_t - xo_t), x/xo = L2-normalised new/old features of task t
(exact ridge map, see core.ridge_factor); S_transported, S_static (final cumulative scatters, float64), L_transported, L_static, count.
Per-task scatters and stage-wise maps follow exactly from these and the cached features.
"""
import json
import os
import sys

import numpy as np
import torch

from experiments.a1 import core
from utils import cones as M


def audit(ds, seed, tasks):
    r = core.Run(ds, seed, tasks); ck = r.cache.replace('/cache/', '/checkpoints/'); bad = []; n = 0; Ps = {}; keep = {}
    def stats(t, P, Str, Sst, cnt):
        if P is not None: Ps[t] = P.float().cpu()
        keep.update(S_transported=Str.cpu(), S_static=Sst.cpu(), count=cnt)
    err = 0.
    for t, d, Ltr, Lst, _ in core.replay(r, lambda c, x, a, b: [('mean', x.mean(0, keepdim=True))], on_stats=stats):
        cl = r.order[(t-1)*r.inc:t*r.inc]; rows = d['rows'].numpy(); seen = r.order[:t*r.inc]; n += len(rows)
        ok = (d['classes'] == cl and np.array_equal(rows, np.flatnonzero(np.isin(r.ytr, cl))) and np.array_equal(d['y'].numpy(), r.ytr[rows]) and
              np.array_equal(d['test_rows'].numpy(), np.flatnonzero(np.isin(r.y, seen))) and (d['old'] is None) == (t == 1) and
              all(z.shape == (m, 768) and bool(torch.isfinite(z).all()) for z, m in ((d['new'], len(rows)), (d['test'], len(d['test_rows'])), *([(d['old'], len(rows))] if t > 1 else []))) and os.path.getsize(f'{ck}/task_{t:03d}.pt') > 1e6)
        if not ok: bad.append(t)
        if t in (2, tasks):   # factor form against the repo's 768 x 768 ridge solve
            x, xo = M.normalize(d['new'].double()), M.normalize(d['old'].double()); W = M.ridge(xo, x, 1.); err = max(err, float((torch.eye(768)+Ps[t].double().T@(x-xo)-W).abs().max()))
    torch.save(dict(P=Ps, L_transported=Ltr.cpu(), L_static=Lst.cpu(), **keep), f'{r.cache}/transport.pt.tmp'); os.replace(f'{r.cache}/transport.pt.tmp', f'{r.cache}/transport.pt')
    with np.load(f'{r.logs}/predictions.npz') as z: pred_ok = all((z[k] >= 0).any() for k in z.files if k.endswith('__pred')); npred = sum(k.endswith('__pred') for k in z.files)
    with open(f'{r.logs}/trajectory.log') as f: log = f.read()
    return dict(run=f'{ds}:{seed}:{tasks}', tasks_ok=tasks-len(bad), bad_tasks=bad, train_images_covered=n == len(r.ytr), map_factor_max_error=err, predictions=npred, predictions_ok=pred_ok,
                lam1=os.path.exists(f'{r.logs}/lam1/results.json'), resumed='resuming after' in log, errors_in_log=log.count('Traceback'), transport_mb=round(os.path.getsize(f'{r.cache}/transport.pt')/1e6))


if __name__ == '__main__':
    for job in sys.argv[1:]:
        ds, s, t = job.split(':'); a = audit(ds, int(s), int(t)); print(a, flush=True)
        os.makedirs(f'{core.RESEARCH}/logs/phaseA1/attribution', exist_ok=True)
        with open(f'{core.RESEARCH}/logs/phaseA1/attribution/audit_{ds}_{s}_t{t}.json', 'w') as f: json.dump(a, f, indent=1)
