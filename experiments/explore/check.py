"""Held-out check of PLAN.md. check.py run2 JOB ... (frozen round-2 settings only) | check.py report"""
import sys

import numpy as np

from experiments.explore.explore import OUT
from experiments.explore.summary import HELD, WC

R1 = {'soft, plain': 'soft|2|0|uniform|0.05', 'soft, best': 'soft|12|10|count|0.01', 'SoftHull now': 'hull|12|0|0.0833|1.0|0.0', 'class mean': 'mean'}
R2 = {'subspace, best': 'subspace|12|10|0.03', 'SoftHull, centred': 'cone|12|5|0.03'}


def load(f): z = np.load(f); return z['y'], dict(zip(z['keys'].tolist(), np.unpackbits(z['hits'], axis=1, count=len(z['y'])).astype(float)))


if sys.argv[1] == 'run2':
    from experiments.explore import round2
    round2.KS = (12,); round2.KAP = (5, 10); round2.LAM = (.03,); round2.TAU = (.01,); round2.ETA = (); [round2.run(j) for j in sys.argv[2:]]
else:
    H = {}
    for j in HELD:
        d, s = j.split(':'); y, a = load(f'{OUT}/cv_{d}_{s}.npz'); y2, b = load(f'{OUT}/cv2_{d}_{s}.npz'); assert (y == y2).all() and (a['mean'] == b['mean']).all()
        H.setdefault(d, (y, []))[1].append({**{n: a[k] for n, k in R1.items()}, **{n: b[k] for n, k in R2.items()}})
    for d, (y, r) in H.items(): print(d, len(r), 'seeds', {n: round(float(np.mean([100*x[n].mean() for x in r])), 2) for n in (*R1, *R2)})
    for A, B in (('SoftHull, centred', 'soft, best'), ('SoftHull, centred', 'subspace, best'), ('SoftHull, centred', 'SoftHull now'), ('SoftHull, centred', 'class mean'), ('SoftHull, centred', 'soft, plain'), ('SoftHull now', 'soft, plain'), ('subspace, best', 'soft, best')):
        for d, (y, r) in H.items():
            e = [x[A]-x[B] for x in r]; m = np.mean(e, 0); b = 100*(WC@np.bincount(y, m, 200))/(WC@np.bincount(y, minlength=200)); print(f'{A} minus {B} | {d:9s} {100*m.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}] seeds', [round(100*x.mean(), 2) for x in e])
