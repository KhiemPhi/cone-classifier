"""Post-hoc fairness check, added after the 100-task test results were seen: baselines re-tuned on the selected arm's own rays (policy B, m = 10).
Settings come from the stage-1 CV table only. Usage: sensitivity.py JOB... (skips finished runs), or sensitivity.py report."""
import os
import sys
import time

import numpy as np

from experiments.a1 import core
from experiments.a2.policies import predict, replay
from experiments.a2.report import DS, DST, NAME, RES, SEEDS, ci, est, load, md

MEM = ('B', 10); ARMS = {'soft, tau 0.03': ('soft', .03), 'SoftHull, l2 0.1': ('l2', .1), 'selected (ew)': ('ew', 1/12)}


def run_job(job):
    f = f"{RES}/sens_{job.replace(':', '_')}"
    if os.path.exists(f+'.npz'): return
    d, s, T = job.split(':'); run = core.Run(d, int(s), int(T)); t0 = time.time()
    for t, z, L, bank, store in replay(run, [MEM]): pass
    o = run.order; rows = z['test_rows'].numpy(); out = {}
    for a, sc in ARMS.items(): v = np.full(len(run.y), -1, np.int16); v[rows] = predict(z['test'], L, store[''].get(bank, MEM, o), o, sc)[0]; out[f'pred|{a}'] = v
    m = np.load(f"{RES}/main_{job.replace(':', '_')}.npz")['pred|10 B ew'][-1]; assert (m == out['pred|selected (ew)']).all(), 'selected arm differs from the frozen run'
    np.savez_compressed(f+'.tmp.npz', y=run.y, **out); os.replace(f+'.tmp.npz', f+'.npz'); print('done', job, f'{time.time()-t0:.0f}s', flush=True)


def report():
    rows = []
    for a in list(ARMS)[:2]:
        r = [a]
        for d in DS: z = load('sens', d); assert len(z) == len(SEEDS), d; r.append(ci(est({s: ((v['pred|selected (ew)'] == v['y'])*1.-(v[f'pred|{a}'] == v['y']), v['y']) for s, v in z.items()})))
        rows.append(r)
    os.makedirs(DST, exist_ok=True); open(f'{DST}/a2_sensitivity.md', 'w').write('# Selected arm minus baselines re-tuned on the same rays (post-hoc, last accuracy, 100 tasks, not in the primary family)\n\n'+md(['baseline', *(NAME[d] for d in DS)], rows)); print('sensitivity written')


if __name__ == '__main__':
    report() if sys.argv[1] == 'report' else [run_job(j) for j in sys.argv[1:]]
