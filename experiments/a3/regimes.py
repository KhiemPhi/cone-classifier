"""Original and Minimal SoftHull at other task counts (10 and 20 tasks; CIFAR-100 also at 50). Usage: regimes.py DATASET:SEED:TASKS [STOP_AFTER]

Same router recipe as experiments/a1/trajectory.py (its main() is run unchanged) and the frozen A2 arms; nothing is selected here.
Differences from A1: images are streamed instead of held in memory (same order and batch size), CIFAR-100 has 100 classes, and test
accuracy is scored after every task. Scores go to logs/phaseA3/regimes/; the feature cache is deleted once they are saved
(re-creatable from the checkpoints, which are kept)."""
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.a1 import common, core, trajectory

NC = dict(imageneta=200, imagenetr=200, cifar100=100); ARMS = ('1 class mean', '2 nearest K2', '3 soft K2', '5 reference', 'U2 ew')
OUT = f'{common.RESEARCH}/logs/phaseA3/regimes'


class Stream:
    """Stands in for the image tensor of trajectory.py: indexable by rows, and split(n) yields batches of n images."""
    def __init__(self, ds, rows, workers): self.ds, self.rows, self.workers = ds, [int(r) for r in rows], workers
    def __getitem__(self, ix): return Stream(self.ds, [self.rows[int(i)] for i in ix], self.workers)
    def split(self, n): return (x for x, _ in DataLoader(Subset(self.ds, self.rows), batch_size=n, num_workers=self.workers))


def train(ds, seed, T, stop):
    def settings(d, s):
        with open(os.path.join(os.path.dirname(__file__), '..', '..', 'configs', f'{d}_t50.json')) as f: a = json.load(f)
        a.update(common.OVERRIDES, init_cls=NC[d]//T, increment=NC[d]//T, total_sessions=T, seed=s, router='crt (seed offset 0)',
                 data_path=f'{common.RESEARCH}/datasets' + ('' if d == 'cifar100' else f'/aper/{common.FOLDER[d]}'))
        return a
    def paths(d, s): return tuple(f'{common.RESEARCH}/{k}/phaseA1/{d}_t{T}/{s}' for k in ('cache', 'checkpoints', 'logs'))
    trajectory.settings, trajectory.paths, trajectory.load_images = settings, paths, Stream
    if ds == 'cifar100':   # no file paths in this dataset; row numbers identify the images
        from utils import data; data.TVWrap.paths = property(lambda self: [f'{common.RESEARCH}/datasets/{i}' for i in range(len(self))])
    sys.argv = ['trajectory', '--dataset', ds, '--seed', str(seed)]+(['--stop-after', str(stop)] if stop else []); trajectory.main()


def score(ds, seed, T, stop):
    from experiments.a2.evaluate import arms
    from experiments.a2.policies import predict, replay
    A = {k: v for k, v in arms()[0].items() if k in ARMS}; run = core.Run(ds, seed, T); n = stop or T; run.T = n; t0 = time.time(); worst = 0.
    pred = {k: np.full((n, len(run.y)), -1, np.int16) for k in A}
    for t, d, L, bank, store in replay(run, [m for m, _ in A.values() if m[0] != 'mean']):
        mm = store['']; seen = run.order[:t*run.inc]; rows = d['test_rows'].numpy()
        for k, (mem, sc) in A.items(): p, w = predict(d['test'], L, mm.get(bank, mem, seen), seen, sc); pred[k][t-1, rows] = p; worst = max(worst, w)
    acc = {k: np.array([(p[i][p[i] >= 0] == run.y[p[i] >= 0]).mean()*100 for i in range(n)]) for k, p in pred.items()}
    spec = json.dumps(A); os.makedirs(OUT, exist_ok=True); f = f'{OUT}/{ds}_{seed}_{T}'+(f'_first{stop}' if stop else '')
    np.savez_compressed(f+'.tmp.npz', y=run.y, spec=spec, config_hash=hashlib.sha1(spec.encode()).hexdigest()[:12], worst=worst, order=np.array(run.order),
                        **{f'pred|{k}': v for k, v in pred.items()}, **{f'acc|{k}': v for k, v in acc.items()}); os.replace(f+'.tmp.npz', f+'.npz')
    for k, v in acc.items(): print(f'RESULT {ds} seed {seed} tasks {T} | {k:14s} last {v[-1]:.2f} avg-all {v.mean():.2f}', flush=True)
    print(f'scored in {time.time()-t0:.0f}s, worst residual {worst:.1e}', flush=True); return run.cache


if __name__ == '__main__':
    ds, seed, T = sys.argv[1].split(':'); seed, T = int(seed), int(T); stop = int(sys.argv[2]) if len(sys.argv) > 2 else None; assert NC[ds] % T == 0 and (T in (10, 20) or ds == 'cifar100'), 'would overwrite the A1 checkpoints'
    if not stop and os.path.exists(f'{OUT}/{ds}_{seed}_{T}.npz'): print('already scored'); sys.exit()
    train(ds, seed, T, stop); cache = score(ds, seed, T, stop)
    if not stop:
        for f in glob.glob(f'{cache}/task_*.pt'): os.remove(f)
