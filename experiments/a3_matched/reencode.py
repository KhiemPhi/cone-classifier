"""Rebuild the deleted 50-task feature cache of one run from its saved checkpoints (inference only, no training), then run compute.py on it and delete
the cache again. Test features are written for the last task only. Usage: reencode.py DATASET:SEED:50 ..."""
import glob
import os
import sys
import time

import numpy as np
import torch

from experiments.a1 import core
from experiments.a1.trajectory import features, save
from experiments.a3.regimes import Stream
from experiments.a3_matched import compute
from utils.data_manager import DataManager
from utils.inc_net import NetConfig, initialize


def rebuild(job):
    ds, seed, T = job.split(':'); t0 = time.time(); run = core.Run(ds, int(seed), int(T)); a = run.a; dm = DataManager(a['dataset'], a['shuffle'], a['seed'], a['init_cls'], a['increment'], a)
    assert T == '50' and dm._class_order == run.order and dm.y_train.tolist() == run.meta['y_train'] and dm.y_test.tolist() == run.meta['y_test']
    cfg = NetConfig(**run.meta['router']); model, _, params = initialize(cfg); params = list(params); ck = run.cache.replace('/cache/', '/checkpoints/')
    def router(t):
        with torch.no_grad():
            for q, v in zip(params, torch.load(f'{ck}/task_{t:03d}.pt')): q.copy_(v)
    for t in range(1, run.T+1):
        rows = dm.get_task_rows(t-1); x = Stream(dm.train_eval, rows, 4); old = None
        if t > 1: old = features(model, x, cfg)   # the router of task t-1 is still loaded
        router(t); new = features(model, x, cfg); d = dict(task=t, classes=dm.get_task_classes(t-1), rows=torch.as_tensor(rows), y=torch.as_tensor(dm.y_train[rows]), old=old, new=new)
        if t == run.T: d.update(test=features(model, Stream(dm.test_eval, range(len(dm.y_test)), 4), cfg), test_rows=torch.arange(len(dm.y_test)))
        save(d, f'{run.cache}/task_{t:03d}.pt')
    print(job, f're-encoded in {time.time()-t0:.0f}s', flush=True); del model; torch.cuda.empty_cache(); return run.cache


if __name__ == '__main__':
    for job in sys.argv[1:]:
        if os.path.exists(f"{compute.OUT}/q_{job.replace(':', '_')}.npz"): print('exists', job); continue
        cache = rebuild(job); compute.run_job(job)
        for f in glob.glob(f'{cache}/task_*.pt'): os.remove(f)
