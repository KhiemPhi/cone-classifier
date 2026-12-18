"""Training images under the final router (inference only, from the saved checkpoint), for cross-validation."""
import os
import sys

import torch
from torch.utils.data import DataLoader

from experiments.a1 import core
from utils.data_manager import DataManager
from utils.inc_net import NetConfig, initialize

for job in sys.argv[1:]:
    ds, seed, T = job.split(':'); r = core.Run(ds, int(seed), int(T)); path = f'{r.cache}/train_under_{r.T:03d}.pt'
    if os.path.exists(path): print(job, 'exists'); continue
    a = r.a; dm = DataManager(a['dataset'], a['shuffle'], a['seed'], a['init_cls'], a['increment'], a); assert dm._class_order == r.order and dm.y_train.tolist() == r.meta['y_train']
    cfg = NetConfig(**r.meta['router']); model, _, params = initialize(cfg); model.eval()
    with torch.no_grad():
        for q, v in zip(params, torch.load(f"{r.cache.replace('/cache/', '/checkpoints/')}/task_{r.T:03d}.pt")): q.copy_(v)
        z = torch.cat([model(b[0].to(cfg.device)).float().cpu() for b in DataLoader(dm.train_eval, batch_size=64, num_workers=3)])
    d = r.task(r.T); err = float((z[d['rows']]-d['new']).norm()/d['new'].norm()); print(job, 'relative difference from cached features', err, flush=True); assert err < 1e-2
    torch.save(z, path+'.tmp'); os.replace(path+'.tmp', path)
