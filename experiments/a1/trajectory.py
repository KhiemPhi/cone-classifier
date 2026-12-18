"""Phase A1, step 1: adapt ONE continual router over 100 tasks and store what every memory variant needs.

Same router as `crt` in methods/softhull.py: rank-8 LoRA + cosine head trained on task 1; each later task takes one
sequential step, merged with weight 1/t. No memory is built here, so all variants see the same encoder trajectory.
Per task t, features are raw (un-normalised) float32:
  cache/.../task_XXX.pt        old: task-t training images under R_{t-1}; new: the same images under R_t;
                               test: test images of all classes seen so far under R_t (row ids in test_rows)
  checkpoints/.../task_XXX.pt  merged LoRA entries of R_t
Resumable: finished tasks are skipped. The head seed depends only on (seed, task), so a resumed run is the same run.
Usage: python -m experiments.a1.trajectory --dataset imageneta --seed 1993 [--stop-after 3]
"""
import argparse
import json
import logging
import os
import re
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.a1.common import paths, settings
from methods.base import train
from utils.data_manager import DataManager
from utils.inc_net import CosineHead, NetConfig, initialize
from utils.toolkit import seed_all


def load_images(dataset, rows, workers):
    return torch.cat([x for x, _ in DataLoader(Subset(dataset, [int(r) for r in rows]), batch_size=64, num_workers=workers)])


@torch.no_grad()
def features(model, images, cfg):
    model.eval()
    return torch.cat([model(b.to(cfg.device)).float().cpu() for b in images.split(cfg.eval_batch)])


def save(obj, path):
    torch.save(obj, path+'.tmp'); os.replace(path+'.tmp', path)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--stop-after', type=int, default=None); o = p.parse_args()
    a = settings(o.dataset, o.seed); cache, ckpt, logs = paths(o.dataset, o.seed)
    for d in (cache, ckpt, logs): os.makedirs(d, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', force=True,
                        handlers=[logging.FileHandler(f'{logs}/trajectory.log'), logging.StreamHandler(sys.stdout)])
    dm = DataManager(a['dataset'], a['shuffle'], a['seed'], a['init_cls'], a['increment'], a)
    rk, al, ep, scale = re.fullmatch(r'r(\d+)a([\d.]+)e(\d+)c([\d.]+)', a['continual_router']).groups()
    cfg = NetConfig(seed=a['seed'], model=a['backbone'], device='cuda', classes_per_task=dm.increment, epochs0=int(a['fsr_epochs']),
                    lr0=a['lr'], batch=a['batch_size'], eval_batch=64, lora_rank=int(rk), lora_alpha=float(al), num_workers=a['num_workers'])
    model, _, params = initialize(cfg); params = list(params); scale = float(scale)
    meta = dict(settings=a, router=vars(cfg), class_order=dm._class_order, nb_tasks=dm.nb_tasks, y_test=dm.y_test.tolist(), y_train=dm.y_train.tolist(),
                test_files=[os.path.relpath(f, a['data_path']) for f in dm.test_eval.paths],
                train_files=[os.path.relpath(f, a['data_path']) for f in dm.train_eval.paths],
                versions=dict(torch=torch.__version__, timm=__import__('timm').__version__, numpy=np.__version__))
    if os.path.exists(f'{cache}/meta.json'):
        with open(f'{cache}/meta.json') as f: assert json.load(f) == json.loads(json.dumps(meta)), 'settings changed; use a new output folder'
    else:
        with open(f'{cache}/meta.json', 'w') as f: json.dump(meta, f)
        save([q.detach().cpu() for q in params], f'{ckpt}/init.pt')
    nt = min(dm.nb_tasks, o.stop_after or dm.nb_tasks)
    done = 0
    while done < nt and os.path.exists(f'{cache}/task_{done+1:03d}.pt') and os.path.exists(f'{ckpt}/task_{done+1:03d}.pt'): done += 1
    if done:
        with torch.no_grad():
            for q, v in zip(params, torch.load(f'{ckpt}/task_{done:03d}.pt')): q.copy_(v)
        logging.info(f'resuming after task {done}')
    if done == nt: return
    test_images = load_images(dm.test_eval, range(len(dm.y_test)), cfg.num_workers)   # eval transform is deterministic
    for ti in range(done, nt):
        t0 = time.time(); classes = dm.get_task_classes(ti); rows = dm.get_task_rows(ti)
        images = load_images(dm.train_eval, rows, cfg.num_workers)
        old = features(model, images, cfg) if ti else None
        before = [q.detach().clone() for q in params]
        seed_all(cfg.seed*1000+ti); head = CosineHead(model.num_features, len(classes), scale=scale).to(cfg.device)
        for q in params: q.requires_grad_(True)
        hist = train(model, head, params, dm.train_aug, rows, classes, cfg)
        for q in params: q.requires_grad_(False)
        if ti:
            with torch.no_grad():
                for q, v in zip(params, before): q.copy_(v+(q-v)/(ti+1))
        t1 = time.time(); new = features(model, images, cfg)
        test_rows = np.flatnonzero(np.isin(dm.y_test, dm._class_order[:(ti+1)*dm.increment]))
        test = features(model, test_images[torch.as_tensor(test_rows)], cfg)
        assert all(torch.isfinite(z).all() for z in (new, test))
        save([q.detach().cpu() for q in params], f'{ckpt}/task_{ti+1:03d}.pt')
        save(dict(task=ti+1, classes=classes, rows=torch.as_tensor(rows), y=torch.as_tensor(dm.y_train[rows]), old=old, new=new,
                  test=test, test_rows=torch.as_tensor(test_rows), history=hist), f'{cache}/task_{ti+1:03d}.pt')
        logging.info(f'TASK {ti+1}/{nt} classes {classes} n={len(rows)} train {t1-t0:.1f}s eval {time.time()-t1:.1f}s')


if __name__ == '__main__':
    main()
