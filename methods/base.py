"""Shared training routines: supervised LoRA training, masked (packed) training, entry allocation and scoring."""
import dataclasses
import json
import logging

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from utils import cones as M
from utils.inc_net import Views, extract
from utils.toolkit import amp, seed_all


def train(model, head, parameters, dataset, rows, classes, cfg):
    """Cross-entropy training of `parameters` + head; seeded (same initial batch order and views for a given cfg.seed)."""
    seed_all(cfg.seed)
    mapping = {int(c): i for i, c in enumerate(classes)}
    loader = DataLoader(Views(dataset, rows), batch_size=cfg.batch, shuffle=True, num_workers=cfg.num_workers,
                        pin_memory=False, generator=torch.Generator().manual_seed(cfg.seed))
    optimizer = torch.optim.AdamW(list(parameters) + list(head.parameters()), lr=cfg.lr0, weight_decay=1e-4)
    model.train(); head.train()
    history = []
    for epoch in range(cfg.epochs0):
        sums = np.zeros(4); count = 0
        for a, _, labels in tqdm(loader, desc=f'ce epoch {epoch+1}/{cfg.epochs0}'):
            target = torch.tensor([mapping[int(c)] for c in labels], device=cfg.device)
            with amp(cfg.device):
                features = model(a.to(cfg.device)).float()
                logits = head(features)
                ce = F.cross_entropy(logits, target)
                auxiliary = features.new_zeros(())
                loss = ce + 0. * auxiliary
            optimizer.zero_grad(set_to_none=True)
            loss.backward(); optimizer.step()
            accuracy = (logits.argmax(1) == target).float().mean()
            sums += len(labels) * np.array([loss.item(), ce.item(), auxiliary.item(), accuracy.item()])
            count += len(labels)
        history.append({'epoch': epoch + 1, **dict(zip(('loss', 'ce', 'auxiliary', 'accuracy'), (sums / count).tolist()))})
        logging.info(json.dumps(history[-1]))
    return history


def train_masked(model, head, params, trainable, dataset, rows, classes, cfg, epochs):
    """Train only `trainable` entries; every other entry is restored bit-exactly afterwards."""
    snapshot = [p.detach().clone() for p in params]
    active = [(p, m) for p, m in zip(params, trainable) if m.any()]
    grads = [p.requires_grad for p in params]
    for p, m in zip(params, trainable): p.requires_grad_(bool(m.any()))
    hooks = []
    for p, m in zip(params, trainable):
        if not m.any(): continue
        hooks.append(p.register_hook(lambda g, m=m: g*m.to(g.device, g.dtype)))
    try:
        hist = train(model, head, [p for p, _ in active], dataset, rows, classes, dataclasses.replace(cfg, epochs0=epochs))
    finally:
        for h in hooks: h.remove()
        for p, g in zip(params, grads): p.requires_grad_(g)
    with torch.no_grad():
        for p, m, s in zip(params, trainable, snapshot): p.data.copy_(torch.where(m, p.data, s))
    return hist


def allocate(params, used, take, scores):
    """Claim the `take` top-scoring free entries; returns (count, newly claimed masks)."""
    vals = []; idxs = []
    for s, m in zip(scores, used):
        idx = torch.nonzero((~m).flatten().cpu(), as_tuple=False).flatten()
        vals.append(s.detach().flatten().float().cpu()[idx]); idxs.append(idx)
    allv = torch.cat(vals); take = min(take, len(allv))
    new = [torch.zeros_like(m) for m in used]
    if take <= 0: return 0, new
    selected = torch.topk(allv, take, sorted=False).indices
    offset = 0
    for i, m in enumerate(used):
        n = len(vals[i]); local = selected[(selected >= offset) & (selected < offset+n)]-offset
        hit = torch.zeros(m.numel(), dtype=torch.bool); hit[idxs[i][local]] = True
        new[i] = hit.reshape(m.shape).to(m.device); m |= new[i]; offset += n
    return take, new


def cone_scores(model, params, dataset, rows, labels, classes, cfg, args, opt):
    """|g * w| of the loss of the cone readout used at test time. Each class's images are split in half: one half
    builds whitened OPCA cones, the other half are held-out queries scored by -cone_scale * cone distance."""
    cone_rows = []; query_rows = []
    for c in classes:
        r = rows[labels[rows] == c]
        if len(r) < 2: raise ValueError(f'Class {c} needs at least 2 samples for held-out cones')
        k = max(1, len(r)//2); cone_rows.append(r[:k]); query_rows.append(r[k:])
    cr = np.concatenate(cone_rows); yc = torch.tensor(labels[cr])
    x = M.normalize(extract(model, dataset, cr, cfg, 'whitened cone score: cones')).double()
    s, n = M.scatter(x, yc, classes); L = M.metric(s, n, args['shrinkage'])
    cones = M.build_cones(x, yc, classes, L, args['budget'], args['rank'], args['seed'], opt)
    g = M.pack([cones], L).to(cfg.device)
    Ld = L.to(cfg.device)
    mapping = {int(c): i for i, c in enumerate(classes)}
    queries = np.concatenate(query_rows)
    loader = DataLoader(Views(dataset, queries), batch_size=cfg.batch, shuffle=False, num_workers=cfg.num_workers, pin_memory=False)
    grads = [torch.zeros_like(p) for p in params]
    flags = [p.requires_grad for p in params]
    for p in params: p.requires_grad_(True)
    was_training = model.training; model.eval()
    try:
        for xb, _, lab in loader:
            target = torch.tensor([mapping[int(c)] for c in lab], device=cfg.device)
            z = M.normalize(model(xb.to(cfg.device)).float()).double()
            d = M.distances(M.normalize(z@Ld), g, opt)
            loss = F.cross_entropy(-args['cone_scale']*d, target, reduction='sum')/len(queries)
            model.zero_grad(set_to_none=True); loss.backward()
            for i, p in enumerate(params):
                if p.grad is not None: grads[i] += p.grad.detach()
    finally:
        model.zero_grad(set_to_none=True)
        for p, f in zip(params, flags): p.requires_grad_(f)
        if was_training: model.train()
    return [(gr*p.detach()).abs() for gr, p in zip(grads, params)]


class BaseLearner(object):
    def __init__(self, args):
        self.args = args
        self._cur_task = -1
        self.curve = {}

    def after_task(self):
        pass
