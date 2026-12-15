"""SoftHull: exemplar-free class-incremental learning with transported cone memories.

Per task t (training images of task t only; no image or per-sample feature is kept afterwards):
  1. Main network. A rank-64 LoRA ViT whose B entries are packed: task t trains the free entries, claims the
     pack_fraction top-scoring ones (cone-readout saliency |g * w|), retrains only those, and freezes them.
     A is trained on task 1 and then frozen, so subnetwork 1..t is reproduced exactly at every later stage.
  2. Continual routers (crt, crt1, crt2: seeds +0, +1, +2). Small rank-8 cosine-head LoRA ViTs trained on task 1;
     on every later task one sequential step is taken on the task's classes and merged with weight 1/t
     (R_t = R_{t-1} + (C_t - R_{t-1}) / t). Old classes follow by chain transport: ridge-to-identity maps
     R_{t-1} -> R_t fitted on task t's images, composed stage by stage.
  3. Main-network memory (`hub`). Each class keeps one ray and its task's scatter in the space of its own (arrival)
     subnetwork, plus that task's ridge map own -> subnetwork 1 (subnetwork 1 is fixed after task 1). A map
     subnetwork 1 -> newest network, fitted on the newest task's images, carries every class into the newest space.
  4. First-session routers (fsr_r8a4e10c16 and its seed copies s1, s2): trained on task 1 only, then frozen; they
     store per-class means, rank-32 scatters and the pooled metric for the look-alike step.

Readouts (cone distances, see utils/cones.py):
  softhull_no_rescoring = d_crt1 (router cone, K=12 rays) + d_hub (newest main network, K=1)   [2 networks]
  softhull              = d_crt + d_hub, then look-alike rescoring: among the top 5 classes, those whose mean-direction
                          cosine to the top-1 (averaged over the 3 first-session routers) is >= 0.6 are rescored by
                          z(base) + z(Mahalanobis distance under the group's metric in the 3 routers)   [5 networks]
"""
import dataclasses
import json
import logging
import re

import numpy as np
import torch
import torch.nn.functional as Fn

from methods.base import BaseLearner, allocate, cone_scores, train, train_masked
from models.vit_lora import lora_roles
from utils import cones as M
from utils.inc_net import CosineHead, NetConfig, extract, initialize, masked_call, reset_free, skip_loader_seeds

GRP_TAU, GRP_K, GRP_WG = .6, 5, 1.


class SoftHull(BaseLearner):
    def __init__(self, args, data_manager):
        super().__init__(args)
        a = args; self.dm = dm = data_manager
        self.nt = dm.nb_tasks; self.cpt = dm.increment
        self.cfg = cfg = NetConfig(seed=a['seed'], model=a['backbone'], device=a['device'], classes_per_task=self.cpt,
                                   epochs0=a['epochs'], lr0=a['lr'], batch=a['batch_size'], eval_batch=a['eval_batch_size'],
                                   lora_rank=a['lora_rank'], lora_alpha=a['lora_alpha'], num_workers=a.get('num_workers', 0))
        self.opt = M.Options(members=1, lam=a['lam'], eval_batch=a['readout_batch'], max_iter=a['max_iter'], tolerance=1e-7)
        self.model, _, params = initialize(cfg); self.params = list(params)
        self.is_a = [r == 'A' for r in lora_roles(self.model, self.params)]
        self.initial = [q.detach().clone() for q in self.params]
        self.used = [torch.zeros_like(q, dtype=torch.bool) for q in self.params]
        self.test_rows = np.arange(len(dm.y_test)); self.yt_t = torch.tensor(dm.y_test)

        # routers: first-session ensemble members, then the continual routers (trained last; each training call reseeds)
        specs = []
        for v in a['fsr_variants']:
            mm = re.fullmatch(r'r(\d+)a([\d.]+)e(\d+)c([\d.]+)(?:s(\d+))?', v)
            specs.append((f'fsr_{v}', int(mm.group(1)), float(mm.group(2)), int(mm.group(3)), float(mm.group(4)),
                          int(mm.group(5)) if mm.group(5) else 0))
        mm = re.fullmatch(r'r(\d+)a([\d.]+)e(\d+)c([\d.]+)', a['continual_router'])
        for so_ in a['crt_seeds']:
            specs.append(('crt' if so_ == 0 else f'crt{so_}', int(mm.group(1)), float(mm.group(2)), int(mm.group(3)), float(mm.group(4)), so_))
        self.ens = [s[0] for s in specs if not s[0].startswith('crt')][:3]
        c1 = dm.get_task_classes(0); r1 = np.flatnonzero(np.isin(dm.y_train, c1))
        self.rmodels, self.rtests, self.crts, self.fsr_hist = {}, {}, {}, {}
        for name, rk, al, ep, cos_scale, soff in specs:
            cfg_r = dataclasses.replace(cfg, lora_rank=rk, lora_alpha=al, epochs0=ep, seed=cfg.seed+soff)
            rm, _, rparams = initialize(cfg_r)
            rhead = CosineHead(rm.num_features, len(c1), scale=cos_scale).to(cfg.device)
            logging.info(f'router {name}: task-1 training')
            self.fsr_hist[name] = train(rm, rhead, list(rparams), dm.train_aug, r1, c1, cfg_r)
            for q_ in rparams: q_.requires_grad_(False)
            if name.startswith('crt'):
                self.crts[name] = dict(cfg=cfg_r, params=list(rparams), scale=cos_scale, task={}, rays={}, St={}, nt={})
            self.rmodels[name] = rm
            self.rtests[name] = M.normalize(extract(rm, dm.test_eval, self.test_rows, cfg, f'{name} router test')).float()
        self.router = {r: dict(scatter=None, count=0) for r in self.rmodels}
        self.hub = dict(St={}, nt={}, rays1={}, task={}, to=[])
        self.mask1 = None; self.seen = []; self.histories = []
        self.curve = {'softhull': [], 'softhull_no_rescoring': []}

    # ------------------------------------------------------------------ training
    def incremental_train(self):
        a, cfg, dm, opt = self.args, self.cfg, self.dm, self.opt
        model, params, used = self.model, self.params, self.used
        self._cur_task += 1; ti = self._cur_task
        classes = dm.get_task_classes(ti); rows = dm.get_task_rows(ti); y = dm.y_train
        self.classes = classes
        # (1) main network: train the free entries, claim pack_fraction of them by cone saliency, retrain the claimed ones
        head = torch.nn.Linear(model.num_features, len(classes), device=cfg.device)
        hist = train_masked(model, head, params, [~m for m in used], dm.train_aug, rows, classes, cfg, a['epochs'])
        if ti == 0:   # LoRA A: trained on task 1, then frozen
            for m, ia in zip(used, self.is_a):
                if ia: m.fill_(True)
        scores = cone_scores(model, params, dm.train_eval, rows, y, classes, cfg, a, opt)
        free = sum(int((~m).sum()) for m in used)
        got, new = allocate(params, used, round(free*a['pack_fraction']), scores)
        retrain = []
        if a['retrain_epochs'] > 0:
            with torch.no_grad():
                for q, m in zip(params, used): q.data.mul_(m.to(q.dtype))
            retrain = train_masked(model, head, params, new, dm.train_aug, rows, classes, cfg, a['retrain_epochs'])

        # --- everything below reads task t's training images only ---
        def grab():
            return (extract(model, dm.train_eval, rows, cfg, f'task {ti+1} train'),
                    extract(model, dm.test_eval, self.test_rows, cfg, f'subnet {ti+1} test'))
        xt, qt = masked_call(params, used, grab)
        xt = M.normalize(xt).double(); self.qt = M.normalize(qt).float(); ytask = torch.tensor(y[rows])
        if ti == 0: self.mask1 = [m.clone() for m in used]

        # (2) continual routers: one 1/t-merged step, then chain transport of the stored statistics
        skip_loader_seeds(1)   # keeps the random-number stream of the reported runs
        for cn, crt in self.crts.items():
            rm = self.rmodels[cn]
            with torch.no_grad():
                f_old = M.normalize(extract(rm, dm.train_eval, rows, cfg, f'task {ti+1} crt old')).double()
            if ti > 0:
                w0_ = [q_.detach().clone() for q_ in crt['params']]; hd = CosineHead(rm.num_features, len(classes), scale=crt['scale']).to(cfg.device)
                for q_ in crt['params']: q_.requires_grad_(True)
                train(rm, hd, crt['params'], dm.train_aug, rows, classes, crt['cfg'])
                lam_ = 1/(ti+1)
                with torch.no_grad():
                    for q_, v_ in zip(crt['params'], w0_): q_.copy_(v_+(q_-v_)*lam_)
                for q_ in crt['params']: q_.requires_grad_(False)
                if cn == 'crt1':   # diagnostic: drift of the merged router on this task's images and its nonlinear part
                    with torch.no_grad():
                        rm.eval(); fn_ = M.normalize(extract(rm, dm.train_eval, rows, cfg, f'task {ti+1} drift')).double().cpu(); fo_ = M.normalize(f_old.double().cpu())
                        A_ = M.ridge(fo_, fn_, 1.); dd_ = (fn_-fo_).square().sum(1).mean(); rr_ = (fn_-fo_@A_).square().sum(1).mean()
                    logging.info(f"drift task {ti+1}: {json.dumps({'drift': float(dd_), 'nonlin': float(rr_), 'nonlin_frac': float(rr_/dd_.clamp_min(1e-12))})}")
                crt['f_old'] = f_old.cpu(); self.rtests[cn] = M.normalize(extract(rm, dm.test_eval, self.test_rows, cfg, f'task {ti+1} crt test')).float()
        feats = {'fs': masked_call(params, self.mask1, lambda: extract(model, dm.train_eval, rows, cfg, f'task {ti+1} subnet-1 train'))}
        for name, rm in self.rmodels.items(): feats[name] = extract(rm, dm.train_eval, rows, cfg, f'task {ti+1} {name} router train')

        # (3) hub statistics of this task's classes in their own (current) space + map own -> subnetwork 1
        hub = self.hub
        xh_ = M.normalize(feats['fs']).double().cpu(); xo_ = xt.double().cpu(); yo_ = ytask.cpu()
        hub['to'].append(M.ridge(xo_, xh_, 1.))
        hub['St'][ti] = 0; hub['nt'][ti] = 0
        for c in classes:
            sc_, n_ = M.scatter(xo_[yo_ == c], yo_[yo_ == c], [c]); hub['St'][ti] = hub['St'][ti]+sc_; hub['nt'][ti] += n_
            hub['task'][c] = ti
        Lo_, _ = M.hub_space(hub, classes, ti, torch.eye(xo_.shape[1], dtype=torch.double), a['shrinkage'])   # own-space metric
        for c in classes:
            hub['rays1'][c] = M.build_cones(xo_[yo_ == c], yo_[yo_ == c], [c], Lo_, 1, a['rank'], a['seed'], opt)[0].cpu()
        self.A_now = M.ridge(xh_, xo_, 1.)   # subnetwork 1 -> newest network, fitted on this task's images

        # continual-router cones: stored in each class's arrival space, moved by the chain maps
        seen = self.seen; rr = a['router_rank']
        for cn, crt in self.crts.items():
            xr = M.normalize(feats[cn]).double().cpu(); yr = ytask.cpu()
            crt['St'][ti] = 0; crt['nt'][ti] = 0
            for c in classes:   # one scatter per task (all classes of a task share their transport map)
                sc_, n_ = M.scatter(xr[yr == c], yr[yr == c], [c]); crt['St'][ti] = crt['St'][ti]+sc_; crt['nt'][ti] += n_
                crt['task'][c] = ti
            ch_ = crt.setdefault('chain', {})
            if ti > 0:
                W_ = M.ridge(crt['f_old'].double(), xr, 1.)
                for tau in ch_: ch_[tau] = ch_[tau]@W_
            ch_[ti] = torch.eye(xr.shape[1], dtype=xr.dtype)
            Am = {c: ch_[crt['task'][c]] for c in seen+classes}
            R = self.router[cn]; R['scatter'], R['count'] = M.task_sum(crt, crt['task'], seen+classes, lambda t: Am[next(c for c in seen+classes if crt['task'][c] == t)])
            R['L'] = M.metric(R['scatter'], R['count'], a['shrinkage'])
            for c in classes:   # new classes' own rays, built in the current space with the moved metric
                crt['rays'][c] = M.build_cones(xr[yr == c], yr[yr == c], [c], R['L'], a['budget'], rr, a['seed'], opt)[0]
            R['memory'] = [(crt['rays'][c].double()@Am[c]).float() for c in seen+classes]

        # (4) first-session routers: pooled metric + per-class mean and rank-32 scatter (look-alike readout)
        for r in self.ens:
            xr = M.normalize(feats[r]).double(); sr, nr = M.scatter(xr, ytask, classes); R = self.router[r]
            R['scatter'] = sr if R['scatter'] is None else R['scatter']+sr; R['count'] += nr
            R['L'] = M.metric(R['scatter'], R['count'], a['shrinkage'])
            yc_ = ytask.to(xr.device)
            for c in classes:
                xc_ = xr[yc_ == c]; mu_ = xc_.mean(0); z_ = (xc_-mu_).float(); S_ = z_.T@z_; ev_, U_ = torch.linalg.eigh(S_)
                R.setdefault('cls', {})[int(c)] = dict(mu=mu_.double().cpu(), U=U_[:, -32:].cpu(), s=ev_[-32:].cpu(), tr=float(S_.trace()), n=int(len(xc_)))
        self.seen += classes
        self.histories.append(dict(task=ti+1, classes=classes, allocated=got, free=sum(int((~m).sum()) for m in used),
                                   training=hist, retraining=retrain))

    # ------------------------------------------------------------------ evaluation
    def eval_task(self):
        a, opt, seen, ti = self.args, self.opt, self.seen, self._cur_task
        seen_t = torch.tensor(seen); mask = torch.isin(self.yt_t, seen_t); truth = self.yt_t[mask]
        newm = torch.isin(truth, torch.tensor(self.classes))

        def acc(pred_cols):
            ok = (seen_t[pred_cols] == truth).double()
            return dict(top1=float(ok.mean()), new=float(ok[newm].mean()) if newm.any() else float('nan'))
        # hub term: K=1 hub rays moved into the newest network, queried with newest-network test features
        hub = self.hub
        Lh_, Ah_ = M.hub_space(hub, seen, ti, self.A_now, a['shrinkage'])
        Dhub = M.score(self.qt[mask].double(), [[(hub['rays1'][c].double()@Ah_[c]).float() for c in seen]], Lh_, opt).double().cpu()
        D0s = {r: M.score(self.rtests[r][mask].double(), [self.router[r]['memory']], self.router[r]['L'], opt).double().cpu() for r in ('crt', 'crt1')}
        rec = {}
        rec['softhull_no_rescoring'] = acc((D0s['crt1'].double().cpu()+1.*Dhub).argmin(1))

        # look-alike group readout on the base d_crt + d_hub
        Bm = (D0s['crt']+Dhub).double()
        Q_ = Bm.shape[0]; qi_ = torch.arange(Q_)
        order_ = Bm.argsort(1); c1_ = order_[:, 0]; gr = self.ens; router = self.router
        Mu = {r: torch.stack([router[r]['cls'][int(c)]['mu'] for c in seen]) for r in gr}
        Gs = sum((lambda W: W@W.T)(Fn.normalize(Mu[r]@router[r]['L'].double().cpu(), dim=1)) for r in gr)/len(gr)
        Qr = {r: M.normalize(self.rtests[r][mask].double()).cpu() for r in gr}
        tau, k = GRP_TAU, GRP_K; Lg = {}
        cand = order_[:, :k]; valid = Gs[c1_[:, None], cand] >= tau; valid[:, 0] = True; gated = valid[:, 1:].any(1)
        Dg = torch.zeros(Q_, cand.shape[1], dtype=torch.float64)
        for c in c1_[gated].unique().tolist():
            sel = gated & (c1_ == c)
            for r in gr:
                if (r, c) not in Lg:
                    mem = (Gs[c] >= tau).nonzero()[:, 0].tolist(); st_ = [router[r]['cls'][int(seen[j])] for j in mem]
                    Lg[(r, c)] = M.metric(sum(M.lowrank_scatter(x) for x in st_), float(sum(x['n'] for x in st_)), a['shrinkage'])
                Dg[sel] += ((Qr[r][sel][:, None, :]-Mu[r][cand[sel]])@Lg[(r, c)]).square().sum(-1)/len(gr)
        zB = M.zscore_valid(Bm[qi_[:, None], cand], valid); zG = M.zscore_valid(Dg, valid)
        sc = torch.where(valid, zB+GRP_WG*zG+0., torch.full_like(zB, float('inf')))
        rec['softhull'] = acc(torch.where(gated, cand[qi_, sc.argmin(1)], c1_))
        for m in self.curve: self.curve[m].append(dict(task=ti+1, accuracy=rec[m]['top1'], new=rec[m]['new']))
        self.histories[-1]['stage'] = rec
        return rec

    def after_task(self):
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        if self._cur_task+1 < self.nt: reset_free(self.params, self.used, self.initial)
