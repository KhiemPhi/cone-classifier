"""Phase A3, controlled experiment: image sets and their features. Usage: stimuli.py POOL N_OBJECTS RENDER_SEED LEVEL [calibrate]

Class = 2 * object + variant: each object and its look-alike (variant 1) are both in the gallery; variant 2 is the out-of-gallery negative.
Conditions (view yaw, lamps): see PROTOCOL.md section 3. Stored per image: linear 28x28 pixels, tone-mapped 28x28 pixels, frozen ViT features."""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.a1.common import RESEARCH
from experiments.a3 import render as R

OUT = f'{RESEARCH}/logs/phaseA3'; VIEW2 = np.deg2rad(50); DEG = np.pi/180
# level: shape change of look-alikes, sd of yaw and lamp direction (degrees). Chosen on development objects from the class mean only.
LEVELS = {1: (1., 3, 2), 2: (.6, 3, 2), 3: (.35, 3, 2), 4: (.35, 6, 3)}
# name: (images per class, negative?)   order fixed, so every image has its own random stream
SETS = dict(tr_v1l1=(12, 0), tr_v1l2=(12, 0), tr_v2l2=(8, 0), A=(8, 0), B=(8, 0), Ci=(4, 0), Ce=(4, 0), D0=(8, 0), D=(8, 0), EA=(4, 1), EB=(4, 1))


def rig(seed):
    """Two observed lamps and the unseen directions of one render seed (degrees; the camera is at azimuth 0)."""
    g = np.random.default_rng([77, seed]); a1, a2 = -g.uniform(45, 75), g.uniform(45, 75); e1, e2 = g.uniform(30, 55, 2); s = g.uniform(35, 55, 2)
    return dict(l1=(a1, e1), l2=(a2, e2), inter=((a1+a2)/2, (e1+e2)/2), ext1=(a1-s[0], e1), ext2=(a2+s[1], e2))


def condition(name, j, g, rg):
    """(view yaw, [(lamp, power), ...]) of image j of a set. Total lamp power is 1 in every condition."""
    l1, l2 = [('l1', 1.)], [('l2', 1.)]; half = j % 2 == 0
    if name == 'tr_v1l1': return 0., l1
    if name == 'tr_v1l2': return 0., l2
    if name == 'tr_v2l2': return VIEW2, l2
    if name in ('A', 'EA'): return 0., l1 if half else l2
    if name in ('B', 'EB'): a = g.uniform(.25, .75); return 0., [('l1', a), ('l2', 1-a)]
    if name == 'Ci': return 0., [('inter', 1.)]
    if name == 'Ce': return 0., [('ext1' if half else 'ext2', 1.)]
    if name == 'D0': return (0., l1) if half else (VIEW2, l2)
    if name == 'D': return (0., l2) if half else (VIEW2, l1)


def specs(pool, n, seed, level, sets=SETS):
    rg = rig(seed); out = []; _, sy, sl = LEVELS[level]
    for i in range(n):
        for s, (name, (m, tw)) in enumerate(SETS.items()):
            if name not in sets: continue
            for v, j in [(v, j) for v in ((2,) if tw else (0, 1)) for j in range(m)]:
                g = np.random.default_rng([R.POOL[pool], seed, i, v, s, j]); view, lamps = condition(name, j, g, rg); gain = np.exp(g.normal(0, .1)); laz = np.zeros(2); lel = np.full(2, .8); pw = np.zeros(2)
                for k, (lamp, p) in enumerate(lamps): laz[k], lel[k] = np.array(rg[lamp])*DEG+g.normal(0, sl, 2)*DEG; pw[k] = p*gain
                out.append(dict(set=name, obj=i, twin=v, j=j, dyaw=view+g.normal(0, sy)*DEG, shift=np.r_[g.normal(0, .02, 2), 0], cam=np.array([g.normal(0, 1), 27+g.normal(0, 1)])*DEG, laz=laz, lel=lel, pw=pw, noise=int(g.integers(2**31))))
    return out


def images(sp, pool, level, batch=12):
    """Yields (specs, noisy linear radiance B x 224 x 224)."""
    cache = {}
    t = lambda b, k: torch.as_tensor(np.array([x[k] for x in b], dtype=np.float32), device=R.DEV)
    for lo in range(0, len(sp), batch):
        b = sp[lo:lo+batch]; o = [cache.setdefault((x['obj'], x['twin']), R.make_object(pool, x['obj'], x['twin'], LEVELS[level][0])) for x in b]; c = t(b, 'cam')
        z = R.render(o, t(b, 'dyaw'), t(b, 'shift'), c[:, 0], c[:, 1], t(b, 'laz'), t(b, 'lel'), t(b, 'pw'))
        e = torch.stack([torch.randn(z.shape[1:], generator=torch.Generator(R.DEV).manual_seed(x['noise']), device=R.DEV) for x in b]); yield b, (z+(1e-5+2e-4*z.clamp_min(0)).sqrt()*e).clamp_min(0)   # read + shot noise


class Vit:
    def __init__(self):
        import timm
        name = 'vit_base_patch16_224.augreg_in21k'; self.m = timm.create_model(name, pretrained=True, num_classes=0).to(R.DEV).eval(); cfg = timm.data.resolve_model_data_config(self.m); self.mu, self.sd = cfg['mean'][0], cfg['std'][0]
    @torch.no_grad()
    def __call__(self, y): return self.m(((y-self.mu)/self.sd)[:, None].expand(-1, 3, -1, -1)).float()


def main(pool, n, seed, level, *opt):
    n, seed, level = int(n), int(seed), int(level); cal = bool(opt); f = f"{OUT}/{'cal' if cal else 'stim'}_{pool}_{n}_{seed}_L{level}.pt"; os.makedirs(OUT, exist_ok=True)
    if os.path.exists(f): print('exists', f); return
    sp = specs(pool, n, seed, level, ('tr_v1l1', 'tr_v1l2', 'A') if cal else SETS); vit = Vit(); lin, tone, feat = [], [], []; t0 = time.time()
    for k, (b, z) in enumerate(images(sp, pool, level)):
        y = R.tonemap(z); lin.append(F.avg_pool2d(z[:, None], 8).flatten(1).cpu()); tone.append(F.avg_pool2d(y[:, None], 8).flatten(1).cpu()); feat.append(vit(y).cpu())
        if k % 100 == 0: print(f'{(k+1)*len(b)}/{len(sp)} {time.time()-t0:.0f}s', flush=True)
    z = dict(linear=torch.cat(lin), tone=torch.cat(tone), vit=torch.cat(feat), set=np.array([x['set'] for x in sp]), obj=np.array([2*x['obj']+x['twin'] if x['twin'] < 2 else 2*x['obj'] for x in sp]), pair=np.array([x['obj'] for x in sp]), j=np.array([x['j'] for x in sp]), family=np.array([x['obj'] % 4 for x in sp]), rig=rig(seed), seconds=time.time()-t0)
    assert all(torch.isfinite(z[k]).all() for k in ('linear', 'tone', 'vit')); torch.save(z, f+'.tmp'); os.replace(f+'.tmp', f); print('DONE', f, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
