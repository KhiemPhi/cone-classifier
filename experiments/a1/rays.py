"""Do few rays hurt? Final session, transported memories, ImageNet-R seed 1993; router, metric and maps as in the full run.

sweep    every class gets k rays, built from at most m images per class (same image subset for every k).
unequal  all images are used; a random 47 classes get fewer rays, the counts of the 47 ImageNet-A classes with < 12
         images, and the other 153 keep 12. Compared with 12 rays everywhere, on the test images of each group.
Usage: python -m experiments.a1.rays
"""
import json

import numpy as np
import torch

from experiments.a1.common import RESEARCH
from experiments.a1.diagnose import boot, load
from utils import cones as M

LAMS = (.01, 1.); RAYS = (1, 2, 4, 8, 12, 24); IMAGES = (12, 24, 48, 1000); REPEATS = 5


def main():
    cache, meta, n = load('imagenetr'); a = meta['settings']; order = meta['class_order']; y = np.array(meta['y_test'])
    nA = load('imageneta')[2]; small = nA[nA < 12]; few = []
    for r in range(REPEATS):
        g = np.random.default_rng(r); k = np.full(200, 12); k[g.choice(200, len(small), replace=False)] = g.permutation(small); few.append(k)
    need = {1000: sorted({*RAYS, *map(int, small)})}; mean = {m: {} for m in IMAGES}; cone = {}
    S = 0.; cnt = 0; A = {}; opt = M.Options(members=1); I = torch.eye(768, dtype=torch.double)
    for t in range(1, 101):
        d = torch.load(f'{cache}/task_{t:03d}.pt'); x = M.normalize(d['new'].double()); yt = d['y']
        if t > 1:
            W = M.ridge(M.normalize(d['old'].double()), x, 1.); A = {c: m@W for c, m in A.items()}; S = W.T@S@W
        s, k_ = M.scatter(x, yt, d['classes']); S = S+s; cnt += k_; L = M.metric(S, cnt, a['shrinkage'])
        for c in d['classes']:
            A[c] = I; z = x[yt == c]; perm = np.random.default_rng(c).permutation(len(z))
            for m in IMAGES:
                sub = z[torch.as_tensor(np.sort(perm[:m]))]; mean[m][c] = sub.mean(0, keepdim=True)
                for k in need.get(m, RAYS): cone[m, k, c] = M.build_cones(sub.cuda(), torch.full((len(sub),), c).cuda(), [c], L.cuda(), k, a['router_rank'], a['seed'], opt)[0].double().cpu()
    q = M.normalize(d['test'].double()).cuda(); rows = d['test_rows'].numpy(); yy = y[rows]; Lc = L.cuda()
    def hit(mem, lam):
        D = M.score(q, [[(mem(c)@A[c]).cuda() for c in order]], Lc, M.Options(members=1, lam=lam, eval_batch=1024, max_iter=50000))
        p = np.array(order)[D.argmin(1).cpu().numpy()]; return (p == yy).astype(float), p
    res = dict(sweep=[], unequal=[])
    for m in IMAGES:
        base = hit(lambda c: mean[m][c], .01)[0]
        for l in LAMS:
            e = dict(max_images=m, lam=l, mean=round(100*base.mean(), 2), cone_minus_mean={k: boot(hit(lambda c: cone[m, k, c], l)[0]-base) for k in RAYS}); res['sweep'].append(e); print(e, flush=True)
    for l in LAMS:
        h0, p0 = hit(lambda c: cone[1000, 12, c], l); z = {g: [] for g in ('few', 'rest', 'all')}; share = []
        for k in few:
            h, p = hit(lambda c: cone[1000, int(k[c]), c], l); f = k[yy] < 12
            z['few'].append((h-h0)[f].mean()); z['rest'].append((h-h0)[~f].mean()); z['all'].append((h-h0).mean()); share.append((k[p] < 12).mean()/(k[p0] < 12).mean()-1)
        e = dict(lam=l, **{g: [round(100*float(v), 2) for v in w] for g, w in z.items()}, mean={g: round(100*float(np.mean(w)), 2) for g, w in z.items()}, change_in_predictions_to_few_ray_classes_pct=round(100*float(np.mean(share)), 2)); res['unequal'].append(e); print(e, flush=True)
    with open(f'{RESEARCH}/logs/phaseA1/rays.json', 'w') as f: json.dump(res, f, indent=1)
    print('FINISHED')


if __name__ == '__main__':
    main()
