"""Example-stimuli sheet (development objects only) and renderer checks."""
import os

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.a3 import render as R
from experiments.a3 import stimuli as S

t = lambda v: torch.as_tensor(np.array(v, dtype=np.float32), device=R.DEV)
LEVEL = 3
# set, variant, image, title
COLS = [('tr_v1l1', 0, 0, 'Train: lamp 1'), ('tr_v1l2', 0, 0, 'Train: lamp 2'), ('A', 0, 0, 'A: observed'), ('B', 0, 0, 'B: mixture'), ('B', 1, 0, 'B: look-alike'), ('Ci', 0, 0, 'C: between'), ('Ce', 0, 0, 'C: outside'), ('D', 0, 1, 'D: swapped pair'), ('EB', 2, 0, 'E: outsider')]


def sheet(path, objs=range(8)):
    sp = {(x['set'], x['obj'], x['twin'], x['j']): x for x in S.specs('dev', max(objs)+1, 0, LEVEL)}; fig, ax = plt.subplots(len(objs), len(COLS), figsize=(len(COLS)*1.45, len(objs)*1.45+.3))
    for r, o in enumerate(objs):
        z = torch.cat([z for _, z in S.images([sp[s, o, v, j] for s, v, j, _ in COLS], 'dev', LEVEL)]); y = R.tonemap(z).cpu().numpy()
        for c, (*_, title) in enumerate(COLS):
            a = ax[r, c]; a.imshow(y[c], cmap='gray', vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
            if r == 0: a.set_title(title, fontsize=8)
        ax[r, 0].set_ylabel(R.FAMILIES[o % 4], fontsize=8)
    plt.tight_layout(pad=.4); os.makedirs(os.path.dirname(path), exist_ok=True); plt.savefig(path, dpi=130); plt.close()


def additivity(n=16):
    """Same pose, no noise: is render(a L1 + b L2) = a render(L1) + b render(L2)? Relative error, linear and tone-mapped."""
    o = [R.make_object('dev', i) for i in range(n)]; z = torch.zeros(n, device=R.DEV); rg = S.rig(0); az = t([[rg['l1'][0], rg['l2'][0]]]*n)*S.DEG; el = t([[rg['l1'][1], rg['l2'][1]]]*n)*S.DEG; sh = torch.zeros(n, 3, device=R.DEV)
    f = lambda a, b: R.render(o, z, sh, z, z+27*S.DEG, az, el, t([[a, b]]*n), ambient=.06*(a+b)); x1, x2, m = f(1, 0), f(0, 1), f(.4, .6); p = .4*x1+.6*x2; e = float((m-p).norm()/m.norm()); T = R.tonemap
    A = torch.stack([T(x1).flatten(1), T(x2).flatten(1)], 2).double(); y = T(m).flatten(1).double()[..., None]; a = torch.linalg.lstsq(A, y).solution; et = float((A@a-y).norm()/y.norm()); return e, et


if __name__ == '__main__':
    print('additivity error, linear / tone-mapped best fit:', additivity()); sheet('reports/figures/a3_stimuli_dev.png'); print('sheet written')
