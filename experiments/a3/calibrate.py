"""Difficulty calibration on development objects. Computes and prints the CLASS MEAN only, so no method comparison is seen."""
import sys

import torch

from experiments.a3.score import MEMS, acc, run
from experiments.a3.stimuli import OUT

MEMS['balanced'] = (MEMS['balanced'][0], ('A',)); lv = sys.argv[1]; z = torch.load(f'{OUT}/cal_dev_80_0_L{lv}.pt', weights_only=False); r = {}
for sp in ('linear', 'tone', 'vit'):
    d, y = run(z, sp, 'balanced', 0, [('class mean', ('nearest',))])['class mean', ('nearest',)]['A']; r[sp] = acc(d, y)
print('level', lv, 'class mean, ordinary split:', {k: round(v, 1) for k, v in r.items()}, flush=True); sys.exit(0 if 70 <= r['vit'] <= 92 else 3)
