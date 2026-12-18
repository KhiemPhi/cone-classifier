"""Rebuilds the readable record of the exploration from reports/records/explore: every setting's CV accuracy and the development picks."""
import csv
import json

import numpy as np

from experiments.explore.summary import families

R = 'reports/records/explore'


def load(f): z = np.load(f); return dict(zip(z['keys'].tolist(), np.unpackbits(z['hits'], axis=1, count=len(z['y'])).astype(float).mean(1)*100))


D = {(r, d): load(f'{R}/{p}_{d}_1993.npz') for r, p in ((1, 'cv'), (2, 'cv2')) for d in ('imageneta', 'imagenetr')}
with open(f'{R}/development_all_settings.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['round', 'setting', 'imageneta', 'imagenetr', 'mean'])
    for r in (1, 2):
        for k in D[r, 'imageneta']: a, b = D[r, 'imageneta'][k], D[r, 'imagenetr'][k]; w.writerow([r, k, f'{a:.4f}', f'{b:.4f}', f'{(a+b)/2:.4f}'])
m = {k: (D[1, 'imageneta'][k]+D[1, 'imagenetr'][k])/2 for k in D[1, 'imageneta']}; json.dump({f: max(ks, key=m.get) for f, ks in families(list(m)).items()}, open(f'{R}/development_picks_round1.json', 'w'), indent=1)
