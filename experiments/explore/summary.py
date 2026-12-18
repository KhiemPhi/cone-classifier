"""summary.py dev: pick one setting per family on development data. summary.py check: score the frozen picks on the held-out runs."""
import json
import os
import sys

import numpy as np

from experiments.a3_matched.analysis import B, WC
from experiments.explore.explore import OUT

PICK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'picks.json'); DEVEL = ('imageneta:1993', 'imagenetr:1993'); HELD = ('cub200:1993', *(f'{d}:{s}' for d in ('imageneta', 'imagenetr', 'cub200') for s in (1994, 1995)))
load = lambda j: (lambda z: (z['y'], {k: i for i, k in enumerate(z['keys'].tolist())}, np.unpackbits(z['hits'], axis=1, count=len(z['y'])).astype(float)))(np.load(f"{OUT}/cv_{j.replace(':', '_')}.npz"))


def families(keys):
    P = [k.split('|') for k in keys]; h = lambda f: [k for k, p in zip(keys, P) if f(p)]
    fam = {'class mean': ['mean'], 'soft, plain': h(lambda p: p[0] == 'soft' and p[2] == '0' and p[3] == 'uniform'), 'soft, upgraded': h(lambda p: p[0] == 'soft'), 'subspace, plain': h(lambda p: p[0] == 'subspace' and p[2] == '0'), 'subspace, upgraded': h(lambda p: p[0] == 'subspace')}
    H = lambda f: h(lambda p: p[0] == 'hull' and f(p)); cur = lambda p: p[4] == '1.0' and p[5] == '0.0'
    fam.update({'SoftHull now (evidence)': H(lambda p: cur(p) and p[2] == '0' and p[3] != '0.0000'), '+ discount': H(lambda p: p[2] == '0' and p[5] == '0.0'), '+ discount + chance': H(lambda p: p[2] == '0'), '+ shrinkage only': H(cur), 'SoftHull, all three': H(lambda p: True)})
    for K in ('2', '12'): fam.update({f'soft, upgraded, K={K}': h(lambda p: p[0] == 'soft' and p[1] == K), f'SoftHull, all three, K={K}': H(lambda p: p[1] == K)})
    return fam


def ci(y, a): d = 100*(WC@np.bincount(y, a, 200))/(WC@np.bincount(y, minlength=200)); return f'{100*a.mean():+.2f} [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]'


def main():
    if sys.argv[1] == 'dev':
        D = [load(j) for j in DEVEL]; keys = list(D[0][1]); A = np.stack([100*h[[ix[k] for k in keys]].mean(1) for _, ix, h in D]); m = dict(zip(keys, A.mean(0))); each = dict(zip(keys, A.T)); pk = {}
        for f, ks in families(keys).items(): b = max(ks, key=lambda k: m[k]); pk[f] = b; print(f'{f:28s} {m[b]:.2f}  A {each[b][0]:.2f} R {each[b][1]:.2f}  of {len(ks):4d}  {b}')
        json.dump(pk, open(PICK, 'w'), indent=1)
        for ref in ('soft, upgraded', 'subspace, upgraded'):
            for f in ('SoftHull now (evidence)', '+ discount', '+ discount + chance', 'SoftHull, all three'): print(f'{f} minus {ref}:', *(f'{j} {ci(y, h[ix[pk[f]]]-h[ix[pk[ref]]])}' for j, (y, ix, h) in zip(DEVEL, D)))
    else:
        pk = json.load(open(PICK))
        for j in HELD:
            y, ix, h = load(j); print(j, {f: round(100*h[ix[k]].mean(), 2) for f, k in pk.items() if 'K=' not in f})
            for f in ('SoftHull now (evidence)', 'SoftHull, all three'): print('   ', f, 'minus soft:', ci(y, h[ix[pk[f]]]-h[ix[pk['soft, upgraded']]]), '| minus subspace:', ci(y, h[ix[pk[f]]]-h[ix[pk['subspace, upgraded']]]))


if __name__ == '__main__':
    main()
