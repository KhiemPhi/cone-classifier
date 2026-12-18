"""Post-hoc controls (PROTOCOL.md, Changes 1): is the top-bin advantage specific to the cone, and does it depend on how the rivals were tuned?"""
import json
import os

import numpy as np

from experiments.a3_matched.analysis import DS, HULL, LAB, NAME, SEEDS, TAB, Data, md
from experiments.a3_matched.select import GRID, KS, LOGS


def own_cv(d, m, K):
    z = np.load(f'{LOGS}/phaseA1/attribution/cv_{d}_1993_t100.npz'); s = [float((z[f'g|{m}|{K}|{r}|{v:g}'] == z['y']).mean()) for r, v in GRID[m]]; return GRID[m][int(np.argmax(s))], [round(100*x, 2) for x in s]


def main():
    out = ['# Phase A3 post-hoc controls (added after the 100-task results were seen)\n', 'Points, last accuracy, class intervals; **+**/**−** = all seeds agree and the interval excludes 0, uncorrected.\n']
    for T in (100, 50):
        D = Data(T)
        if not D.full: continue
        rows = []; cmp_ = []; tun = []
        for K in KS:
            for d in DS:
                b, nb = D.bins(d, K); top = {s: b[s] == nb-1 for s in SEEDS}; bot = {s: b[s] == 0 for s in SEEDS}; r = [NAME[d], K]
                for m in ('mean', 'subspace', *HULL): a = D.diff(d, m, 'soft', K, top); r += [a.ci(), (a-D.diff(d, m, 'soft', K, bot)).ci()]
                rows.append(r); cmp_.append([NAME[d], K, *(D.diff(d, h, m, K, top).ci() for h in HULL for m in ('mean', 'subspace'))])
                for m in ('soft', 'subspace'):
                    c, sc = own_cv(d, m, K)
                    for s in SEEDS:
                        z = np.load(f'{LOGS}/phaseA1/attribution/geometry_{d}_{s}_t{T}.npz'); D.S[d, s]['P'][f'{m}*|{K}'] = z[f'g|{m}|{K}|{c[0]}|{c[1]:g}']
                    l = D.last(d, m+'*', K); r = [NAME[d], K, LAB[m], f'{c[0]} {c[1]:g}'.replace('- ', ''), f'{l.mean:.2f} ± {l.sd:.2f}']
                    for h in HULL: a = D.diff(d, h, m+'*', K, top); r += [D.diff(d, h, m+'*', K).ci(), a.ci(), (a-D.diff(d, h, m+'*', K, bot)).ci()]
                    tun.append(r)
        out += [f'## (a) The H2 test applied to every rule that mixes rays, {T} tasks\n\nEach rule minus the registered soft multi-prototype: top gain bin, then top minus bottom bin.\n', md(['dataset', 'rays', *(f'{LAB[m]}, {x}' for m in ('mean', 'subspace', *HULL) for x in ('top', 'top − bottom'))], rows), f'SoftHull minus class mean and subspace in the top gain bin, {T} tasks\n', md(['dataset', 'rays', *(f'{LAB[h]} − {LAB[m]}' for h in HULL for m in ('mean', 'subspace'))], cmp_),
                f"## (b) Rivals tuned by each dataset's own training CV, {T} tasks\n", md(['dataset', 'rays', 'rival', 'setting', 'rival accuracy', *(f'{"original" if h == "original" else "evidence"}: {x}' for h in HULL for x in ('all images', 'top bin', 'top − bottom'))], tun)]
    open(f'{TAB}/a3_posthoc.md', 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
