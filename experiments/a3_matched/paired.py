"""Paired comparisons against the strongest matched alternative, every rival tuned on its own dataset (PROTOCOL.md, Changes 2)."""
import numpy as np

from experiments.a3_matched.analysis import DS, HULL, LAB, NAME, SEEDS, TAB, Data, holm, md
from experiments.a3_matched.select import GRID, KS, LOGS

RIV = ('nearest', 'soft', 'subspace', 'affine', 'convex')


def rivals(d, K):
    """{rival: (setting, own-CV accuracy)}; ties go to the earlier grid entry."""
    z = np.load(f'{LOGS}/phaseA1/attribution/cv_{d}_1993_t100.npz'); acc = lambda k: 100*float((z[k] == z['y']).mean()); mk = [k for k in z.files if k.startswith('mean')]; assert len(mk) == 1, z.files[:20]; out = {'mean': (None, acc(mk[0]))}
    for m in RIV: s = [acc(f'g|{m}|{K}|{r}|{v:g}') for r, v in GRID[m]]; j = int(np.argmax(s)); out[m] = (GRID[m][j], s[j])
    return out


def main():
    out = ['# Phase A3: paired comparisons against the strongest matched alternative\n', 'Post hoc (PROTOCOL.md, Changes 2). Last test accuracy, points, class intervals; **+**/**−** = all seeds agree and the interval excludes 0, uncorrected. Every rival is tuned on its own dataset\'s training CV; SoftHull keeps its registered settings.\n']
    lab = lambda m, R: LAB[m]+('' if R[m][0] is None or m == 'nearest' else f" ({'temperature' if m == 'soft' else R[m][0][0]} {R[m][0][1]:g})")
    for T in (100, 50):
        D = Data(T); cells = []; full = []; best = []
        for K in KS:
            for d in DS:
                R = rivals(d, K)
                for m in RIV:
                    c = R[m][0]
                    for s in SEEDS:
                        z = np.load(f'{LOGS}/phaseA1/attribution/geometry_{d}_{s}_t{T}.npz'); D.S[d, s]['P'][f'{m}*|{K}'] = z[f'g|{m}|{K}|{c[0]}|{c[1]:g}']
                nm = lambda m: m if m == 'mean' else m+'*'; acc = {m: D.last(d, nm(m), K).mean for m in R}; top = max(R, key=lambda m: R[m][1]); ora = max(acc, key=acc.get)
                for h in HULL:
                    e = D.diff(d, h, nm(top), K); cells.append((d, K, h, lab(top, R), acc[top], e)); best.append([NAME[d], K, LAB[h], lab(ora, R), f'{acc[ora]:.2f}', D.diff(d, h, nm(ora), K).ci()])
                    full.append([NAME[d], K, LAB[h], *(D.diff(d, h, nm(m), K).ci() for m in R)])
        q = holm([c[5].p for c in cells]); sg = [c[5].sign() if a < .05 else 0 for c, a in zip(cells, q)]
        rows = [[NAME[d], K, LAB[h], l, f'{a:.2f}', f'{D.last(d, h, K).mean:.2f}', f'{e.mean:+.2f} [{e.lo:+.2f}, {e.hi:+.2f}]', ' / '.join(f'{v:+.2f}' for v in e.seeds.values()), f'[{e.ilo:+.2f}, {e.ihi:+.2f}]', f'[{e.tlo:+.2f}, {e.thi:+.2f}]', f'{e.p:.4f}', f'{x:.4f}', {1: 'positive', -1: 'negative', 0: '-'}[g]] for (d, K, h, l, a, e), x, g in zip(cells, q, sg)]
        out += [f'## {T} tasks: SoftHull minus the strongest rival by training CV ({sg.count(1)} positive, {sg.count(-1)} negative of 12)\n', md(['dataset', 'rays', 'SoftHull rule', 'strongest rival', 'rival accuracy', 'SoftHull accuracy', 'difference (class interval)', 'per seed', 'image interval', 't interval over seeds', 'p', 'Holm p', 'cell'], rows),
                f'## {T} tasks: SoftHull minus every own-tuned rival\n', md(['dataset', 'rays', 'SoftHull rule', *(LAB[m] for m in ('mean', *RIV))], full),
                f'## {T} tasks: bound, rival with the best test accuracy (chosen on test data, biased against SoftHull)\n', md(['dataset', 'rays', 'SoftHull rule', 'rival', 'rival accuracy', 'difference'], best)]
    open(f'{TAB}/a3_paired_strongest.md', 'w').write('\n'.join(out)); print('\n'.join(out))


if __name__ == '__main__':
    main()
