"""Phases 6-9 extras from saved predictions: Pareto tables, scarcity detail, transport interaction, figures. No GPU."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.a2.engine import OUT
from experiments.a2.report import DS, DST, NAME, ci, est, hits, load, md, stored

FIG = 'reports/figures'; BLUE, ORANGE, AQUA, YELLOW, GRAY = '#257de0', '#f47230', '#00b894', '#f2a600', '#9c9c9c'; INK, SUB, GRID = '#191919', '#666666', '#e4e4e4'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRID, 'axes.labelcolor': SUB, 'text.color': INK, 'xtick.color': SUB, 'ytick.color': SUB, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
FAM = [('SoftHull, evidence weights', BLUE, 'o', lambda a: 'ew' in a), ('SoftHull, l2 or count-scaled', ORANGE, 's', lambda a: 'l2' in a or 'ref' in a), ('soft / nearest multi-mean, subspace', AQUA, '^', lambda a: any(k in a for k in ('soft', 'nearest', 'subspace'))), ('class mean', INK, 'D', lambda a: 'mean' in a)]
fam = lambda a: next(f for f in FAM if f[3](a))
LAB = {'1 class mean': 'class mean', '5 reference': 'released', '7 ew K12': 'ew, 12 rays', '10 B ew': 'selected', 'U2 ew': 'ew, 2 rays', '12 subspace matched': 'subspace', '11 soft matched': 'soft'}


def front(p):
    """Names not dominated: nobody has accuracy >= and every cost <= with one strict."""
    return [a for a, (c, v) in p.items() if not any((w >= v and all(x <= y for x, y in zip(d, c)) and (w > v or any(x < y for x, y in zip(d, c)))) for b, (d, w) in p.items() if b != a)]


def save(f, n): f.savefig(f'{FIG}/{n}.png', dpi=200, bbox_inches='tight'); f.savefig(f'{FIG}/{n}.pdf', bbox_inches='tight'); plt.close(f)


def main():
    os.makedirs(FIG, exist_ok=True); out = []; D = {d: load('main', d) for d in DS}; A = json.loads(str(D['imageneta'][1993]['spec'])); lat = json.load(open(f'{OUT}/latency_arms.json'))['rows']; L = {(r['arm'], r['batch']): r['scoring_ms'] for r in lat}
    acc = {d: {a: est({s: (hits(z, a, 'last'), z['y']) for s, z in D[d].items()}) for a in A} for d in DS}; vec = {d: {a: float(np.mean([stored(z, A[a][0]) for z in D[d].values()])) for a in A} for d in DS}
    uniq = [a for a in A if a != 'U2 l2']   # identical to arm 4
    fm = {d: front({a: ((round(vec[d][a], 3),), acc[d][a]['mean']) for a in uniq}) for d in DS}; fl = {b: front({a: ((round(vec['imagenetr'][a], 3), L[a, b]), acc['imagenetr'][a]['mean']) for a in uniq}) for b in (1, 512)}
    avg = {a: np.mean([acc[d][a]['mean'] for d in DS]) for a in uniq}; va = {a: np.mean([vec[d][a] for d in DS]) for a in uniq}; fa = front({a: ((round(va[a], 3),), avg[a]) for a in uniq})
    mb = lambda v: v*200*768*4/1e6; rows = []
    for a in sorted(uniq, key=lambda a: va[a]): rows.append([a, *(f"{vec[d][a]:.2f} / {acc[d][a]['mean']:.2f}"+(' ●' if a in fm[d] else '') for d in DS), f'{va[a]:.2f} / {avg[a]:.2f}'+(' ●' if a in fa else ''), f"{mb(vec['imagenetr'][a]):.2f}", f'{L[a, 1]:.1f}', f'{L[a, 512]:.1f}', ' '.join(str(b) for b in (1, 512) if a in fl[b])])
    out.append('## Pareto: stored vectors per class / last accuracy, 100 tasks (● = not dominated on point estimates)\n\n'+md(['arm', *(NAME[d] for d in DS), 'mean of 3 datasets', 'vectors MB (ImageNet-R)', 'scoring ms, batch 1', 'scoring ms, batch 512', 'non-dominated with latency too, batch'], rows))
    pairs = [('U2 ew', '1 class mean'), ('U2 ew', '5 reference'), ('U2 ew', '3 soft K2'), ('U2 ew', '4 SoftHull K2 l2'), ('10 B ew', 'U2 ew'), ('10 B ew', 'U4 ew'), ('10 B ew', 'U6 ew'), ('10 B ew', '7 ew K12')]
    out.append('Differences behind the frontier (points, 95 % class-cluster interval, uncorrected, exploratory)\n\n'+md(['arm', 'minus', *(NAME[d] for d in DS)], [[a, b, *(ci(est({s: (hits(z, a, 'last')-hits(z, b, 'last'), z['y']) for s, z in D[d].items()})) for d in DS)] for a, b in pairs]))
    # rays and support
    rows = []
    for d in DS:
        for a in ('5 reference', '8 B l2', '9 C l2', '10 B ew', '10 C ew', 'D4 ew'):
            K = np.concatenate([z['K|'+json.dumps(A[a][0])] for z in D[d].values()]); n = np.concatenate([z['n'] for z in D[d].values()]); r = n/K; rows.append([NAME[d], a, f'{K.mean():.2f}', *(f'{np.mean(K == 1):.0%}',), f'{np.mean(K >= 12):.0%}', f'{np.median(r):.1f}', f'{np.percentile(r, 5):.1f}', f'{np.corrcoef(K, np.log(n))[0, 1]:+.2f}' if K.std() else 'n/a'])
    out.append('## Ray counts and support\n\n'+md(['dataset', 'arm', 'mean rays', 'classes with 1 ray', 'classes with 12', 'median images per ray', '5th percentile', 'correlation of rays with log class size'], rows))
    # scarcity detail
    Z = load('scarcity', 'imagenetr'); sa = json.loads(str(Z[1993]['spec'])); conds = ('full', 'max40', 'max20', 'max10', 'Asizes')
    for metric in ('macro', 'smallest third of classes (by images left)', 'SD over classes of predicted / true count'):
        rows = []
        for a in sa:
            r = [a]
            for c in conds:
                per = []
                for z in Z.values():
                    v = []
                    for k in [k for k in z if k.startswith(f'pred|{a}|{c}|')]:
                        y = z['y']; h = z[k] == y; n = np.bincount(y, minlength=200); C = np.bincount(y, h, 200)/n; left = z['n|'+k.split('|', 2)[2]]
                        if metric[0] == 'm': v.append(100*C.mean())
                        elif metric.startswith('small'): v.append(100*h[np.isin(y, np.argsort(left, kind='stable')[:67])].mean())
                        else: v.append((np.bincount(z[k], minlength=200)/n).std())
                    per.append(np.mean(v))
                r.append(f'{np.mean(per):.2f} ± {np.std(per, ddof=1):.2f}')
            rows.append(r)
        out.append(f'## Scarcity, ImageNet-R: {metric}\n\n'+md(['arm', *conds], rows))
    sacc = lambda z, a, c: np.mean([z[k] == z['y'] for k in z if k.startswith(f'pred|{a}|{c}|')], 0); e = {}
    for a in sa:
        for b in ('1 class mean', '5 reference'):
            for c in conds: e[a, b, c] = est({s: (sacc(z, a, c)-sacc(z, b, c), z['y']) for s, z in Z.items()})
    out.append('## Scarcity interaction: change of the gap to the class mean from full data to ImageNet-A sizes\n\n'+md(['arm', 'change (points)'], [[a, ci(est({s: ((sacc(z, a, 'Asizes')-sacc(z, '1 class mean', 'Asizes'))-(sacc(z, a, 'full')-sacc(z, '1 class mean', 'full')), z['y']) for s, z in Z.items()}))] for a in sa if a != '1 class mean']))
    # transport interaction
    rows = []; O = {d: load('oracle', d) for d in DS}; g = lambda z, a: (z[f'pred|{a}|transported'][-1] == z['y'])*1.-(z[f'pred|{a}|static'][-1] == z['y'])
    for a, b in (('7 ew K12', '5 reference'), ('10 B ew', '5 reference'), ('10 B ew', '7 ew K12'), ('10 B ew', '1 class mean'), ('10 B ew', '11 soft matched')): rows.append([a, b, *(ci(est({s: (g(z, a)-g(z, b), z['y']) for s, z in O[d].items()})) for d in DS)])
    out.append('## Does the arm change the benefit of transport? (transported - static) of the arm minus the same for the other arm, last accuracy\n\n'+md(['arm', 'minus', *(NAME[d] for d in DS)], rows))
    open(f'{DST}/a2_analysis.md', 'w').write('# Phase A2 additional analyses (generated by experiments/a2/analysis.py)\n\n'+'\n'.join(out))
    json.dump(dict(frontier_memory=fm, frontier_mean=fa, frontier_memory_latency_imagenetr=fl), open(f'{DST}/a2_pareto.json', 'w'), indent=1)
    # figure 1: accuracy vs vectors
    off = dict(imageneta={'1 class mean': (-4, 17, 'left'), 'U2 ew': (6, 4, 'left'), '10 B ew': (6, -10, 'left'), '7 ew K12': (0, 7, 'center'), '5 reference': (0, -13, 'center')},
               imagenetr={'1 class mean': (-3, 8, 'left'), 'U2 ew': (-6, 4, 'right'), '10 B ew': (-7, 4, 'right'), '7 ew K12': (7, -12, 'center'), '5 reference': (0, -13, 'center')},
               cub200={'1 class mean': (4, -12, 'left'), 'U2 ew': (0, 8, 'center'), '10 B ew': (2, 8, 'center'), '7 ew K12': (0, -13, 'center'), '5 reference': (-8, -3, 'right')})
    f, ax = plt.subplots(1, 3, figsize=(10.5, 3.5))
    for x, d in zip(ax, DS):
        F = sorted(fm[d], key=lambda a: vec[d][a]); x.step([vec[d][a] for a in F]+[13], [acc[d][a]['mean'] for a in F]+[acc[d][F[-1]]['mean']], where='post', color=GRAY, lw=1, zorder=1)
        for a in uniq: n, c, m, _ = fam(a); x.plot(vec[d][a], acc[d][a]['mean'], m, color=c, ms=8 if a == '10 B ew' else 6, mec='white', mew=.8, zorder=3)
        for a, (dx, dy, ha) in off[d].items(): x.annotate(LAB[a], (vec[d][a], acc[d][a]['mean']), xytext=(dx, dy), textcoords='offset points', ha=ha, fontsize=7, color=INK)
        x.set_xscale('log'); x.set_xticks([1, 2, 4, 8, 12], ['1', '2', '4', '8', '12']); x.minorticks_off(); x.grid(axis='y', color=GRID, lw=.6); x.set_title(NAME[d], loc='left', fontsize=9); x.set_xlabel('stored vectors per class')
    ax[0].set_ylabel('final accuracy, 100 tasks (%)'); f.legend(handles=[plt.Line2D([], [], marker=m, color=c, ls='', ms=6, label=n) for n, c, m, _ in FAM]+[plt.Line2D([], [], color=GRAY, lw=1, label='frontier (point estimates)')], loc='upper center', ncol=5, frameon=False, bbox_to_anchor=(.5, 1.06)); f.tight_layout(); save(f, 'a2_pareto')
    # figure 2: scarcity, gap to the class mean
    f, x = plt.subplots(figsize=(6.4, 3.4)); x.axhline(0, color=SUB, lw=.8)
    for i, (a, c, m, n) in enumerate((('5 reference', ORANGE, 's', 'released SoftHull'), ('7 ew K12', BLUE, 'o', 'evidence weights, 12 rays'), ('10 B ew', AQUA, '^', 'evidence weights, adaptive (selected)'))):
        v = [e[a, '1 class mean', k] for k in conds]; p = np.arange(5)+(i-1)*.16; x.vlines(p, [q['lo'] for q in v], [q['hi'] for q in v], color=c, lw=2); x.plot(p, [q['mean'] for q in v], m, color=c, ms=7, mec='white', mew=.8, label=n)
    x.set_xticks(range(5), ['all images', 'at most 40', 'at most 20', 'at most 10', 'ImageNet-A\nclass sizes']); x.set_ylabel('accuracy minus class mean (points)'); x.grid(axis='y', color=GRID, lw=.6); x.legend(frameon=False, fontsize=7); x.set_title('ImageNet-R with fewer images per class: gap to the class mean', loc='left', fontsize=9); save(f, 'a2_scarcity')
    print('done'); print(open(f'{DST}/a2_analysis.md').read())


if __name__ == '__main__':
    main()
