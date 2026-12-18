"""Tables, per-seed CSV and figures for experiment 2 (PROTOCOL_ORACLE.md). Runs on whatever is finished."""
import csv
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.a1 import report as R
from experiments.a1.common import RESEARCH

IN = f'{RESEARCH}/logs/phaseA1/oracle'; GEO = (('mean', 'class mean'), ('cone12', 'cone, 12 rays'), ('soft12', 'soft multi-mean, 12 rays'), ('cone2', 'cone, 2 rays (exploratory)'))


def spearman(a, b): return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def ratio(D, g, metric, orc='oracle'):
    """(transported - static) / (oracle - static) from seed-averaged accuracies, class-cluster bootstrap."""
    s = {}; b = {}
    for arm in ('static', 'transported', orc):
        v = []; w = []
        for d in D.values():
            h = d.hits(f'{g}|{arm}'); h = h[-1:] if metric == 'last' else h; S, N = R.by_class(h, d.y); v.append((S.sum(1)/N.sum(1)).mean()); w.append(((R.W@S.T)/np.maximum(R.W@N.T, 1)).mean(1))
        s[arm] = np.mean(v); b[arm] = np.mean(w, 0)
    gap = b[orc]-b['static']; lo, hi = np.percentile(gap, [2.5, 97.5])
    if lo <= 0 <= hi: return None
    gap = np.where(np.abs(gap) < 1e-12, np.nan, gap); q = np.nanpercentile((b['transported']-b['static'])/gap, [2.5, 97.5]); return 100*(s['transported']-s['static'])/(s[orc]-s['static']), 100*q[0], 100*q[1]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f'{IN}/report'; os.makedirs(out, exist_ok=True); R.IN = IN; D = R.load('oracle'); have = [d for d in R.DS if D[d]]; txt = []; say = txt.append; J = {(d, s): json.load(open(f'{IN}/oracle_{d}_{s}_t100.json')) for d in have for s in D[d]}
    say('# Experiment 2: oracle geometry recovery, 100 tasks\n\nOracle memories use re-encoded old training images, for evaluation only. ± is the SD over seeds, brackets are 95% class-cluster bootstrap intervals, **S** / ns = supported / not supported under the fixed rule (needs 3 seeds).\n')
    say('Seeds finished: '+', '.join(f'{R.NAME[d]} {len(D[d])}' for d in have)+'\n')
    for m in ('last', 'avg5'):
        say(f'\n## Accuracy, {"last session" if m == "last" else "mean of five sessions"} (%)\n'); rows = []
        for g, gn in GEO:
            for arm in ('static', 'transported', 'oracle')+(('matched',) if g in ('cone12', 'soft12') else ())+('native', 'full'): rows.append((gn, arm, *(R.pm(R.level(D, d, 100, f'{g}|{arm}', m, 'oracle accuracy')) for d in have)))
        say(R.md(['geometry', 'memory', *(R.NAME[d] for d in have)], rows)); say('static / transported / oracle / matched share the transported metric; native = static vectors and scatter; full = oracle vectors and scatter.\n')
        say(f'\n## Gaps (points) and recovered fraction, {m}\n'); rows = []
        for g, gn in GEO:
            for orc in ('oracle', 'matched') if g in ('cone12', 'soft12') else ('oracle',):
                for d in have:
                    e = [R.diff(D, d, 100, f'{g}|{a}', f'{g}|{b}', m, 'oracle gaps') for a, b in ((orc, 'static'), ('transported', 'static'), (orc, 'transported'))]; r = ratio(D[d], g, m, orc)
                    rows.append((gn, orc, R.NAME[d], *map(R.ci, e), 'undefined' if r is None else f'{r[0]:.0f}% [{r[1]:.0f}, {r[2]:.0f}]'))
                    R.ROWS.append(dict(R.ROWS[-1], table='recovered fraction (%)', quantity=f'{g} vs {orc}', metric=m, verdict='undefined' if r is None else '', mean='' if r is None else round(r[0], 2), sd='', class_ci_low='' if r is None else round(r[1], 2), class_ci_high='' if r is None else round(r[2], 2), seed_t_low='', seed_t_high='', seed_1993='', seed_1994='', seed_1995=''))
        say(R.md(['geometry', 'oracle', 'dataset', 'oracle minus static', 'transported minus static', 'oracle minus transported', 'gap recovered'], rows))
        say(f'\n## Does transport leave cones further from their oracle than means? {m}\n'); rows = []
        for a, b in (('cone12', 'mean'), ('soft12', 'mean'), ('cone12', 'soft12')): rows.append((f'{a} minus {b}', *(R.ci(R.gap(D, d, 100, lambda x: (x.hits(f'{a}|oracle')-x.hits(f'{a}|transported'))-(x.hits(f'{b}|oracle')-x.hits(f'{b}|transported')), f'remaining gap, {a} minus {b}', m, 'recovery comparison')) for d in have)))
        say(R.md(['remaining gap (oracle minus transported)', *(R.NAME[d] for d in have)], rows))
    say('\n## Geometric error at the last session (mean over classes, then mean ± SD over seeds)\n'); C = lambda d, s, k, i=-1: D[d][s].z['cls_'+k][i]
    def seeds(d, f): v = np.array([f(s) for s in D[d]]); return f'{v.mean():.3f}'+(f' ± {v.std(ddof=1):.3f}' if len(v) > 1 else '')
    rows = [(n, *(x for d in have for x in (seeds(d, lambda s: np.nanmean(C(d, s, k+'_st'))), seeds(d, lambda s: np.nanmean(C(d, s, k+'_tr'))), seeds(d, lambda s: np.nanmean(C(d, s, f))) if f else ''))) for n, k, f in (('mean error (lower is better)', 'mean', None), ('whitened cosine of means', 'meancos', None), ('ray cosine, matched rays', 'ray', None), ('ray cosine, best one-to-one match', 'rayopt', 'rayopt_floor'), ('cone error (lower is better)', 'cone', 'cone_floor'))]
    rows.append(('scatter error (lower is better)', *(x for d in have for x in (seeds(d, lambda s: J[d, s]['scatter'][-1]['scatter_st']), seeds(d, lambda s: J[d, s]['scatter'][-1]['scatter_tr']), ''))))
    say(R.md(['quantity', *(f'{R.NAME[d]} {a}' for d in have for a in ('static', 'transported', 're-clustering alone'))], rows)); say('Re-clustering alone compares the matched oracle with a fresh k-means oracle: no transport method can be expected to do better on those two rows.\n')
    say('\n## By session: mean drift, mean-error reduction, ray cosine (static, transported)\n'); rows = []
    for i in range(5):
        r = [f'{20*(i+1)}%']
        for d in have: r += [seeds(d, lambda s: np.nanmean(C(d, s, 'drift', i))), seeds(d, lambda s: 1-np.nanmean(C(d, s, 'mean_tr', i))/np.nanmean(C(d, s, 'mean_st', i))), seeds(d, lambda s: np.nanmean(C(d, s, 'ray_st', i))), seeds(d, lambda s: np.nanmean(C(d, s, 'ray_tr', i)))]
        rows.append(r)
    say(R.md(['tasks seen', *(f'{R.NAME[d]} {a}' for d in have for a in ('drift', 'error reduction', 'ray cos static', 'ray cos transported'))], rows))
    say('\n## Drift and transport effectiveness, last session (Spearman over classes that arrived before the last task, per seed)\n'); rows = []; pts = {}
    for d in have:
        per = {}
        for s, x in D[d].items():
            ok = C(d, s, 'age') > 0; dr, age = C(d, s, 'drift')[ok], C(d, s, 'age')[ok]; acc = lambda k: R.by_class(x.hits(k)[-1:], x.y)[0][0][ok]/R.by_class(x.hits(k)[-1:], x.y)[1][0][ok]; terc = np.digitize(age, np.percentile(age, [33.3, 66.7]))
            eff = {'fraction of mean error removed': 1-C(d, s, 'mean_tr')[ok]/C(d, s, 'mean_st')[ok], 'absolute mean error removed': C(d, s, 'mean_st')[ok]-C(d, s, 'mean_tr')[ok], 'ray cosine gained': C(d, s, 'ray_tr')[ok]-C(d, s, 'ray_st')[ok], 'class-mean accuracy gained': acc('mean|transported')-acc('mean|static'), 'cone accuracy gained': acc('cone12|transported')-acc('cone12|static')}; pts[d, s] = (dr, eff)
            per.setdefault('drift vs age', []).append((spearman(dr, age), np.nan))
            for k, v in eff.items(): per.setdefault('drift vs '+k, []).append((spearman(dr, v), np.mean([spearman(dr[terc == q], v[terc == q]) if v[terc == q].std() > 0 else 0 for q in range(3)])))
        for k, v in per.items(): rows.append((R.NAME[d], k, ' / '.join(f'{a:+.2f}' for a, _ in v), '' if np.isnan(v[0][1]) else ' / '.join(f'{b:+.2f}' for _, b in v)))
    say(R.md(['dataset', 'pair', 'Spearman by seed', 'within age terciles, by seed'], rows)); say('Associations over classes, not causal effects.\n')
    with open(f'{out}/oracle_tables.md', 'w') as f: f.write('\n'.join(txt))
    with open(f'{out}/oracle_effects_per_seed.csv', 'w', newline='') as f: w = csv.DictWriter(f, R.ROWS[0].keys()); w.writeheader(); w.writerows(R.ROWS)
    figures(out, D, have, pts, C); print('written', out)


def figures(out, D, have, pts, C):
    from experiments.a1 import figures as F; plt = F.plt
    def save(fig, n): fig.tight_layout(); fig.savefig(f'{out}/{n}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{n}.png', dpi=220, bbox_inches='tight'); plt.close(fig)
    arms = (('static', F.ORANGE), ('transported', F.BLUE), ('oracle', F.AQUA)); fig, axs = plt.subplots(1, len(have), figsize=(1.4+2.4*len(have), 2.2), sharey=True, squeeze=False)
    for ax, d in zip(axs[0], have):
        for i, (g, _) in enumerate(GEO[:3]):
            v = {a: np.array([100*np.nanmean(x.hits(f'{g}|{a}')[-1]) for x in D[d].values()]) for a, _ in arms}; ax.plot([v[a].mean() for a, _ in arms], [-i]*3, color=F.GRID, lw=2, zorder=1)
            for j, (a, c) in enumerate(arms): ax.scatter(v[a], [-i-.2]*len(v[a]), s=8, color='white', edgecolor=c, lw=.8, zorder=2); ax.scatter(v[a].mean(), -i, s=42, color=c, edgecolor='white', lw=1, zorder=3, label=a if i == 0 else None)
        ax.set_title(R.NAME[d]); ax.set_xlabel('Last accuracy (%)'); ax.grid(axis='x', color=F.GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines['left'].set_visible(False); ax.set_yticks([0, -1, -2], ['Class mean', 'Cone', 'Soft multi-mean']); ax.set_ylim(-2.5, .4)
    h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', bbox_to_anchor=(.5, .97), ncol=3, frameon=False); save(fig, 'oracle_fig1_accuracy')
    fig, axs = plt.subplots(1, len(have), figsize=(.5+2.4*len(have), 2.3), sharey=True, squeeze=False)
    for ax, d in zip(axs[0], have):
        for k, n, c in (('ray_st', 'static', F.ORANGE), ('ray_tr', 'transported', F.BLUE)):
            v = np.array([[np.nanmean(C(d, s, k, i)) for i in range(5)] for s in D[d]]); ax.plot(range(20, 101, 20), v.mean(0), color=c, lw=2, marker='o', ms=5, mec='white', label=n)
            for r in v: ax.plot(range(20, 101, 20), r, color=c, lw=.6, alpha=.5)
        ax.set_title(R.NAME[d]); ax.set_xlabel('Tasks seen'); ax.grid(axis='y', color=F.GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    axs[0][0].set_ylabel('Ray cosine to oracle'); h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', bbox_to_anchor=(.5, .97), ncol=2, frameon=False); save(fig, 'oracle_fig2_alignment')
    fig, axs = plt.subplots(1, len(have), figsize=(.5+2.4*len(have), 2.3), sharey=True, squeeze=False)
    for ax, d in zip(axs[0], have):
        for s in D[d]: dr, e = pts[d, s]; ax.scatter(dr, 100*e['fraction of mean error removed'], s=9, color=F.BLUE, alpha=.35, lw=0)
        ax.axhline(0, color='#9c9c9c', lw=1); ax.set_title(R.NAME[d]); ax.set_xlabel('Feature drift since arrival'); ax.grid(color=F.GRID, lw=.6); ax.set_axisbelow(True); ax.tick_params(length=0)
    axs[0][0].set_ylabel('Mean error removed (%)'); save(fig, 'oracle_fig3_drift')


if __name__ == '__main__':
    main()
