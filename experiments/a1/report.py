"""Consolidated tables, per-seed results, intervals, rule-based verdicts (PROTOCOL.md) and figures from the attribution outputs.
Runs on whatever is finished and says what is missing. Usage: python -m experiments.a1.report [output folder]"""
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import t as student

from experiments.a1.common import RESEARCH

IN = f'{RESEARCH}/logs/phaseA1/attribution'; DS = ('imageneta', 'imagenetr', 'cub200'); NAME = dict(imageneta='ImageNet-A', imagenetr='ImageNet-R', cub200='CUB-200'); SEEDS = (1993, 1994, 1995); KS = (1, 2, 4, 8, 12, 24)
MEAN = 'mean|vec-tr|met-tr'; CONE = 'g|cone|12|l2|0.01'; B = 2000; W = np.random.default_rng(0).multinomial(200, np.ones(200)/200, size=B).astype(float); ROWS = []; CLAIMS = []


class Data:
    """hits(key): sessions x images, 1 / 0, NaN where the class is not seen yet (1 session for the final-only experiments)."""
    def __init__(self, kind, ds, seed, T):
        z = np.load(f'{IN}/{kind}_{ds}_{seed}_t{T}.npz'); self.z = {k: z[k] for k in z.files}; self.y = self.z['y']
    def pred(self, k): return np.atleast_2d(self.z[k])
    def hits(self, k): p = self.pred(k); return np.where(p < 0, np.nan, p == self.y)


def load(kind, T=100): return {d: {s: Data(kind, d, s, T) for s in SEEDS if os.path.exists(f'{IN}/{kind}_{d}_{s}_t{T}.npz')} for d in DS}


def by_class(h, y):
    ok = ~np.isnan(h); return np.stack([np.bincount(y, np.nan_to_num(r), 200) for r in h]), np.stack([np.bincount(y, o.astype(float), 200) for o in ok])


def estimate(pairs, metric='last'):
    """pairs: {seed: (value matrix sessions x images, y)}, values = accuracy or paired difference. Points."""
    per = {}; boot = np.zeros(B)
    for s, (h, y) in pairs.items():
        h = h[-1:] if metric == 'last' else h; S, N = by_class(h, y); per[s] = float(100*(S.sum(1)/N.sum(1)).mean()); boot += 100*((W@S.T)/np.maximum(W@N.T, 1)).mean(1)/len(pairs)
    v = np.array(list(per.values())); sd = float(v.std(ddof=1)) if len(v) > 1 else float('nan'); m = float(v.mean()); q = student.ppf(.975, len(v)-1)*sd/len(v)**.5 if len(v) > 1 else float('nan')
    lo, hi = np.percentile(boot, [2.5, 97.5]); return dict(mean=m, sd=sd, lo=float(lo), hi=float(hi), tlo=m-q, thi=m+q, seeds=per)


def verdict(e):
    v = list(e['seeds'].values())
    if len(v) < 3: return 'INCOMPLETE'
    return 'SUPPORTED' if (all(x > 0 for x in v) or all(x < 0 for x in v)) and (e['lo'] > 0 or e['hi'] < 0) else 'NOT SUPPORTED'


def note(table, ds, T, what, metric, e, verd=''):
    ROWS.append(dict(table=table, dataset=ds, tasks=T, quantity=what, metric=metric, mean=round(e['mean'], 3), sd=round(e['sd'], 3), class_ci_low=round(e['lo'], 3), class_ci_high=round(e['hi'], 3),
                     seed_t_low=round(e['tlo'], 3), seed_t_high=round(e['thi'], 3), **{f'seed_{s}': round(e['seeds'][s], 3) if s in e['seeds'] else '' for s in SEEDS}, verdict=verd)); return e


def level(D, ds, T, key, metric, table): return note(table, ds, T, key, metric, estimate({s: (d.hits(key), d.y) for s, d in D[ds].items()}, metric))
def gap(D, ds, T, f, what, metric, table):
    e = estimate({s: (f(d), d.y) for s, d in D[ds].items()}, metric); return note(table, ds, T, what, metric, e, verdict(e))
def diff(D, ds, T, a, b, metric, table): return gap(D, ds, T, lambda d: d.hits(a)-d.hits(b), f'{a} minus {b}', metric, table)
pm = lambda e: f"{e['mean']:.2f} ± {e['sd']:.2f}" if len(e['seeds']) > 1 else f"{e['mean']:.2f}"
ci = lambda e: f"{e['mean']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}]"+{'SUPPORTED': ' **S**', 'NOT SUPPORTED': ' ns', 'INCOMPLETE': ' (incomplete)'}[verdict(e)]
def md(head, rows): return '\n'.join(['| '+' | '.join(head)+' |', '|'+'---|'*len(head), *('| '+' | '.join(str(x).replace('|', ' ') for x in r)+' |' for r in rows)])+'\n'
def claim(text, es): CLAIMS.append((text, {NAME[d]: (verdict(e), ci(e)) for d, e in es.items()}))


def selection():
    """CV choice of one setting per method (and with K fixed to 12), averaged over the three datasets."""
    cv = {}
    for d in DS:
        p = f'{IN}/cv_{d}_1993_t100.npz'
        if not os.path.exists(p): return None, None
        z = np.load(p); cv[d] = {k: 100*float((z[k] == z['y']).mean()) for k in z.files if '|' in k}
    avg = {k: np.mean([cv[d][k] for d in DS]) for k in cv[DS[0]]}; pick = {'class mean': MEAN}
    fam = {'nearest ray': lambda k: k[1] == 'nearest', 'soft multi-mean': lambda k: k[1] == 'soft', 'subspace': lambda k: k[1] == 'subspace', 'affine hull': lambda k: k[1] == 'affine', 'convex hull': lambda k: k[1] == 'convex',
           'cone, l2 or none': lambda k: k[1] == 'cone' and k[3] in ('l2', 'none'), 'cone, any penalty': lambda k: k[1] == 'cone'}
    for n, f in fam.items():
        for tag, g in (('', lambda k: True), (' (K = 12)', lambda k: k[2] == '12')):
            c = [k for k in avg if k.startswith('g|') and f(k.split('|')) and g(k.split('|'))]; pick[n+tag] = max(c, key=avg.get)
    return pick, {k: (avg[k], {d: cv[d][k] for d in DS}) for k in avg}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f'{IN}/report'; os.makedirs(out, exist_ok=True); txt = []; say = txt.append; pick, cv = selection(); tau = pick['soft multi-mean (K = 12)'].split('|')[-1] if pick else '0.1'
    say('# SoftHull attribution: generated tables\n\n± is the SD over class-order seeds. Brackets are 95% class-cluster bootstrap intervals. **S** = supported and ns = not supported under the rule in PROTOCOL.md. Points = percentage points of accuracy.\n')
    say('## 1. Audit\n'); au = [json.load(open(p)) for p in sorted(glob.glob(f'{IN}/audit_*.json'))]
    say(md(['run', 'tasks intact', 'all training images', 'map error', 'predictions', 'resumed'], [(a['run'], a['tasks_ok'], a['train_images_covered'], f"{a['map_factor_max_error']:.0e}", a['predictions_ok'], a['resumed']) for a in au]))
    for T in (100, 50):
        G = load('geometry', T); have = [d for d in DS if G[d]]
        if not have: say(f'\n## {T} tasks: no geometry results yet\n'); continue
        say(f"\n## {T} tasks (seeds finished: {', '.join(f'{NAME[d]} {len(G[d])}' for d in have)})\n")
        geo = [('class mean', MEAN), ('nearest ray', 'g|nearest|12|-|0'), (f'soft multi-mean (tau {tau}, CV)', f'g|soft|12|-|{tau}'), ('linear subspace', 'g|subspace|12|l2|0.01'), ('affine hull', 'g|affine|12|l2|0.01'), ('convex hull', 'g|convex|12|l2|0.01'), ('cone (SoftHull)', CONE)]
        for m in ('last', 'avg5'):
            say(f'\n### 2. Matched geometries, K = 12, lam 0.01, {m} accuracy (%) and SoftHull minus geometry (points)\n')
            say(md(['geometry', *(x for d in have for x in (NAME[d], 'SoftHull minus it'))], [(n, *(x for d in have for x in (pm(level(G, d, T, k, m, 'geometry')), '' if k == CONE else ci(diff(G, d, T, CONE, k, m, 'geometry'))))) for n, k in geo]))
        if T == 100:
            for n, k in geo[:-1]: claim(f'SoftHull (K = 12, lam 0.01) and {n} differ in last accuracy (positive: SoftHull better)', {d: diff(G, d, T, CONE, k, 'last', 'claims') for d in have})
        say('\n### 2b. The same four hulls without a penalty (lam 0), last accuracy\n')
        say(md(['geometry', *(NAME[d] for d in have)], [(n, *(pm(level(G, d, T, f'g|{k}|12|none|0', 'last', 'geometry lam 0')) for d in have)) for n, k in (('linear subspace', 'subspace'), ('affine hull', 'affine'), ('convex hull', 'convex'), ('cone', 'cone'))]))
        say('\n### 2c. What each constraint does, K = 12, lam 0.01, last accuracy (points)\n'); h = lambda d, k: d.hits(f'g|{k}|12|l2|0.01'); rows = []
        for n, f in (('nonnegativity (a >= 0)', lambda d: ((h(d, 'cone')-h(d, 'subspace'))+(h(d, 'convex')-h(d, 'affine')))/2), ('sum to one', lambda d: ((h(d, 'affine')-h(d, 'subspace'))+(h(d, 'convex')-h(d, 'cone')))/2), ('interaction', lambda d: (h(d, 'convex')-h(d, 'affine'))-(h(d, 'cone')-h(d, 'subspace')))):
            es = {d: gap(G, d, T, f, n, 'last', 'constraints') for d in have}; rows.append((n, *(ci(es[d]) for d in have)))
            if T == 100: claim(f'Constraint effect, {n}, on last accuracy', es)
        say(md(['constraint', *(NAME[d] for d in have)], rows))
        say('\n### 3. Stored-vector transport and scatter transport, separated (points)\n'); rows = []
        M_ = lambda d, v, m: d.hits(f'mean|vec-{v}|met-{m}'); C_ = lambda d, v, m: d.hits(f'cone12|build-{m}|vec-{v}|met-{m}')
        fac = lambda X: (('vectors', lambda d: ((X(d, 'tr', 'tr')-X(d, 'st', 'tr'))+(X(d, 'tr', 'st')-X(d, 'st', 'st')))/2), ('scatter', lambda d: ((X(d, 'tr', 'tr')-X(d, 'tr', 'st'))+(X(d, 'st', 'tr')-X(d, 'st', 'st')))/2), ('vectors x scatter', lambda d: X(d, 'tr', 'tr')-X(d, 'st', 'tr')-X(d, 'tr', 'st')+X(d, 'st', 'st')))
        for gn, X in (('class mean', M_), ('cone', C_)):
            for en, f in fac(X):
                for m in ('last', 'avg5'):
                    es = {d: gap(G, d, T, f, f'{gn}: {en}', m, 'transport') for d in have}; rows.append((gn, en, m, *(ci(es[d]) for d in have)))
                    if T == 100 and m == 'last': claim(f'Transport of {en} changes {gn} last accuracy', es)
        for en, f in (('build scatter only', lambda d: sum(d.hits(f'cone12|build-tr|vec-{v}|met-{m}')-d.hits(f'cone12|build-st|vec-{v}|met-{m}') for v in ('tr', 'st') for m in ('tr', 'st'))/4), ('scoring scatter only', lambda d: sum(d.hits(f'cone12|build-{b}|vec-{v}|met-tr')-d.hits(f'cone12|build-{b}|vec-{v}|met-st') for v in ('tr', 'st') for b in ('tr', 'st'))/4)):
            rows.append(('cone', en, 'last', *(ci(gap(G, d, T, f, f'cone: {en}', 'last', 'transport')) for d in have)))
        say(md(['memory', 'transported part', 'metric', *(NAME[d] for d in have)], rows))
        say(md(['memory', 'vectors', 'scatter', *(f'{NAME[d]} last (%)' for d in have)], [(gn, v, m, *(pm(level(G, d, T, f'mean|vec-{v}|met-{m}' if gn == 'class mean' else f'cone12|build-{m}|vec-{v}|met-{m}', 'last', 'transport levels')) for d in have)) for gn in ('class mean', 'cone') for v in ('st', 'tr') for m in ('st', 'tr')]))
        say('\n### 5. Ray count, cone, lam 0.01 (2 rays: exploratory, first chosen on test data)\n'); act = {d: [json.load(open(p)) for p in sorted(glob.glob(f'{IN}/active_{d}_*_t{T}.json'))] for d in have}; rows = []
        for K in KS:
            k = f'g|cone|{K}|l2|0.01'; e2 = {d: diff(G, d, T, k, MEAN, 'last', 'ray count') for d in have}; a = lambda d, f: np.mean([x[f'cone|{K}|l2|0.01'][f] for x in act[d]])
            rows.append((K, *(x for d in have for x in (pm(level(G, d, T, k, 'last', 'ray count')), ci(e2[d]), f"{a(d, 'stored_rays'):.1f}", f"{a(d, 'predicted'):.2f}", f"{a(d, 'stored_rays')*200*768*4/1e6:.2f}")))); [level(G, d, T, k, 'avg5', 'ray count') for d in have]
            if T == 100 and K > 1: claim(f'Cone with {K} rays (lam 0.01) and class mean differ in last accuracy'+(' [exploratory setting]' if K == 2 else ''), e2)
        say(md(['K', *(x for d in have for x in (f'{NAME[d]} last', 'minus class mean', 'rays/class', 'active', 'MB'))], rows)); say(f'One class mean per class: {200*768*4/1e6:.2f} MB; shared metric: {768*768*4/1e6:.2f} MB (float32).\n')
        if pick:
            say('\n### CV-selected settings (training images only), last accuracy\n')
            say(md(['method', 'setting (kind, K, penalty, lam or tau)', 'CV mean (%)', *(x for d in have for x in (NAME[d], 'minus class mean'))], [(n, k.replace('|', ', ').replace('g, ', ''), f'{cv[k][0]:.2f}', *(x for d in have for x in (pm(level(G, d, T, k, 'last', 'cv selected')), '' if k == MEAN else ci(diff(G, d, T, k, MEAN, 'last', 'cv selected'))))) for n, k in pick.items()]))
            if T == 100: claim(f"CV-selected cone ({pick['cone, l2 or none']}) and class mean differ in last accuracy", {d: diff(G, d, T, pick['cone, l2 or none'], MEAN, 'last', 'claims') for d in have}); claim(f"CV-selected cone with K = 12 ({pick['cone, l2 or none (K = 12)']}) and class mean differ in last accuracy", {d: diff(G, d, T, pick['cone, l2 or none (K = 12)'], MEAN, 'last', 'claims') for d in have})
    C = load('classsize')
    if C['imagenetr']:
        say(f"\n## 4. Class-size interventions, ImageNet-R, 5 draws per seed (seeds {', '.join(map(str, C['imagenetr']))})\n"); rows = []; dr = lambda c: (0,) if c == 'full' else range(5)
        for c in ('full', 'max40', 'max20', 'max10', 'Asizes'):
            r = [c, pm(estimate({s: (np.mean([d.hits(f'{c}|{i}|mean') for i in dr(c)], 0), d.y) for s, d in C['imagenetr'].items()}))]
            for mem in ('cone12|0.01', 'cone12|1', 'cone2|0.01', 'nearest12'):
                e = gap(C, 'imagenetr', 100, lambda d: np.mean([d.hits(f'{c}|{i}|{mem}')-d.hits(f'{c}|{i}|mean') for i in dr(c)], 0), f'{c}: {mem} minus mean', 'last', 'class size'); r.append(ci(e))
                if mem == 'cone12|0.01': sd = np.mean([np.std([100*(d.hits(f'{c}|{i}|{mem}')-d.hits(f'{c}|{i}|mean')).mean() for i in dr(c)], ddof=1) for d in C['imagenetr'].values()]) if c != 'full' else 0; r.append(f'{sd:.2f}')
                if mem.startswith('cone12'): claim(f'ImageNet-R memories built from {c}: cone K = 12, lam {mem[7:]} minus class mean', {'imagenetr': e})
            rows.append(r)
        for mem in ('cone12|0.01', 'cone12|1'):
            f = lambda d: np.mean([(d.hits(f'Asizes|{i}|{mem}')-d.hits(f'Asizes|{i}|mean'))-(d.hits(f'full|0|{mem}')-d.hits('full|0|mean')) for i in range(5)], 0); claim(f"ImageNet-A class sizes change the cone-minus-mean gap on ImageNet-R, {mem.replace('|', ', lam ')}", {'imagenetr': gap(C, 'imagenetr', 100, f, f'Asizes minus full: {mem} gap', 'last', 'class size')})
        say(md(['images per class memory', 'class mean (%)', 'cone K 12, lam 0.01, minus mean', 'SD over draws', 'cone K 12, lam 1, minus mean', 'cone K 2, lam 0.01, minus mean (exploratory)', 'nearest of 12 minus mean'], rows))
    R = load('regular'); have = [d for d in DS if R[d]]
    if have:
        regs = [('none', '0')]+[(r, l) for r in ('l2', 'kl2', 'l1', 'l1sq') for l in ('0.01', '0.1', '1')]; say(f"\n## 6. Penalty and ray duplication, K = 12, last accuracy (seeds finished: {', '.join(f'{NAME[d]} {len(R[d])}' for d in have)})\n")
        def sub(d, name, n, mask): h = d.hits(name)[0]; return np.where(mask[d.y], h, np.nan)[None]
        def bias(d, cond, n, reg, masks, base):   # change on altered classes minus change on the others, averaged over draws
            return [(d.hits(f'{cond}|{i}|{reg}')[0]-d.hits(f'{base}|{reg}')[0], masks[i]) for i in range(n)]
        rows = []; REG = {}
        for r, l in regs:
            k = f'{r}|{l}'; row = [r, l]
            for d in have:
                ds = R[d]; chg = np.mean([(x.pred(f'dup-all|4|{k}') != x.pred(f'dup-all|1|{k}')).mean() for x in ds.values()])*100; e = gap(R, d, 100, lambda x: x.hits(f'dup-all|4|{k}')-x.hits(f'dup-all|1|{k}'), f'every ray x4, {k}', 'last', 'duplication')
                al = {}; ot = {}
                for cond, n, mk in (('dup-half', 3, lambda x: x.z['half']), ('uneven', 5, lambda x: x.z['few'] < 12)):
                    for nm, inv in (('altered', False), ('other', True)):
                        per = {}
                        for s, x in ds.items():
                            S = np.zeros(200); N = np.zeros(200)
                            for v, m in bias(x, cond, n, k, mk(x), 'dup-all|1'): m = ~m if inv else m; q = m[x.y]; S += np.bincount(x.y[q], v[q], 200); N += np.bincount(x.y[q], minlength=200)
                            per[s] = (S, N)
                        bt = np.mean([100*(W@S)/np.maximum(W@N, 1) for S, N in per.values()], 0); v = {s: float(100*S.sum()/N.sum()) for s, (S, N) in per.items()}; a = np.array(list(v.values())); sd = a.std(ddof=1) if len(a) > 1 else np.nan; q = student.ppf(.975, len(a)-1)*sd/len(a)**.5 if len(a) > 1 else np.nan
                        est = dict(mean=float(a.mean()), sd=float(sd), lo=float(np.percentile(bt, 2.5)), hi=float(np.percentile(bt, 97.5)), tlo=a.mean()-q, thi=a.mean()+q, seeds=v); REG[d, k, cond, nm] = note('duplication', d, 100, f'{cond}, {nm} classes, {k}', 'last', est, verdict(est))
                row += [pm(level(R, d, 100, f'dup-all|1|{k}', 'last', 'penalty')), f"{chg:.1f}", ci(e), ci(REG[d, k, 'dup-half', 'altered']), ci(REG[d, k, 'uneven', 'altered'])]
            rows.append(row)
        for d in have:
            i = 2+5*have.index(d); say(f'\n**{NAME[d]}**\n'); say(md(['penalty', 'lam', 'accuracy (%)', '% predictions changed, all rays x4', 'accuracy change, all rays x4', 'change on classes whose rays alone are x4', 'change on 47 classes cut to 2-11 rays'], [(*r[:2], *r[i:i+5]) for r in rows]))
        for k in ('none|0', 'l2|0.01', 'l2|1', 'kl2|1', 'l1|0.01', 'l1|1', 'l1sq|1'):
            claim(f'Repeating the rays of half the classes x4 changes accuracy on those classes, penalty {k}', {d: REG[d, k, 'dup-half', 'altered'] for d in have}); claim(f'Cutting 47 classes to 2-11 rays changes accuracy on those classes, penalty {k}', {d: REG[d, k, 'uneven', 'altered'] for d in have})
        for k in ('kl2|1', 'l1|0.01', 'l1|1', 'l1sq|1', 'none|0'): claim(f'Penalty {k} and the released l2|0.01 differ in last accuracy', {d: diff(R, d, 100, f'dup-all|1|{k}', 'dup-all|1|l2|0.01', 'last', 'penalty') for d in have})
    if os.path.exists(f'{IN}/latency.json'):
        L = json.load(open(f'{IN}/latency.json')); say(f"\n## 5b. Latency, ImageNet-R, 200 classes, {L['dtype']}, {L['gpu']}\n\nMilliseconds per query: every class distance / prediction only (with exact pruning where it applies).\n"); cols = [('cuda', 1024), ('cuda', 1), ('cpu', 1)]; key = {}
        for r in L['rows']: key.setdefault((r['memory'], r['kind'], r['reg'], r['lam'], r['vectors']), {})[r['device'], r['batch']] = f"{r['ms_per_query_all_distances']:.3g} / {r['ms_per_query_argmin']:.3g}"
        say(md(['memory', 'scoring', 'vectors', 'GPU, batch 1024', 'GPU, batch 1', 'CPU, batch 1'], [(k[0], f'{k[1]} {k[2]} {k[3]:g}', k[4], *(v.get(c, '') for c in cols)) for k, v in key.items()]))
    say('\n## 7. Claims under the fixed rule\n\nNOT SUPPORTED means the rule was not met. It is not evidence that there is no effect.\n')
    say(md(['claim', 'dataset', 'verdict', 'effect (points)'], [(c, d, v, e.replace(' **S**', '').replace(' ns', '').replace(' (incomplete)', '')) for c, r in CLAIMS for d, (v, e) in r.items()]))
    with open(f'{out}/tables.md', 'w') as f: f.write('\n'.join(txt))
    with open(f'{out}/all_effects_per_seed.csv', 'w', newline='') as f: w = csv.DictWriter(f, ROWS[0].keys()); w.writeheader(); w.writerows(ROWS)
    if cv:
        with open(f'{out}/cv_scores.csv', 'w', newline='') as f: w = csv.writer(f); w.writerow(['setting', 'mean', *DS]); w.writerows([(k, round(a, 3), *(round(b[d], 3) for d in DS)) for k, (a, b) in cv.items()])
    with open(f'{out}/cv_selected.json', 'w') as f: json.dump(pick, f, indent=1)
    print('written', out, 'rows', len(ROWS), 'claims', len(CLAIMS))


if __name__ == '__main__':
    main()
