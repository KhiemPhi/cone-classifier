"""Tables, per-seed CSV and rule-based verdicts for the frozen A2 arms (PROTOCOL.md sections 5 and 7). Reads OUT/results, writes
reports/tables/a2_*. Missing runs are listed, never filled in."""
import csv
import json
import os

import numpy as np
from scipy.stats import t as student

from experiments.a2.engine import OUT

RES = f'{OUT}/results'; DST = 'reports/tables'; DS = ('imageneta', 'imagenetr', 'cub200'); NAME = dict(imageneta='ImageNet-A', imagenetr='ImageNet-R', cub200='CUB-200'); SEEDS = (1993, 1994, 1995)
B = 2000; W = np.random.default_rng(0).multinomial(200, np.ones(200)/200, size=B).astype(float); MARGIN = .5; ROWS = []


def load(kind, ds, T=100):
    out = {}
    for s in SEEDS:
        f = f'{RES}/{kind}_{ds}_{s}_{T}.npz'
        if os.path.exists(f): z = np.load(f); out[s] = {k: z[k] for k in z.files}
    return out


def est(pairs, images=False):
    """pairs: {seed: (sessions x images values, NaN = not scored, y)}; sessions are averaged. Points. Two-sided class-bootstrap p."""
    per = {}; boot = np.zeros(B); ib = np.zeros(B); rng = np.random.default_rng(1)
    for s, (h, y) in pairs.items():
        h = np.atleast_2d(h); ok = ~np.isnan(h); S = np.stack([np.bincount(y, np.nan_to_num(r), 200) for r in h]); N = np.stack([np.bincount(y, o.astype(float), 200) for o in ok])
        per[s] = float(100*(S.sum(1)/N.sum(1)).mean()); boot += 100*((W@S.T)/np.maximum(W@N.T, 1)).mean(1)/len(pairs)
        if images: v = h[-1][ok[-1]]; ib += 100*np.array([v[rng.integers(len(v), size=len(v))].mean() for _ in range(B)])/len(pairs)
    v = np.array(list(per.values())); n = len(v); sd = float(v.std(ddof=1)) if n > 1 else np.nan; q = student.ppf(.975, n-1)*sd/n**.5 if n > 1 else np.nan; lo, hi = np.percentile(boot, [2.5, 97.5])
    p = min(1., 2*(min((boot <= 0).sum(), (boot >= 0).sum())+1)/(B+1)); e = dict(mean=float(v.mean()), sd=sd, lo=float(lo), hi=float(hi), tlo=float(v.mean()-q), thi=float(v.mean()+q), p=p, p_ni=float(((boot <= -MARGIN).sum()+1)/(B+1)), seeds=per)
    if images: e['ilo'], e['ihi'] = map(float, np.percentile(ib, [2.5, 97.5]))
    return e


def verdict(e):
    v = list(e['seeds'].values())
    if len(v) < 3: return 'incomplete'
    if min(v) > 0 and e['lo'] > 0: return 'higher'
    if max(v) < 0 and e['hi'] < 0: return 'lower'
    return 'inconclusive'


def ni(e): return 'incomplete' if len(e['seeds']) < 3 else 'non-inferior' if e['lo'] > -MARGIN else 'inferior' if e['hi'] < -MARGIN else 'inconclusive'


def note(table, ds, T, what, metric, e):
    ROWS.append(dict(table=table, dataset=ds, tasks=T, quantity=what, metric=metric, **{k: round(e[k], 4) for k in ('mean', 'sd', 'lo', 'hi', 'tlo', 'thi', 'p')}, image_lo=round(e.get('ilo', np.nan), 4), image_hi=round(e.get('ihi', np.nan), 4), **{f'seed_{s}': round(e['seeds'][s], 4) if s in e['seeds'] else '' for s in SEEDS}, verdict=verdict(e), non_inferiority=ni(e))); return e


def hits(z, arm, metric):
    p = z[f'pred|{arm}']; y = z['y']; h = np.where(p < 0, np.nan, p == y); h = h[-1:] if metric != 'avg' else h
    if metric == 'small': small = np.argsort(z['n'], kind='stable')[:67]; h = np.where(np.isin(y, small), h, np.nan)
    if metric == 'rare': h = np.where(z['rare'], h, np.nan)
    if metric == 'macro': c = np.bincount(y, minlength=200); h = h*(len(y)/200/c[y])
    return h


def md(head, rows): return '\n'.join(['| '+' | '.join(head)+' |', '|'+'---|'*len(head), *('| '+' | '.join(map(str, r))+' |' for r in rows)])+'\n'
ci = lambda e: f"{e['mean']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}]"+{'higher': ' **+**', 'lower': ' **−**', 'inconclusive': '', 'incomplete': ' (incomplete)'}[verdict(e)]
pm = lambda e: f"{e['mean']:.2f} ± {e['sd']:.2f}"


def stored(z, mem): return float(np.ones(200).mean() if mem[0] == 'mean' else z[f'K|{json.dumps(mem)}'].mean())


def main():
    os.makedirs(DST, exist_ok=True); D = {(T, d): load('main', d, T) for T in (100, 50) for d in DS}; out = []; have = [z for r in D.values() for z in r.values()]
    if not have: print('no results yet'); return
    A = json.loads(str(have[0]['spec'])); best = str(have[0]['best']); hashes = {str(z['config_hash']) for z in have}; assert len(hashes) == 1, hashes
    out.append(f'Config hash {hashes.pop()}; best adaptive arm by CV: `{best}`. Runs present: '+', '.join(f'{NAME[d]} {T} tasks {len(D[T, d])}/3' for T, d in D)+'\n')
    REF = '5 reference'; MEAN = '1 class mean'
    for T in (100, 50):
        ds = [d for d in DS if D[T, d]]
        if not ds: continue
        for metric, title in (('last', 'Last accuracy'), ('avg', 'Average over five sessions'), ('macro', 'Macro class accuracy, last'), ('small', 'Smallest third of classes, last'), ('rare', 'Rare-mode images, last')):
            rows = []
            for a, (mem, sc) in A.items(): rows.append([a, f'`{mem}` `{sc}`', *(f'{np.mean([stored(z, mem) for z in D[T, d].values()]):.2f}' for d in ds), *(pm(note('level', d, T, a, metric, est({s: (hits(z, a, metric), z['y']) for s, z in D[T, d].items()}))) for d in ds)])
            out.append(f'## {title}, {T} tasks (mean ± SD over seeds)\n\n'+md(['arm', 'setting', *(f'vectors/class {NAME[d]}' for d in ds), *(NAME[d] for d in ds)], rows))
        pairs = [(a, REF) for a in A if a != REF]+[(a, MEAN) for a in A if a not in (MEAN, REF)]+[(best, '11 soft matched'), (best, '12 subspace matched')]+[(f'D{b} {r}', f'U{b} {r}') for r in ('l2', 'ew') for b in (2, 4, 6)]+[('7 ew K12', '6 kl2 K12'), ('10 B ew', '8 B l2'), ('10 C ew', '9 C l2'), ('4 SoftHull K2 l2', '3 soft K2')]
        for metric in ('last', 'avg', 'small', 'rare'):
            rows = [[a, b, *(ci(note('contrast', d, T, f'{a} minus {b}', metric, est({s: (hits(z, a, metric)-hits(z, b, metric), z['y']) for s, z in D[T, d].items()}, images=metric == 'last'))) for d in ds)] for a, b in dict.fromkeys(pairs)]
            out.append(f'## Paired differences, {metric}, {T} tasks (points, 95 % class-cluster interval; **+**/**−** = claim rule met, uncorrected)\n\n'+md(['arm', 'minus', *(NAME[d] for d in ds)], rows))
    # scarcity
    Sc = load('scarcity', 'imagenetr'); P7 = None
    if Sc:
        z0 = next(iter(Sc.values())); sa = json.loads(str(z0['spec'])); conds = dict.fromkeys(k.split('|')[2] for k in z0 if k.startswith('pred|')); acc = lambda z, a, c: np.mean([z[k] == z['y'] for k in z if k.startswith(f'pred|{a}|{c}|')], 0); rows = []
        for a in sa: rows.append([a, *(pm(note('scarcity', 'imagenetr', 100, a, c, est({s: (acc(z, a, c), z['y']) for s, z in Sc.items()}))) for c in conds)])
        out.append('## Scarcity intervention, ImageNet-R, last accuracy (draws averaged within a seed)\n\n'+md(['arm', *conds], rows)); rows = []
        for a in sa:
            for b in (MEAN, REF):
                if a == b or (a, b) == (MEAN, REF): continue
                r = [a, b]
                for c in conds:
                    e = note('scarcity contrast', 'imagenetr', 100, f'{a} minus {b}', c, est({s: (acc(z, a, c)-acc(z, b, c), z['y']) for s, z in Sc.items()})); r.append(ci(e)); P7 = e if (a, b, c) == (best, MEAN, 'Asizes') else P7
                rows.append(r)
        out.append('Paired differences\n\n'+md(['arm', 'minus', *conds], rows)); rows = []
        for a, (mem, _) in sa.items(): rows.append([a, *('1.00' if mem[0] == 'mean' else f"{np.mean([z[k].mean() for z in Sc.values() for k in z if k.startswith('K|'+json.dumps(mem)+'|'+c+'|')]):.2f}" for c in conds)])
        out.append('Stored vectors per class\n\n'+md(['arm', *conds], rows)); rare = {s: D[100, 'imagenetr'][s]['rare'] for s in Sc if s in D[100, 'imagenetr']}
        if len(rare) == len(Sc):
            rows = [[a, *(ci(note('scarcity rare', 'imagenetr', 100, f'{a} minus {REF}', c, est({s: (np.where(rare[s], acc(z, a, c)-acc(z, REF, c), np.nan), z['y']) for s, z in Sc.items()}))) for c in conds)] for a in sa if a != REF]; out.append('Rare-mode images, arm minus reference\n\n'+md(['arm', *conds], rows))
    # primary family
    fam = []; R = D[100, 'imageneta']
    for d in DS:
        z3 = D[100, d]; c = lambda a, b: est({s: (hits(z, a, 'last')-hits(z, b, 'last'), z['y']) for s, z in z3.items()})
        if not z3: continue
        e = c('7 ew K12', REF); fam.append((f'P1 ew vs reference, non-inferiority, {NAME[d]}', e, e['p_ni'], ni(e)))
        for i, b in ((2, REF), (3, MEAN), (4, '11 soft matched'), (5, '12 subspace matched')): e = c(best, b); fam.append((f'P{i} best adaptive vs {b}, {NAME[d]}', e, e['p'], verdict(e)))
        e = est({s: (((z['dup|l2 selected'] == z['y'])*1.-(z['base|l2 selected'] == z['y'])), z['y']) for s, z in z3.items()}); w = max(int((z['dup|7 ew K12'] != z['pred|7 ew K12'][-1]).sum()) for z in z3.values()); fam.append((f'P6 effect of copying rays under l2 at the selected lam, {NAME[d]} (ew: {w} predictions changed)', e, e['p'], verdict(e)))
    if P7: fam.append(('P7 ImageNet-R at ImageNet-A sizes, best adaptive vs class mean', P7, P7['p'], verdict(P7)))
    order = np.argsort([f[2] for f in fam]); adj = np.empty(len(fam)); run = 0.
    for i, j in enumerate(order): run = max(run, min(1., fam[j][2]*(len(fam)-i))); adj[j] = run
    good = lambda v: v in ('higher', 'lower', 'non-inferior')
    rows = [[n, f"{e['mean']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}]", ' / '.join(f'{v:+.2f}' for v in e['seeds'].values()), f'{p:.4f}', f'{q:.4f}', (v if q < .05 else f'{v}, not after Holm') if good(v) else v] for (n, e, p, v), q in zip(fam, adj)]
    out.insert(1, '## Primary family (Holm over all rows shown)\n\n'+md(['contrast', 'difference', 'per seed', 'p', 'Holm p', 'verdict'], rows))
    with open(f'{DST}/a2_primary.json', 'w') as f: json.dump([dict(name=n, **e, p_used=p, p_holm=float(q), verdict=v) for (n, e, p, v), q in zip(fam, adj)], f, indent=1)
    # oracle
    rows = []
    for d in DS:
        O = load('oracle', d)
        for a in (json.loads(str(next(iter(O.values()))['spec'])) if O else {}):
            g = {}
            for x, y_ in (('oracle', 'static'), ('oracle', 'transported'), ('transported', 'static')): g[x, y_] = note('oracle', d, 100, f'{a}: {x} minus {y_}', 'last', est({s: ((z[f'pred|{a}|{x}'][-1] == z['y'])*1.-(z[f'pred|{a}|{y_}'][-1] == z['y']), z['y']) for s, z in O.items()}))
            num = np.zeros(B); den = np.zeros(B)
            for z in O.values():
                h = {x: np.bincount(z['y'], z[f'pred|{a}|{x}'][-1] == z['y'], 200) for x in ('static', 'transported', 'oracle')}; n = W@np.bincount(z['y'], minlength=200); num += W@(h['transported']-h['static'])/n; den += W@(h['oracle']-h['static'])/n
            f = g['transported', 'static']['mean']/g['oracle', 'static']['mean'] if g['oracle', 'static']['lo'] > 0 else None; q = np.percentile(num/den, [2.5, 97.5]) if f is not None else None
            rows.append([NAME[d], len(O), a, *(ci(v) for v in g.values()), f'{100*f:.0f} % [{100*q[0]:.0f}, {100*q[1]:.0f}]' if f is not None else 'undefined'])
    if rows: out.append('## Transport and oracle, last accuracy, 100 tasks\n\n'+md(['dataset', 'seeds', 'arm', 'oracle − static', 'oracle − transported', 'transported − static', 'recovered'], rows))
    # diagnostics
    rows = []
    for d in DS:
        for a in [k.split('|')[1] for k in (next(iter(D[100, d].values())) if D[100, d] else {}) if k.startswith('margin|')]:
            zs = D[100, d].values(); freq = [np.bincount(z[f'pred|{a}'][-1], minlength=200)/np.bincount(z['y'], minlength=200) for z in zs]
            rows.append([NAME[d], a, f"{np.mean([np.nanmedian(z['margin|'+a]) for z in zs]):.4f}", f"{np.mean([z['active|'+a].mean() for z in zs]):.2f}", f'{np.mean([f.std() for f in freq]):.3f}', f"{np.mean([np.corrcoef(f, np.log(z['n']))[0, 1] for f, z in zip(freq, zs)]):+.2f}"])
    out.append('## Diagnostics, last session, 100 tasks\n\n'+md(['dataset', 'arm', 'median margin', 'active rays of the predicted class', 'SD over classes of predicted / true count', 'its correlation with log class size'], rows))
    open(f'{DST}/a2_tables.md', 'w').write('# Phase A2 tables (generated by experiments/a2/report.py)\n\n'+'\n'.join(out))
    with open(f'{DST}/a2_effects_per_seed.csv', 'w', newline='') as f: w = csv.DictWriter(f, ROWS[0].keys()); w.writeheader(); w.writerows(ROWS)
    print('written', len(ROWS), 'rows')


if __name__ == '__main__':
    main()
