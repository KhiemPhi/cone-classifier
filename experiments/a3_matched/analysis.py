"""Tables, hypothesis cells and machine-readable results of Phase A3 (PROTOCOL.md). Reads saved predictions and compute.py output; runs on the CPU."""
import csv
import json
import os

import numpy as np
from scipy.stats import spearmanr, t as student

from experiments.a3_matched.select import KS, LOGS, OUT

HERE = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(HERE, '..', '..', 'reports', 'tables'); FS = json.load(open(f'{HERE}/frozen_settings.json')); SET = {k: tuple(v) for k, v in FS['settings'].items()}
DS = ('imageneta', 'imagenetr', 'cub200'); NAME = dict(imageneta='ImageNet-A', imagenetr='ImageNet-R', cub200='CUB-200'); SEEDS = (1993, 1994, 1995); B = 2000
RULES = ('mean', 'nearest', 'soft', 'subspace', 'affine', 'convex', 'original', 'ew', 'uniform'); HULL = ('original', 'ew')
LAB = dict(mean='class mean', nearest='nearest ray', soft='soft multi-prototype', subspace='linear subspace', affine='affine hull', convex='convex hull', original='original SoftHull', ew='evidence-weighted SoftHull', uniform='SoftHull, tuned uniform penalty')
WC = np.random.default_rng(0).multinomial(200, np.ones(200)/200, size=B).astype(np.float32); WI = {}; ROWS = []


def wi(n):
    if n not in WI: WI[n] = np.random.default_rng(1).multinomial(n, np.ones(n)/n, size=B).astype(np.float32)
    return WI[n]


class Est:
    """Seed-averaged mean (times scale) of per-image values, NaN = not in the group. Classes, or images, are resampled jointly over seeds."""
    def __init__(self, vals, y, scale=100., images=True):
        self.seeds = {}; self.n = {}; bc = np.zeros(B); bi = np.zeros(B)
        for s, v in vals.items():
            ok = ~np.isnan(v); x = np.nan_to_num(v); self.seeds[s] = scale*x.sum()/max(ok.sum(), 1); self.n[s] = int(ok.sum())
            bc += scale*(WC@np.bincount(y, x, 200))/np.maximum(WC@np.bincount(y, ok, 200), 1)/len(vals)
            if images: bi += scale*(wi(len(y))@x.astype(np.float32))/np.maximum(wi(len(y))@ok.astype(np.float32), 1)/len(vals)
        self.b, self.bi = bc, bi; self.done()
    def done(self):
        v = np.array(list(self.seeds.values())); n = len(v); self.mean = v.mean(); self.sd = v.std(ddof=1) if n > 1 else np.nan; q = student.ppf(.975, n-1)*self.sd/n**.5 if n > 1 else np.nan; self.tlo, self.thi = self.mean-q, self.mean+q
        self.lo, self.hi = np.percentile(self.b, [2.5, 97.5]); self.ilo, self.ihi = np.percentile(self.bi, [2.5, 97.5]); self.p = min(1., 2*(min((self.b <= 0).sum(), (self.b >= 0).sum())+1)/(B+1)); return self
    def __sub__(self, o):
        r = Est.__new__(Est); r.seeds = {s: self.seeds[s]-o.seeds[s] for s in self.seeds}; r.n = self.n; r.b = self.b-o.b; r.bi = self.bi-o.bi; return r.done()
    def sign(self):
        v = list(self.seeds.values()); return 1 if min(v) > 0 and self.lo > 0 else -1 if max(v) < 0 and self.hi < 0 else 0
    def row(self): return {**{k: round(float(getattr(self, k)), 4) for k in ('mean', 'sd', 'tlo', 'thi', 'lo', 'hi', 'ilo', 'ihi', 'p')}, **{f'seed_{s}': round(float(v), 4) for s, v in self.seeds.items()}, 'n': int(np.mean(list(self.n.values())))}
    def ci(self): return f'{self.mean:+.2f} [{self.lo:+.2f}, {self.hi:+.2f}]'+{1: ' **+**', -1: ' **−**', 0: ''}[self.sign()]


def pool(es):
    """Equal-weight average over datasets (independent class resampling per dataset: each dataset's draws are permuted)."""
    r = Est.__new__(Est); r.seeds = {s: np.mean([e.seeds[s] for e in es]) for s in es[0].seeds}; r.n = {s: sum(e.n[s] for e in es) for s in es[0].seeds}
    r.b = np.mean([e.b[np.random.default_rng(i).permutation(B)] for i, e in enumerate(es)], 0); r.bi = np.mean([e.bi[np.random.default_rng(i).permutation(B)] for i, e in enumerate(es)], 0); return r.done()


def note(table, e, **k): ROWS.append(dict(table=table, **k, **e.row())); return e
def md(head, rows): return '\n'.join(['| '+' | '.join(head)+' |', '|'+'---|'*len(head), *('| '+' | '.join(map(str, r))+' |' for r in rows)])+'\n'


class Data:
    def __init__(self, T):
        self.T = T; self.S = {}; self.Q = {}
        for d in DS:
            for s in SEEDS:
                a = np.load(f'{LOGS}/phaseA1/attribution/geometry_{d}_{s}_t{T}.npz'); b = np.load(f'{LOGS}/phaseA2/results/main_{d}_{s}_{T}.npz'); P = {'mean': a['mean|vec-tr|met-tr']}
                for K in KS:
                    for m in RULES[1:]:
                        reg, v = SET[f'{m}|{K}']; P[f'{m}|{K}'] = b['pred|U2 ew' if K == 2 else 'pred|7 ew K12'] if m == 'ew' else a[f"g|{'cone' if m in ('original', 'uniform') else m}|{K}|{reg}|{v:g}"]
                    P[f'subspace0.01|{K}'] = a[f'g|subspace|{K}|l2|0.01']
                self.S[d, s] = dict(P=P, y=a['y'], n=b['n']); f = f'{OUT}/q_{d}_{s}_{T}.npz'
                if os.path.exists(f):
                    z = np.load(f); self.Q[d, s] = {k: z[k] for k in z.files}
        self.full = len(self.Q) == 9
    def y(self, d): return self.S[d, 1993]['y']
    def n(self, d): return self.S[d, 1993]['n']
    def key(self, m, K): return m if m == 'mean' else f'{m}|{K}'
    def hit(self, d, s, m, K, i=-1): p = self.S[d, s]['P'][self.key(m, K)][i]; return np.where(p < 0, np.nan, p == self.S[d, s]['y'])
    def last(self, d, m, K, mask=None, **k): return Est({s: self.hit(d, s, m, K) if mask is None else np.where(mask[s], self.hit(d, s, m, K), np.nan) for s in SEEDS}, self.y(d), **k)
    def diff(self, d, a, b, K, mask=None, **k):
        v = {s: self.hit(d, s, a, K)-self.hit(d, s, b, K) for s in SEEDS}; return Est(v if mask is None else {s: np.where(mask[s], x, np.nan) for s, x in v.items()}, self.y(d), **k)
    def gain(self, d, s, K): q = self.Q[d, s]; g = q[f'ray|{K}']-q[f'cone|{K}']; return np.where(g < 1e-12, 0., g)
    def rival_gain(self, d, s, K): q = self.Q[d, s]; return q[f'ray_rival|{K}']-q[f'cone_rival|{K}']
    def bins(self, d, K):
        e = np.load(f'{OUT}/edges_{d}.npz')[f'edges|{K}']; e = np.unique(np.where(e < 1e-12, 0., e)); return {s: np.searchsorted(e, self.gain(d, s, K), side='left') for s in SEEDS}, len(e)+1
    def size(self, d):
        n = self.n(d); e = np.quantile(n, [1/3, 2/3]); return np.searchsorted(e, n, side='left')[self.y(d)], e


def other_metrics(D, d, m, K):
    avg = {}; mac = {}; fg = {}
    for s in SEEDS:
        z = D.S[d, s]; h = np.stack([D.hit(d, s, m, K, i) for i in range(5)]); avg[s] = 100*np.nanmean(h, 1).mean(); pc = np.stack([np.bincount(z['y'], np.nan_to_num(r), 200)/np.bincount(z['y'], minlength=200) for r in h]); seen = np.stack([np.bincount(z['y'], ~np.isnan(r), 200) > 0 for r in h])
        mac[s] = 100*pc[-1].mean(); old = seen[-2]; fg[s] = 100*(np.where(seen[:-1], pc[:-1], -1).max(0)-pc[-1])[old].mean()
    return avg, mac, fg


def groups(co):
    """PROTOCOL.md section 2: 0 zero, 1 single, 2 two, 3 distributed; with K_eff and largest share (NaN for zero solutions)."""
    co = np.where(co > 1e-6, co, 0.).astype(float); t = co.sum(1); p = co/np.where(t > 0, t, 1)[:, None]; top = p.max(1); g = np.where(t <= 0, 0, np.where(top >= .9, 1, np.where((p >= .1).sum(1) == 2, 2, 3)))
    with np.errstate(divide='ignore'): ke = np.where(t > 0, 1/np.where(t > 0, (p**2).sum(1), 1), np.nan)
    return g, ke, np.where(t > 0, top, np.nan), (co > 0).sum(1)


def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); r = 0.
    for i, j in enumerate(o): r = max(r, min(1., ps[j]*(len(ps)-i))); adj[j] = r
    return adj


def verdict(sg):
    a, b = sg.count(1), sg.count(-1)
    if a >= 8 and b == 0: return 'Supported'
    if b >= 4 and b > a: return 'Contradicted'
    return 'Partially supported' if a >= 1 and a > b else 'Inconclusive'


def hypotheses(D, out):
    res = {}
    def fam(h, title, cells):
        raw = [c[2] for c in cells]; adj = holm([c[3] for c in cells]); sg = [r if q < .05 else 0 for r, q in zip(raw, adj)]; res[h] = dict(verdict=verdict(sg), positive=sg.count(1), negative=sg.count(-1)); rows = []
        for (nm, es, r, p), q, g in zip(cells, adj, sg):
            note(h, es[0], tasks=D.T, dataset=nm[0], K=nm[1], what=nm[2]); rows.append([NAME[nm[0]], nm[1], LAB[nm[2]], *(f'{e.mean:+.2f} [{e.lo:+.2f}, {e.hi:+.2f}]' for e in es), ' / '.join(f'{v:+.2f}' for v in es[0].seeds.values()), f'[{es[0].tlo:+.2f}, {es[0].thi:+.2f}]', f'{p:.4f}', f'{q:.4f}', {1: 'positive', -1: 'negative', 0: '-'}[g]])
        extra = ['difference (class interval)'] if len(cells[0][1]) == 1 else ['top gain bin', 'top minus bottom bin']
        out.append(f"### {h}: {title}, {D.T} tasks: **{res[h]['verdict']}** ({sg.count(1)} positive, {sg.count(-1)} negative of 12)\n\n"+md(['dataset', 'rays', 'SoftHull rule', *extra, 'per seed (first difference)', 't interval over seeds', 'p', 'Holm p', 'cell'], rows))
    one = lambda nm, e: (nm, [e], e.sign(), e.p); it = [(d, K, h) for K in KS for d in DS for h in HULL]
    fam('H1', 'SoftHull minus nearest ray', [one(c, D.diff(c[0], c[2], 'nearest', c[1])) for c in it])
    if D.full:
        cells = []
        for d, K, h in it:
            b, nb = D.bins(d, K); top = D.diff(d, h, 'soft', K, {s: b[s] == nb-1 for s in SEEDS}); bot = D.diff(d, h, 'soft', K, {s: b[s] == 0 for s in SEEDS}); tr = top-bot; neg = top.sign() == -1; pos = top.sign() == 1 and tr.sign() == 1; cells.append(((d, K, h), [top, tr], 1 if pos else -1 if neg else 0, top.p if top.mean < 0 else max(top.p, tr.p)))
        fam('H2', 'SoftHull minus tuned soft multi-prototype where composition helps reconstruction most', cells)
    fam('H3', 'SoftHull minus linear subspace (original: same penalty; evidence-weighted: tuned subspace)', [one(c, D.diff(c[0], c[2], 'subspace0.01' if c[2] == 'original' else 'subspace', c[1])) for c in it]); cells = []
    for d, K, h in it: z, _ = D.size(d); e = D.diff(d, h, 'soft', K, {s: z == 2 for s in SEEDS})-D.diff(d, h, 'soft', K, {s: z == 0 for s in SEEDS}); cells.append(one((d, K, h), e))
    fam('H4', 'advantage over the tuned soft multi-prototype, large minus small classes', cells); return res


def main_tables(D, out):
    T = D.T
    for metric in ('last', 'average of five sessions', 'class-balanced', 'forgetting'):
        rows = []
        for d in DS:
            for K in KS:
                r = [NAME[d], K]
                for m in RULES:
                    if metric == 'last': e = note('level last', D.last(d, m, K), tasks=T, dataset=d, K=K, what=m); r.append(f'{e.mean:.2f} ± {e.sd:.2f}'); continue
                    x = np.array(list(other_metrics(D, d, m, K)[('average of five sessions', 'class-balanced', 'forgetting').index(metric)].values())); r.append(f'{x.mean():.2f} ± {x.std(ddof=1):.2f}'); ROWS.append(dict(table=f'level {metric}', tasks=T, dataset=d, K=K, what=m, mean=round(x.mean(), 4), sd=round(x.std(ddof=1), 4), **{f'seed_{s}': round(v, 4) for s, v in zip(SEEDS, x)}))
                rows.append(r)
        out.append(f'## {metric.capitalize()}{"" if metric == "forgetting" else " accuracy"}, {T} tasks (%, mean ± SD over 3 seeds)\n\n'+md(['dataset', 'rays', *(LAB[m] for m in RULES)], rows))
    for h in HULL:
        rows = []
        for d in DS:
            for K in KS:
                r = [NAME[d], K]
                for m in ('mean', 'nearest', 'soft', 'subspace', 'affine', 'convex', 'uniform'): e = note('contrast last', D.diff(d, h, m, K), tasks=T, dataset=d, K=K, what=f'{h} minus {m}'); r.append(e.ci()+f' (images [{e.ilo:+.2f}, {e.ihi:+.2f}], seeds [{e.tlo:+.2f}, {e.thi:+.2f}])')
                rows.append(r)
        out.append(f'## {LAB[h].capitalize()} minus each rule, last accuracy, {T} tasks\n\nPoints. First bracket: classes resampled. **+**/**−**: all seeds agree and that bracket excludes 0 (uncorrected).\n\n'+md(['dataset', 'rays', *(LAB[m] for m in ('mean', 'nearest', 'soft', 'subspace', 'affine', 'convex', 'uniform'))], rows))


def composition(D, out, J):
    T = D.T; rows = []; R2 = []; cg = []; dis = []; sz = []; fx = []
    for d in DS:
        y = D.y(d); n = D.n(d); z, ze = D.size(d)
        for K in KS:
            b, nb = D.bins(d, K); G = {s: D.gain(d, s, K) for s in SEEDS}; GR = {s: D.rival_gain(d, s, K) for s in SEEDS}; kc = D.Q[d, 1993][f'K|{K}']
            for i in range(nb):
                mk = {s: b[s] == i for s in SEEDS}; acc = {m: D.last(d, m, K, mk, images=False) for m in ('mean', 'nearest', 'soft', 'subspace', *HULL)}; df = {(h, m): note('bin contrast', D.diff(d, h, m, K, mk), tasks=T, dataset=d, K=K, bin=i+1, bins=nb, what=f'{h} minus {m}') for h in HULL for m in ('nearest', 'soft', 'subspace')}
                for m, e in acc.items(): note('bin level', e, tasks=T, dataset=d, K=K, bin=i+1, bins=nb, what=m)
                al = np.concatenate([G[s][mk[s]] for s in SEEDS]); ag = np.concatenate([GR[s][mk[s]] for s in SEEDS]); cl = np.concatenate([y[mk[s]] for s in SEEDS])
                rows.append([NAME[d], K, f'{i+1}/{nb}', int(np.mean([mk[s].sum() for s in SEEDS])), int(np.mean([len(np.unique(y[mk[s]])) for s in SEEDS])), f'{np.median(n[cl]):.0f}', f'{kc[cl].mean():.1f}', f'{al.mean():.4f}', f'{ag.mean():.4f}', f'{100*(al > ag).mean():.0f}', *(f'{e.mean:.1f}' for e in acc.values())])
                R2.append([NAME[d], K, f'{i+1}/{nb}', *(e.ci() for e in df.values())])
                J.setdefault('bins', []).append(dict(T=T, d=d, K=K, bin=i+1, nb=nb, gain=float(al.mean()), rival=float(ag.mean())))
            # coefficients of the predicted class
            for h in HULL:
                gr = {s: groups(D.Q[d, s][f'coef|{h}|{K}']) for s in SEEDS}; note('mean K_eff', Est({s: gr[s][1] for s in SEEDS}, y, 1.), tasks=T, dataset=d, K=K, what=h)
                for g, nm in enumerate(('zero', 'single', 'two', 'distributed')):
                    mk = {s: gr[s][0] == g for s in SEEDS}; c = np.mean([m.mean() for m in mk.values()])
                    if c == 0: continue
                    ok = min(m.sum() for m in mk.values()) > 0; A = lambda q, i: np.nanmean(np.concatenate([q[s][i][mk[s]] for s in SEEDS]))
                    cg.append([NAME[d], K, LAB[h], nm, f'{100*c:.1f}', f'{A(gr, 3):.2f}', f'{A(gr, 1):.2f}' if g else '-', f'{A(gr, 2):.2f}' if g else '-', *(f'{D.last(d, m, K, mk, images=False).mean:.1f}' for m in (h, 'nearest', 'soft', 'subspace')), *((note('coefficient group contrast', D.diff(d, h, m, K, mk), tasks=T, dataset=d, K=K, what=f'{h} minus {m}', group=nm).ci() if ok and c > .005 else 'too few') for m in ('soft', 'subspace'))])
                # disagreements
                for m in ('soft', 'subspace'):
                    for win, (a, c_) in (('SoftHull only', (h, m)), (f'{m} only', (m, h))):
                        mk = {s: (D.hit(d, s, a, K) == 1) & (D.hit(d, s, c_, K) == 0) for s in SEEDS}; md_ = lambda f: float(np.nanmedian(np.concatenate([f(s)[mk[s]] for s in SEEDS]))); q = lambda s, k: D.Q[d, s][k]
                        mar = lambda s, r: (lambda v: v/v.std())(q(s, f'rival|{r}|{K}')-q(s, f'own|{r}|{K}')); gi = {s: groups(D.Q[d, s][f'coef|{K}'])[3] for s in SEEDS}
                        dis.append([NAME[d], K, LAB[h], LAB[m], win, f'{np.mean([v.sum() for v in mk.values()]):.0f}', f'{md_(lambda s: G[s]):.4f}', f'{md_(lambda s: GR[s]):.4f}', f'{md_(lambda s: G[s]-GR[s]):+.4f}', f'{np.mean(np.concatenate([gi[s][mk[s]] for s in SEEDS])):.2f}', f'{md_(lambda s: n[y]):.0f}', f'{md_(lambda s: q(s, f"ray|{K}")):.3f}', f'{md_(lambda s: q(s, f"cone|{K}")):.3f}', f'{md_(lambda s: mar(s, h)):+.2f}', f'{md_(lambda s: mar(s, m)):+.2f}'])
            # class size and fixed ray count
            for h in HULL:
                r = [NAME[d], K, LAB[h]]
                for m in ('nearest', 'soft', 'subspace'):
                    for i in range(3): r.append(note('size contrast', D.diff(d, h, m, K, {s: z == i for s in SEEDS}), tasks=T, dataset=d, K=K, size=i, what=f'{h} minus {m}').ci())
                sz.append(r); r = [NAME[d], K, LAB[h]]
                for i in range(3):
                    hi = {s: (z == i) & (b[s] == nb-1) for s in SEEDS}; lo = {s: (z == i) & (b[s] == 0) for s in SEEDS}; ok = min(min(v.sum() for v in q.values()) for q in (hi, lo)) >= 10
                    r += [note('size x bin', D.diff(d, h, 'soft', K, q), tasks=T, dataset=d, K=K, size=i, bin=nm, what=f'{h} minus soft').ci()+f' n={np.mean([v.sum() for v in q.values()]):.0f}' if ok else 'fewer than 10 images' for nm, q in (('top', hi), ('bottom', lo))]
                fx.append(r)
            full = kc == K; ROWS_ = [note('fixed ray count', D.diff(d, h, m, K, {s: full[y] for s in SEEDS}), tasks=T, dataset=d, K=K, what=f'{h} minus {m}') for h in HULL for m in ('nearest', 'soft', 'subspace')]
            J.setdefault('fixed', []).append([NAME[d], K, T, int(full.sum()), *(e.ci() for e in ROWS_)])
            for h in HULL:
                pc = np.mean([np.bincount(y, D.hit(d, s, h, K)-D.hit(d, s, 'soft', K), 200)/np.bincount(y, minlength=200) for s in SEEDS], 0); mg = np.mean([np.bincount(y, G[s], 200)/np.bincount(y, minlength=200) for s in SEEDS], 0)
                a, p = spearmanr(pc, n); c, p2 = spearmanr(pc, mg); e, p3 = spearmanr(mg, n); J.setdefault('perclass', []).append([NAME[d], K, T, LAB[h], f'{100*pc.mean():+.2f}', f'{(pc > 0).sum()} / {(pc == 0).sum()} / {(pc < 0).sum()}', f'{a:+.2f} ({p:.3f})', f'{c:+.2f} ({p2:.3f})', f'{e:+.2f} ({p3:.3f})'])
    out.append(f'## Composition-gain bins, {T} tasks\n\nBin edges come from held-out training images. Means over seeds; G and rival G are mean squared-distance reductions; "G > rival" is the share of images (%). Accuracy in %.\n\n'+md(['dataset', 'rays', 'bin', 'images', 'classes', 'median class size', 'mean rays', 'G', 'rival G', 'G > rival', *(LAB[m] for m in ('mean', 'nearest', 'soft', 'subspace', *HULL))], rows))
    out.append(f'### Paired differences by bin, {T} tasks (points, class interval)\n\n'+md(['dataset', 'rays', 'bin', *(f'{"original" if h == "original" else "evidence"} − {m}' for h in HULL for m in ('nearest', 'soft', 'subspace'))], R2))
    out.append(f'## Active generators of the predicted class, {T} tasks\n\nShare of images in %, then means; accuracy in %, differences in points.\n\n'+md(['dataset', 'rays', 'SoftHull rule', 'group', 'share', 'active', 'K_eff', 'largest share', 'SoftHull', 'nearest', 'soft', 'subspace', 'SoftHull − soft', 'SoftHull − subspace'], cg))
    out.append(f'## Disagreements, {T} tasks (medians; margins divided by the method\'s own SD)\n\n'+md(['dataset', 'rays', 'SoftHull rule', 'competitor', 'correct', 'images per seed', 'G', 'rival G', 'G − rival G', 'active rays (true class, mean)', 'class size', 'ray distance²', 'cone distance²', 'SoftHull margin', 'competitor margin'], dis))
    out.append(f'## Class size, {T} tasks (terciles small / medium / large)\n\n'+md(['dataset', 'rays', 'SoftHull rule', *(f'− {m}, {s}' for m in ('nearest', 'soft', 'subspace') for s in ('small', 'medium', 'large'))], sz))
    out.append(f'### SoftHull minus soft multi-prototype, top and bottom gain bin within class-size terciles, {T} tasks\n\n'+md(['dataset', 'rays', 'SoftHull rule', *(f'{s}, {b} bin' for s in ('small', 'medium', 'large') for b in ('top', 'bottom'))], fx))
    out.append(f'### Classes with exactly the nominal ray count, {T} tasks\n\n'+md(['dataset', 'rays', 'tasks', 'classes', *(f'{"original" if h == "original" else "evidence"} − {m}' for h in HULL for m in ('nearest', 'soft', 'subspace'))], [r for r in J['fixed'] if r[2] == T]))
    out.append(f'### Per-class differences SoftHull minus soft multi-prototype, {T} tasks\n\nSpearman correlations over 200 classes, p in brackets (uncorrected).\n\n'+md(['dataset', 'rays', 'tasks', 'SoftHull rule', 'mean', 'classes better / equal / worse', 'with class size', 'with mean G', 'G with class size'], [r for r in J['perclass'] if r[2] == T]))


def scarcity(out):
    """Existing A2 intervention: SoftHull (2 rays, l2 0.1) minus soft (2 rays, tau 0.1), same rays, ImageNet-R memories rebuilt from fewer images."""
    z = {s: np.load(f'{LOGS}/phaseA2/results/scarcity_imagenetr_{s}_100.npz') for s in SEEDS}; y = z[1993]['y']; E_ = {}
    for c in ('full', 'max40', 'max20', 'max10', 'Asizes'):
        E_[c] = Est({s: np.mean([(v[k] == y)*1.-(v[k.replace('4 SoftHull K2 l2', '3 soft K2')] == y) for k in v.files if k.startswith(f'pred|4 SoftHull K2 l2|{c}|')], 0) for s, v in z.items()}, y); note('scarcity', E_[c], tasks=100, dataset='imagenetr', K=2, what=c)
    out.append('## Existing intervention (A2): ImageNet-R memories built from fewer images, 2 rays\n\nSoftHull (uniform penalty 0.1) minus soft multi-prototype (temperature 0.1) on identical rays; five draws averaged within a seed.\n\n'+md(['all images', 'at most 40', 'at most 20', 'at most 10', 'ImageNet-A sizes', 'all minus at most 10'], [[*(e.ci() for e in E_.values()), (E_['full']-E_['max10']).ci()]]))


def main():
    os.makedirs(TAB, exist_ok=True); out = ['# Phase A3 tables (generated by experiments/a3_matched/analysis.py)\n', f"Settings hash {FS['hash']}. Two-ray rows are exploratory (first chosen on test data in A1). No table is independent confirmation.\n"]; J = {}; H = {}; allrows = {}
    for T in (100, 50):
        D = Data(T); main_tables(D, out); H[T] = hypotheses(D, out)
        if D.full: composition(D, out, J)
        else: out.append(f'\nComposition analysis at {T} tasks: {len(D.Q)}/9 runs available, not reported.\n')
        for (d, s), z in D.S.items():
            pc = {k: np.bincount(z['y'], v[-1] == z['y'], 200)/np.bincount(z['y'], minlength=200) for k, v in z['P'].items()}; np.savez_compressed(f'{OUT}/pred_{d}_{s}_{T}.npz', y=z['y'], n=z['n'], settings_hash=FS['hash'], **{f'pred|{k}': v for k, v in z['P'].items()}, **{f'class_acc|{k}': v for k, v in pc.items()})
    scarcity(out); open(f'{TAB}/a3_tables.md', 'w').write('\n'.join(out)); json.dump(dict(hypotheses=H, bins=J.get('bins'), settings_hash=FS['hash']), open(f'{TAB}/a3_hypotheses.json', 'w'), indent=1)
    keys = list(dict.fromkeys(k for r in ROWS for k in r))
    with open(f'{TAB}/a3_effects_per_seed.csv', 'w', newline='') as f: w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(ROWS)
    print(json.dumps(H, indent=0), len(ROWS), 'rows')


if __name__ == '__main__':
    main()
