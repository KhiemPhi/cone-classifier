"""Figures of Phase A3: main three-panel figure (average over datasets), the same per dataset, and randomly drawn disagreement examples."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiments.a3_matched.analysis import DS, HERE, LAB, NAME, SEEDS, Data, pool
from experiments.a3_matched.select import LOGS

FIG = os.path.join(HERE, '..', '..', 'reports', 'figures'); INK, MUTE = '#191919', '#666666'
COL = dict(mean='#8c8c8c', ew='#257de0', nearest='#f47230', soft='#00b894', subspace='#f2a600', original='#6a4ce2'); MK = dict(mean='x', ew='o', original='D', nearest='v', soft='s', subspace='^'); DC = dict(imageneta='#ee7fac', imagenetr='#008a17', cub200='#8a5a2b'); DM = dict(imageneta='o', imagenetr='s', cub200='^')
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTE, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTE, 'ytick.color': MUTE, 'axes.grid': True, 'grid.color': '#e8e8e8', 'grid.linewidth': .6, 'axes.axisbelow': True, 'pdf.fonttype': 42, 'legend.frameon': False, 'legend.fontsize': 7})


def save(f, name):
    for e in ('pdf', 'png'): f.savefig(f'{FIG}/{name}.{e}', dpi=300, bbox_inches='tight')
    plt.close(f)


def binned(D, ds, K, fn):
    """fn(d, mask) -> Est, averaged over the datasets in ds, for every gain bin (needs the same bin count)."""
    b = {d: D.bins(d, K) for d in ds}; nb = {v[1] for v in b.values()}; assert len(nb) == 1, nb; nb = nb.pop()
    return [pool([fn(d, {s: b[d][0][s] == i for s in SEEDS}) for d in ds]) if len(ds) > 1 else fn(ds[0], {s: b[ds[0]][0][s] == i for s in SEEDS}) for i in range(nb)]


def panels(D, ds, K, ax, legend=True):
    for m in ('mean', 'nearest', 'soft', 'subspace', 'original', 'ew'):
        e = binned(D, ds, K, lambda d, mk: D.last(d, m, K, mk, images=False)); x = np.arange(1, len(e)+1); ax[0].plot(x, [v.mean for v in e], color=COL[m], marker=MK[m], ls=':' if m == 'mean' else '-', lw=1.6, ms=4.5, label=LAB[m]+(' (one vector)' if m == 'mean' else ''), zorder=3 if m == 'ew' else 2)
    ax[0].set_ylabel('accuracy (%)')
    for j, m in enumerate(('soft', 'subspace')):
        for i, h in enumerate(('ew', 'original')):
            e = binned(D, ds, K, lambda d, mk: D.diff(d, h, m, K, mk, images=False)); x = np.arange(1, len(e)+1)+(2*j+i-1.5)*.13; v = np.array([q.mean for q in e])
            ax[1].errorbar(x, v, [v-[q.lo for q in e], np.array([q.hi for q in e])-v], color=COL[m], marker=MK[m], mfc=COL[m] if h == 'ew' else 'white', ls='-' if h == 'ew' else '--', lw=1.3, ms=4.5, elinewidth=1, label=f"{'evidence-weighted' if h == 'ew' else 'original'} − {m if m == 'subspace' else 'soft multi-prototype'}")
    ax[1].axhline(0, color=MUTE, lw=.8); ax[1].set_ylabel('SoftHull minus rival (points)')
    for a in ax[:2]: a.set_xticks(range(1, len(e)+1)); a.set_xlabel('composition gain, low to high bin')
    for d in ds:
        z, _ = D.size(d); n = D.n(d)[D.y(d)]; e = [D.diff(d, 'ew', 'soft', K, {s: z == i for s in SEEDS}, images=False) for i in range(3)]; v = np.array([q.mean for q in e])
        ax[2].errorbar([np.median(n[z == i]) for i in range(3)], v, [v-[q.lo for q in e], np.array([q.hi for q in e])-v], color=DC[d], marker=DM[d], lw=1.3, ms=4.5, elinewidth=1, label=NAME[d])
    ax[2].axhline(0, color=MUTE, lw=.8); ax[2].set_xscale('log'); ax[2].set_xticks([10, 20, 50, 100, 200]); ax[2].set_xticklabels(['10', '20', '50', '100', '200']); ax[2].minorticks_off(); ax[2].set_xlabel('training images per class'); ax[2].set_ylabel('SoftHull minus soft (points)')
    if legend:
        for a in (ax if len(ds) > 1 else ax[:2]): a.legend(loc='upper center', bbox_to_anchor=(.5, -.24 if len(ds) > 1 else -.32), ncol=1)


def main():
    for T in (100, 50):
        D = Data(T)
        if not D.full: print('no composition data at', T); continue
        for K in (12, 2):
            try:
                f, ax = plt.subplots(1, 3, figsize=(7.4, 4.1)); panels(D, DS, K, ax)
                for a, t in zip(ax, ('A  Accuracy', 'B  Advantage by bin', 'C  Advantage by class size')): a.set_title(t, loc='left', fontsize=8.5, color=INK)
                f.tight_layout(w_pad=1.6); save(f, f'a3_composition_k{K}_t{T}')
            except AssertionError as e: plt.close('all'); print('pooled figure skipped, bin counts differ', K, T, e)
            f, ax = plt.subplots(3, 3, figsize=(7.4, 8.2))
            for i, d in enumerate(DS): panels(D, (d,), K, ax[i], legend=i == 2); ax[i, 0].set_title(NAME[d], loc='left', fontsize=8.5, color=INK)
            f.tight_layout(w_pad=1.4); save(f, f'a3_composition_by_dataset_k{K}_t{T}')
    examples(Data(100))


def examples(D, K=12, h='ew'):
    """One random image per dataset for each disagreement group, seed-1993 runs, 12 rays. numpy seed 0; no hand selection."""
    from PIL import Image
    rng = np.random.default_rng(0); grp = [(h, 'soft'), (h, 'subspace'), ('soft', h), ('subspace', h)]; f, ax = plt.subplots(4, 3, figsize=(6.6, 8.6)); rec = []
    for i, (a, b) in enumerate(grp):
        for j, d in enumerate(DS):
            q = D.Q[d, 1993]; ix = np.flatnonzero((D.hit(d, 1993, a, K) == 1) & (D.hit(d, 1993, b, K) == 0)); t = int(rng.choice(ix)); m = json.load(open(f"{LOGS.replace('/logs', '/cache')}/phaseA1/{d}_t100/1993/meta.json")); p = m['test_files'][t]
            im = Image.open(f"{m['settings']['data_path']}/{p}").convert('RGB'); s = min(im.size); im = im.crop(((im.width-s)//2, (im.height-s)//2, (im.width+s)//2, (im.height+s)//2)).resize((224, 224)); g = D.gain(d, 1993, K)[t]; gr = D.rival_gain(d, 1993, K)[t]; ax[i, j].imshow(im); ax[i, j].axis('off')
            ax[i, j].set_title(f"{NAME[d]}: {'SoftHull' if a == h else a} right, {'SoftHull' if b == h else b} wrong\nG {g:.3f}, rival G {gr:.3f}, {D.n(d)[q['y'][t]]} training images", fontsize=6.5, color=INK); rec.append(dict(dataset=d, seed=1993, test_row=t, file=p, right=a, wrong=b, group_size=len(ix), G=float(g), rival_G=float(gr), class_size=int(D.n(d)[q['y'][t]])))
    f.tight_layout(); save(f, 'a3_examples'); json.dump(rec, open(f'{HERE}/../../reports/tables/a3_examples.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
