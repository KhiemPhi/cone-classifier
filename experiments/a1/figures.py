"""Figures (PDF + PNG) from all_effects_per_seed.csv. Dots = class-order seeds, bars = 95 % class-cluster intervals."""
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, SUB, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e4e4e4'
DS = [('imageneta', 'ImageNet-A'), ('imagenetr', 'ImageNet-R'), ('cub200', 'CUB-200')]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': GRID, 'axes.labelcolor': SUB, 'text.color': INK, 'xtick.color': SUB, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})


def main():
    out = sys.argv[1]; T = sys.argv[2] if len(sys.argv) > 2 else '100'; R = {}
    with open(f'{out}/all_effects_per_seed.csv') as f:
        for r in csv.DictReader(f): R.setdefault((r['table'], r['dataset'], r['tasks'], r['quantity'], r['metric']), r)
    get = lambda tab, d, q, m='last': R.get((tab, d, T, q, m)); have = [x for x in DS if any(k[1] == x[0] and k[2] == T for k in R)]
    def mark(ax, r, pos, color, horizontal, label=None):
        if r is None: return
        m, lo, hi = (float(r[k]) for k in ('mean', 'class_ci_low', 'class_ci_high')); s = [float(r[f'seed_{i}']) for i in (1993, 1994, 1995) if r[f'seed_{i}']]
        xy = (lambda a, b: (a, b)) if horizontal else (lambda a, b: (b, a))
        ax.plot(*xy([lo, hi], [pos, pos]), color=color, lw=2, solid_capstyle='round', zorder=2); ax.scatter(*xy(s, [pos]*len(s)), s=9, color='white', edgecolor=color, lw=.8, zorder=3); ax.scatter(*xy([m], [pos]), s=38, color=color, edgecolor='white', lw=1, zorder=4, label=label)
    def save(fig, name): fig.savefig(f'{out}/{name}.pdf', bbox_inches='tight'); fig.savefig(f'{out}/{name}.png', dpi=220, bbox_inches='tight'); plt.close(fig); print(name)
    def forest(name, tab, rows, series, xlabel, width=2.3, legend=True, title=None):
        fig, axs = plt.subplots(1, len(have), figsize=(1.6+width*len(have), .7+.33*len(rows)), sharey=True, squeeze=False); n = len(series)
        for ax, (d, dn) in zip(axs[0], have):
            ax.axvline(0, color='#9c9c9c', lw=1, zorder=1); ax.grid(axis='x', color=GRID, lw=.6); ax.set_axisbelow(True); ax.set_title(dn); ax.set_xlabel(xlabel); ax.tick_params(length=0); ax.spines['left'].set_visible(False)
            for i, (lab, q) in enumerate(rows):
                for j, (sn, col) in enumerate(series): mark(ax, get(tab, d, q(sn)), -i+(0 if n == 1 else .17*(n-1)/1-.34*j), col, True, sn if i == 0 else None)
            ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows]); ax.set_ylim(-len(rows)+.45, .55)
        if n > 1 and legend: h, l = axs[0][0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', bbox_to_anchor=(.5, 1.0), ncol=n, frameon=False)
        fig.tight_layout(); save(fig, name)
    cone = 'g|cone|12|l2|0.01'; tau = next((k[3].split('|')[-1] for k in R if k[0] == 'geometry' and k[3].startswith('g|soft|12|') and 'minus' not in k[3]), '0.1')
    forest(f'fig1_geometry_t{T}', 'geometry', [(n, lambda s, k=k: f'{cone} minus {k}') for n, k in (('Class mean', 'mean|vec-tr|met-tr'), ('Nearest ray', 'g|nearest|12|-|0'), ('Soft multi-mean', f'g|soft|12|-|{tau}'), ('Linear subspace', 'g|subspace|12|l2|0.01'), ('Affine hull', 'g|affine|12|l2|0.01'), ('Convex hull', 'g|convex|12|l2|0.01'))], [('SoftHull minus geometry', BLUE)], 'SoftHull better by (points)')
    forest(f'fig2_transport_t{T}', 'transport', [(n, lambda s, e=e: f'{s}: {e}') for n, e in (('Stored vectors', 'vectors'), ('Scatter', 'scatter'), ('Interaction', 'vectors x scatter'))], [('class mean', ORANGE), ('cone', BLUE)], 'Change in last accuracy (points)')
    fig, axs = plt.subplots(1, len(have), figsize=(2.5*len(have), 2.4), squeeze=False); KS = (1, 2, 4, 8, 12, 24)   # ray count against the class mean
    for ax, (d, dn) in zip(axs[0], have):
        ax.axhline(0, color='#9c9c9c', lw=1); ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True); rs = [get('ray count', d, f'g|cone|{k}|l2|0.01 minus mean|vec-tr|met-tr') for k in KS]
        for i, r in enumerate(rs): mark(ax, r, i, BLUE, False)
        ok = [(i, float(r['mean'])) for i, r in enumerate(rs) if r]; ax.plot(*zip(*ok), color=BLUE, lw=1.2, zorder=1); ax.set_xticks(range(len(KS)), KS); ax.set_title(dn); ax.set_xlabel('Maximum rays per class'); ax.tick_params(length=0)
    axs[0][0].set_ylabel('Cone minus class mean (points)'); fig.tight_layout(); save(fig, f'fig3_ray_count_t{T}')
    if T != '100': return
    if any(k[0] == 'class size' for k in R):
        fig, ax = plt.subplots(figsize=(4.6, 2.5)); ax.axhline(0, color='#9c9c9c', lw=1); ax.grid(axis='y', color=GRID, lw=.6); ax.set_axisbelow(True); cs = (('full', 'All'), ('max40', 'Max 40'), ('max20', 'Max 20'), ('max10', 'Max 10'), ('Asizes', 'ImageNet-A\nsizes'))
        for j, (l, col) in enumerate((('0.01', BLUE), ('1', ORANGE))):
            for i, (c, _) in enumerate(cs): mark(ax, get('class size', 'imagenetr', f'{c}: cone12|{l} minus mean'), i-.12+.24*j, col, False, f'λ = {l}' if i == 0 else None)
        ax.set_xticks(range(len(cs)), [n for _, n in cs]); ax.set_xlabel('Training images behind each class memory (ImageNet-R)'); ax.set_ylabel('Cone minus class mean (points)'); ax.tick_params(length=0); ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1), ncol=2); fig.tight_layout(); save(fig, 'fig4_class_size')
    pens = [('No penalty', 'none|0'), ('λ‖a‖², λ = 0.01', 'l2|0.01'), ('λ‖a‖², λ = 1', 'l2|1'), ('λ(K/12)‖a‖², λ = 1', 'kl2|1'), ('λΣa, λ = 0.01', 'l1|0.01'), ('λ(Σa)², λ = 1', 'l1sq|1')]
    if any(k[0] == 'duplication' for k in R):
        forest('fig5_duplication', 'duplication', [(n, lambda s, k=k: f"{'dup-half' if s.startswith('rays') else 'uneven'}, altered classes, {k}") for n, k in pens], [('rays of half the classes repeated ×4', BLUE), ('47 classes cut to 2–11 rays', ORANGE)], 'Change on altered classes (points)')


if __name__ == '__main__':
    main()
