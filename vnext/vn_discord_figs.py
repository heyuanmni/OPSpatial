"""vNext -- figures for the self-vs-neighbour discordance sweep.  Same poster style as
vn_poster_panels.py: Liberation Sans, fixed type scale, 300 dpi PNG + vector PDF.

  Q  self vs neighbour z, one panel per channel, discordant quadrants shaded
  R  complex x channel flips, paired self/neighbour forest
  S  where the flips live, by channel
  T  guide-level replication of the gene x channel flips
"""
import os, sys, json, csv, re, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = '/home/unix/hni/OPSpatial/docs/figures/poster'
os.makedirs(OUT, exist_ok=True)
C = dict(s1='#2a78d6', s2='#eb6834', s3='#1baf7a', s4='#eda100', ink='#11141a', ink2='#4b5563',
         ink3='#7a8190', mute='#b8bdc7', bad='#c0392f', good='#1a7f45', grid='#e3e5e9')
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 10.5,
    'axes.titlesize': 12.5, 'axes.titleweight': 'bold', 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9.5,
    'axes.edgecolor': C['ink3'], 'axes.linewidth': 0.9, 'xtick.color': C['ink2'],
    'ytick.color': C['ink2'], 'axes.labelcolor': C['ink2'], 'text.color': C['ink'],
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'legend.frameon': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def save(f, name, note=None):
    if note:
        f.text(0.008, 0.008, note, fontsize=8.6, color=C['ink3'], ha='left', va='bottom')
    for e in ('png', 'pdf', 'svg'):
        f.savefig(f'{OUT}/{name}.{e}', dpi=300, bbox_inches='tight')
    plt.close(f); print(f'  {name}.png')


T = np.load('/mnt/SPATIAL/vnext/discord_tables.npz', allow_pickle=True)
genes = T['genes'].astype(str); Za = T['Z_self']; Zn = T['Z_nbr']
CHS = [str(x) for x in T['channels']]; gate = T['gate']
J = json.load(open('/mnt/SPATIAL/vnext/discord.json'))
PJ = json.load(open('/mnt/SPATIAL/vnext/discord_parametric.json'))
PC = json.load(open('/mnt/SPATIAL/vnext/discord_parametric_complexes.json'))
gflips = PJ['flips']                       # parametric, BH q<0.05
PCsig = [r for r in PC if r['flip'] and r['q'] < 0.05]
fam = {}
for g in genes:
    if re.match(r'^PSM[ABCD]\d+$', g): fam[g] = 'proteasome'
    elif re.match(r'^(SF3|SNRP|LSM|PRPF|EFTUD|SMU1|SNU13|PLRG|CRNKL|AQR|ISY1|XAB2|BUD31|RBM22|DDX23)', g):
        fam[g] = 'spliceosome/snRNP'
    elif g in ('CUL3', 'RBX1', 'NEDD8', 'CAND1', 'KCTD10', 'FBXW7', 'ARIH1', 'COP1'):
        fam[g] = 'cullin-RING'
    elif re.match(r'^RP[LS]\d+[AX]?$', g): fam[g] = 'ribosome'
FC = {'proteasome': C['s2'], 'spliceosome/snRNP': C['s3'], 'cullin-RING': C['s4'],
      'ribosome': C['s1']}

# ---------------- Q ----------------
f, axes = plt.subplots(2, 2, figsize=(9.4, 8.6))
flipset = collections.defaultdict(set)
for r in gflips: flipset[r['channel']].add(r['gene'])
for k, (ax, ch) in enumerate(zip(axes.ravel(), CHS)):
    x, y = Za[:, k], Zn[:, k]
    lim = max(np.abs(x[gate]).max(), np.abs(y[gate]).max()) * 1.08
    ax.axhspan(0, lim, xmin=0, xmax=0.5, color=C['bad'], alpha=0.05, zorder=0)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1, color=C['bad'], alpha=0.05, zorder=0)
    ax.scatter(x[gate], y[gate], s=9, c=C['mute'], alpha=0.45, linewidths=0, zorder=2)
    for fm, cc in FC.items():
        m = gate & np.array([fam.get(g) == fm for g in genes])
        if m.sum():
            ax.scatter(x[m], y[m], s=30, c=cc, alpha=0.95, linewidths=0.4,
                       edgecolors='white', zorder=4, label=fm)
    fl = np.array([g in flipset[ch] for g in genes]) & gate
    ax.scatter(x[fl], y[fl], s=64, facecolors='none', edgecolors=C['bad'], linewidths=1.5, zorder=5)
    lab = sorted([(abs(x[i] * y[i]), genes[i], x[i], y[i]) for i in np.where(fl)[0]], reverse=True)[:3]
    for n_, (_, g, xx, yy) in enumerate(lab):
        dx, dy = (8, 10 + 13 * n_) if xx < 0 else (-8, 10 + 13 * n_)
        ax.annotate(g, (xx, yy), fontsize=9, color=C['ink'], zorder=7,
                    xytext=(dx, dy), textcoords='offset points',
                    ha='left' if xx < 0 else 'right',
                    bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=.82),
                    arrowprops=dict(arrowstyle='-', color=C['ink3'], lw=.7,
                                    shrinkA=0, shrinkB=3))
    ax.axhline(0, color=C['ink3'], lw=1.0, zorder=1); ax.axvline(0, color=C['ink3'], lw=1.0, zorder=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f'{ch}   ({len(flipset[ch])} flips)', loc='left', fontsize=11.5, pad=6)
    ax.set_xlabel('self z (own cells)'); ax.set_ylabel('neighbour z')
    ax.grid(True, color=C['grid'], lw=0.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0, 0].legend(loc='lower right', fontsize=9)
f.suptitle('Self vs neighbour effect, channel by channel', x=0.012, ha='left',
           fontsize=13.5, fontweight='bold', color=C['ink'])
f.tight_layout(rect=(0, 0.035, 1, 0.97))
save(f, 'Q_self_vs_neighbour', 'Shaded quadrants are discordant: the perturbation moves its own '
     'cells one way and its neighbours the other. Perturbation miscalling adds a POSITIVE multiple\n'
     'of the sender\'s own profile, so it can only populate the unshaded quadrants — points in '
     'red circles cannot be produced by any miscall rate. Gated genes only.')

# ---------------- R ----------------
rows = sorted(PCsig, key=lambda r: r['self_t'])
f, ax = plt.subplots(figsize=(8.6, 6.4))
y = np.arange(len(rows))[::-1]
for yy, r in zip(y, rows):
    ax.plot([r['self_t'], r['nbr_setz']], [yy, yy], color=C['ink3'], lw=1.1, zorder=2)
    ax.scatter(r['self_t'], yy, s=62, c=C['s1'], zorder=4, edgecolors='white', linewidths=0.6)
    ax.scatter(r['nbr_setz'], yy, s=62, c=C['s2'], zorder=4, edgecolors='white', linewidths=0.6)
ax.axvline(0, color=C['ink'], lw=1.2, zorder=3)
ax.set_yticks(y); ax.set_yticklabels([f"{r['complex'][:34]}  [{r['channel']}]" for r in rows],
                                     fontsize=9.4)
ax.set_xlabel('self t$_{27}$  /  neighbour set z')
ax.set_title('Complex × channel discordance', loc='left', pad=11)
ax.grid(True, axis='x', color=C['grid'], lw=0.8); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, mfc=C['s1'], mec='white', label='self'),
                   Line2D([], [], marker='o', ls='', ms=8, mfc=C['s2'], mec='white',
                          label='neighbour')], loc='upper right', bbox_to_anchor=(1.0, 0.99))
f.tight_layout(rect=(0, 0.04, 1, 1))
save(f, 'R_complex_discordance', 'Intersection-union test (self: Student t, df 27, from the 28 '
     'cutting controls; neighbour: normal), Benjamini-Hochberg across all 468 complex \u00d7 channel\n'
     'tests. 8 survive at q < 0.05, almost all in DAPI: proteostasis and splicing complexes lose DNA '
     'signal in their own cells while raising it in their neighbours.')

# ---------------- S : multiplicity matters ----------------
f, ax = plt.subplots(figsize=(6.8, 3.6))
cats = ['gene \u00d7 channel', 'complex \u00d7 channel']
perm = [len(J['genes']), len([r for r in J['complexes'] if r['flip']])]
para = [len(gflips), len(PCsig)]
yy = np.arange(len(cats))[::-1]
ax.barh(yy + 0.18, perm, height=0.32, color=C['mute'], label='uncorrected', zorder=3)
ax.barh(yy - 0.18, para, height=0.32, color=C['s1'], label='IUT + BH (parametric)', zorder=3)
for v, t in zip(perm, yy + 0.18): ax.text(v + 0.8, t, str(v), va='center', fontsize=9.5)
for v, t in zip(para, yy - 0.18): ax.text(v + 0.8, t, str(v), va='center', fontsize=9.5)
ax.set_yticks(yy); ax.set_yticklabels(cats)
ax.set_xlabel('discordant units called'); ax.legend(loc='lower right')
ax.set_title('Multiplicity control decides the answer', loc='left', pad=11)
ax.grid(True, axis='x', color=C['grid'], lw=0.8); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
f.tight_layout(rect=(0, 0.075, 1, 1))
save(f, 'S_multiplicity', 'The uncorrected rule (|self z|>2, neighbour p<0.05, opposite sign) runs '
     '2,216 gene \u00d7 channel tests with no correction; ~13 false positives are expected and 53 were\n'
     'called, so gene-level discordance cannot be resolved. Aggregating to complexes buys the power '
     'back: 8 survive full BH correction, and the proteasome DAPI flip at q < 0.0001.')
print('done Q R S')

# ---------------- T : guide-level replication ----------------
GR = json.load(open('/mnt/SPATIAL/vnext/guide_replication.json'))
rows = sorted(GR['rows'], key=lambda r: (-r['frac'], r['channel'], r['gene']))
G = np.load('/mnt/SPATIAL/vnext/guide_discord.npz', allow_pickle=True)
gn = G['gene_names'].astype(str); Zn_g = G['Z_neighbour']; Za_g = G['Z_self']
CHS_g = [str(x) for x in G['channels']]
ok = (G['gene_of_guide'] >= 0) & (G['n_edges'] >= 50) & (G['n_cells'] >= 50) & ~G['is_or']

f, (a1, a2) = plt.subplots(1, 2, figsize=(11.6, 6.2),
                           gridspec_kw={'width_ratios': [1.25, 1]})
sel = rows[:26]
y = np.arange(len(sel))[::-1]
for yy, r in zip(y, sel):
    k = CHS_g.index(r['channel']); m = ok & (gn == r['gene'])
    a1.scatter(Za_g[m, k], [yy] * m.sum(), s=30, c=C['s1'], alpha=.85,
               edgecolors='white', linewidths=.4, zorder=4)
    a1.scatter(Zn_g[m, k], [yy] * m.sum(), s=30, c=C['s2'], alpha=.85,
               edgecolors='white', linewidths=.4, zorder=4)
    a1.plot([np.median(Za_g[m, k]), np.median(Zn_g[m, k])], [yy, yy],
            color=C['ink3'], lw=1.0, zorder=2)
a1.axvline(0, color=C['ink'], lw=1.2, zorder=3)
a1.set_yticks(y); a1.set_yticklabels([f"{r['gene']} [{r['channel']}]" for r in sel], fontsize=9.2)
a1.set_xlabel('z, one point per independent sgRNA')
a1.set_title('Every guide, plotted separately', loc='left', pad=10, fontsize=12)
a1.grid(True, axis='x', color=C['grid'], lw=.8); a1.set_axisbelow(True)
for sp in ('top', 'right'): a1.spines[sp].set_visible(False)
a1.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, mfc=C['s1'], mec='white', label='self'),
                   Line2D([], [], marker='o', ls='', ms=8, mfc=C['s2'], mec='white',
                          label='neighbour')], loc='lower right')

fr = np.array([r['frac'] for r in GR['rows']])
bins = np.arange(0, 1.26, 0.125)
a2.hist(fr, bins=bins, color=C['s3'], edgecolor='white', linewidth=1.2, zorder=3)
BL = GR['loo']['pseudo_rate']
a2.axvline(BL, color=C['bad'], lw=1.6, ls=(0, (4, 3)), zorder=5)
a2.text(BL + .02, a2.get_ylim()[1] * .92, f"chance\n{BL:.2f}",
        color=C['bad'], fontsize=9.5, va='top')
a2.axvline(fr.mean(), color=C['ink'], lw=1.6, zorder=5)
a2.text(fr.mean() - .02, a2.get_ylim()[1] * .92, f"observed\nmean {fr.mean():.2f}",
        color=C['ink'], fontsize=9.5, va='top', ha='right', fontweight='bold')
a2.set_xlabel('fraction of a gene\'s guides reproducing BOTH signs')
a2.set_ylabel('gene × channel flips')
a2.set_title('Reagent-independent replication', loc='left', pad=10, fontsize=12)
a2.grid(True, axis='y', color=C['grid'], lw=.8); a2.set_axisbelow(True)
for sp in ('top', 'right'): a2.spines[sp].set_visible(False)
f.suptitle('Do the discordant flips reproduce across independent sgRNAs?', x=0.012, ha='left',
           fontsize=13.5, fontweight='bold', color=C['ink'])
f.tight_layout(rect=(0, 0.045, 1, 0.955))
save(f, 'T_guide_replication', 
     f"Each gene carries ~4 independent sgRNAs. A single guide lands in a discordant "
     f"quadrant {100*GR['loo']['single_guide_chance_real']:.0f}% of the time by chance, so only "
     f"agreement across reagents carries information.\nLeave-one-guide-out (flip defined by 3 "
     f"guides, tested on the held-out 4th): {100*GR['loo']['flagged_rate']:.1f}% for flagged flips "
     f"vs {100*GR['loo']['pseudo_rate']:.1f}% for unrelated guides and "
     f"{100*GR['loo']['or_rate']:.1f}% for cutting controls (odds ratio {GR['loo']['OR_vs_pseudo']:.0f}).")
print('done T')
