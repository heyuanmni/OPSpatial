"""vNext -- every analysis panel as a standalone, poster-ready figure.

One shared style for all panels so they drop into a poster without retouching: Liberation Sans
(Arial-metric), a fixed type scale, one colourblind-safe categorical palette, no top/right spines,
recessive grid, value labels on every bar, and a self-contained title + axis labels + legend on each
panel. Every panel is written at 300 dpi PNG and as vector PDF at the same size.

Panels
  A per-channel PCA hit calls          I  gamma-H2AX set-level z by sender class
  B channel hit-list overlap           J  gamma-H2AX contamination ceiling
  C global PC channel composition      K  gamma-H2AX selectivity over cell-cycle shift
  D top genes, global PC caller        L  own -> neighbour Spearman, with controls
  E autonomous vs spatial magnitude    M  Funk vs PERISCOPE global PC hit counts
  F autonomous share per channel       N  shared-stain agreement, replicating vs genome-wide
  G PHATE, four representations        O  phalloidin PC, replicating genes
  H CORUM k-NN purity                  P  external replication by gene set

usage: vn_poster_panels.py [outdir]
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/unix/hni/OPSpatial/docs/figures/poster'
SO = '/mnt/SPATIAL/vnext/spatial_only'
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- shared style
FONT = 'Liberation Sans'
C = dict(s1='#2a78d6', s2='#eb6834', s3='#1baf7a', s4='#eda100',
         ink='#11141a', ink2='#4b5563', ink3='#7a8190', mute='#b8bdc7',
         bad='#c0392f', good='#1a7f45', grid='#e3e5e9')
CH = ['dapi', 'tubulin', 'phalloidin', 'shape']
CHL = {'dapi': 'DAPI', 'tubulin': 'tubulin', 'phalloidin': 'phalloidin', 'shape': 'shape'}
CHC = {'dapi': C['s1'], 'tubulin': C['s3'], 'phalloidin': C['s2'], 'shape': C['s4']}
MODC = {'40S/60S ribosome': C['s1'], 'proteasome': C['s2'], 'Arp2/3': C['s3'], 'other': C['mute']}

plt.rcParams.update({
    'font.family': FONT, 'font.size': 10.5,
    'axes.titlesize': 12.5, 'axes.titleweight': 'bold', 'axes.labelsize': 11,
    'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 9.8,
    'axes.edgecolor': C['ink3'], 'axes.linewidth': 0.9,
    'xtick.color': C['ink2'], 'ytick.color': C['ink2'],
    'axes.labelcolor': C['ink2'], 'text.color': C['ink'],
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'legend.frameon': False, 'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none',
})
VAL = dict(fontsize=9.5, color=C['ink'], fontweight='medium')


def panel(w=6.2, h=4.0):
    fig, ax = plt.subplots(figsize=(w, h))
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    return fig, ax


def finish(fig, ax, name, title, xlabel=None, ylabel=None, note=None, legend=None, loc='best'):
    ax.set_title(title, loc='left', pad=11, color=C['ink'])
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    if legend: ax.legend(handles=legend, loc=loc)
    if note:
        fig.text(0.008, 0.008, note, fontsize=8.6, color=C['ink3'], ha='left', va='bottom')
        fig.tight_layout(rect=(0, 0.045, 1, 1))
    else:
        fig.tight_layout()
    for ext, dpi in (('png', 300), ('pdf', 300), ('svg', 300)):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'  {name}.png')


def hbars(ax, labels, vals, colors, fmt='{:.0f}', pad=0.012):
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, height=0.62, color=colors, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    span = max(vals) - min(0, min(vals))
    for yy, v in zip(y, vals):
        ax.text(v + span * pad, yy, fmt.format(v), va='center', ha='left', **VAL)
    ax.set_xlim(min(0, min(vals) * 1.15), max(vals) * 1.18)
    ax.xaxis.grid(True, color=C['grid'], lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    return y


# Payload is rebuilt from durable artefacts by vn_poster_payload.py.  It previously came from a
# session scratchpad, which meant the poster could not be regenerated once the session ended.
D = json.load(open('/mnt/SPATIAL/vnext/poster_payload.json'))
SRC = 'Funk et al. HeLa OPS · 5,050 genes · spatial features only · 200-draw permutation null'

# ------------------------------------------------------------------ A
f, ax = panel(6.2, 3.5)
v = [D['hits']['per_channel'][c]['n_called'] for c in CH]
hbars(ax, [CHL[c] for c in CH], v, [CHC[c] for c in CH])
finish(f, ax, 'A_per_channel_hits', 'Per-channel PCA hit calls',
       'genes called (Bonferroni z* = 4.65 on 3 PCs)', None,
       SRC + ' · zero cutting-control calls in every channel')

# ------------------------------------------------------------------ B
f, ax = panel(5.4, 4.6)
M = np.array([[D['chan_overlap'][a][b] if a != b else np.nan for b in CH] for a in CH])
im = ax.imshow(M, cmap='Blues', vmin=0, vmax=0.45)
for i, a in enumerate(CH):
    for j, b in enumerate(CH):
        v = D['chan_overlap'][a][b]
        ax.text(j, i, f'{v:.0f}' if i == j else f'{v:.2f}', ha='center', va='center',
                fontsize=10.5, color=C['ink'] if (i == j or v < 0.33) else 'white',
                fontweight='bold' if i == j else 'normal')
ax.set_xticks(range(4)); ax.set_xticklabels([CHL[c] for c in CH])
ax.set_yticks(range(4)); ax.set_yticklabels([CHL[c] for c in CH])
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0)
cb = f.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label('Jaccard', fontsize=10)
cb.outline.set_visible(False)
finish(f, ax, 'B_channel_overlap', 'Channel hit-list overlap', None, None,
       'Diagonal: genes called in that channel. Union 216 genes; 108 called in ≥2 channels.')

# ------------------------------------------------------------------ C
f, ax = panel(6.6, 3.6)
rows = D['global_pc_channel']
y = np.arange(len(rows))[::-1]
left = np.zeros(len(rows))
for c in CH:
    w = np.array([r[c] for r in rows])
    ax.barh(y, w, left=left, height=0.55, color=CHC[c], label=CHL[c], zorder=3)
    for yy, ww, ll in zip(y, w, left):
        if ww >= 0.16:
            ax.text(ll + ww / 2, yy, f'{ww*100:.0f}%', ha='center', va='center',
                    fontsize=9.5, color='white', fontweight='bold')
    left += w
ax.set_yticks(y)
ax.set_yticklabels([f"PC{r['pc']}  ({r['ve']*100:.0f}% var)" for r in rows])
ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'])
ax.xaxis.grid(True, color=C['grid'], lw=0.8, zorder=0); ax.set_axisbelow(True)
finish(f, ax, 'C_global_pc_composition', 'What each global PC is made of',
       'share of squared loading', None,
       'All 58 channel-resolved features, 10 PCs, 94% of variance. PC1 is phalloidin-led.',
       [Patch(facecolor=CHC[c], label=CHL[c]) for c in CH], 'lower right')

# ------------------------------------------------------------------ D
f, ax = panel(6.2, 4.6)
top = D['hits']['global']['top'][:14]
hbars(ax, [g for g, _ in top], [v for _, v in top], [C['s1']] * len(top), '{:.1f}')
finish(f, ax, 'D_global_top_genes', 'Top genes, global PC caller',
       'max |PC z| across 10 global PCs', None,
       SRC + ' · 181 genes called, zero cutting-control calls, λ = 1.32')

# ------------------------------------------------------------------ E
f, ax = panel(6.4, 5.2)
Z = np.load(f'{SO}/zmag.npz', allow_pickle=True)
gk = Z['genes'].astype(str); sm = Z['smag']; am = Z['amag']
lab = np.array(D['scatter']['lab'])
TH = D['thr']
ax.axhspan(TH['fw'], 20, color=C['s1'], alpha=0.055, zorder=0)
for m, cc in (('other', C['mute']),):
    k = lab == m
    ax.scatter(am[k], sm[k], s=5, c=cc, alpha=0.32, linewidths=0, zorder=2)
for m in ['40S/60S ribosome', 'proteasome', 'Arp2/3']:
    k = lab == m
    ax.scatter(am[k], sm[k], s=26, c=MODC[m], alpha=0.95, linewidths=0.4,
               edgecolors='white', zorder=4, label=m)
ax.axhline(TH['bh'], color=C['ink3'], lw=1.4, ls=(0, (5, 4)), zorder=3)
ax.axhline(TH['or_max'], color=C['bad'], lw=1.4, ls=(0, (2, 3)), zorder=3)
ax.axhline(TH['fw'], color=C['s1'], lw=1.7, zorder=3)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(0.8, 28); ax.set_ylim(0.3, 18)
ax.set_xticks([1, 2, 5, 10, 20]); ax.set_yticks([0.5, 1, 2, 5, 10])
ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax.text(26, TH['fw'] * 1.07, f"FWER 5%  ·  {TH['n_fw']} genes", ha='right', va='bottom',
        fontsize=9.5, color=C['s1'], fontweight='bold')
ax.text(26, TH['bh'] * 0.93, f"BH q<0.05  ·  {TH['n_bh']}", ha='right', va='top',
        fontsize=9.5, color=C['ink3'])
ax.text(0.85, TH['or_max'] * 1.06, 'OR control max', ha='left', va='bottom',
        fontsize=9.5, color=C['bad'])
ax.grid(True, which='major', color=C['grid'], lw=0.8, zorder=0)
ax.grid(True, which='minor', color=C['grid'], lw=0.5, alpha=0.6, zorder=0)
ax.set_axisbelow(True)
ax.text(0.98, 0.03, f"ρ = +{D['hits']['auto_vs_spatial']['magnitude_spearman']:.3f}",
        transform=ax.transAxes, ha='right', va='bottom', fontsize=11, color=C['ink'],
        fontweight='bold')
finish(f, ax, 'E_autonomous_vs_spatial', 'Autonomous vs spatial signature magnitude',
       r'autonomous magnitude (RMS z, $\log_{10}$)', r'spatial magnitude (RMS z, $\log_{10}$)',
       'Cutoffs from the same 200-draw null as the points. The strongest cutting control (1.91) '
       'sits above the BH boundary (1.64),\nso only the family-wise line clears every control.',
       [Line2D([], [], marker='o', ls='', ms=7, mfc=MODC[m], mec='white', label=m)
        for m in ['40S/60S ribosome', 'proteasome', 'Arp2/3']], 'upper left')

# ------------------------------------------------------------------ F
f, ax = panel(6.2, 3.5)
pc = D['hits']['auto_vs_spatial']['per_channel']
hbars(ax, [CHL[c] for c in CH], [pc[c] * 100 for c in CH], [CHC[c] for c in CH], '{:.1f}%')
finish(f, ax, 'F_autonomous_share', 'How much of each channel is autonomous?',
       "spatial variance explained by the sender's own morphology (%)", None,
       'Cross-fitted ridge, autonomous (473 features) → spatial. Overall 35.8%; '
       '64.2% is not a linear readout of own shape.')

# ------------------------------------------------------------------ G
E = np.load(f'{SO}/embed.npz', allow_pickle=True)
ph = D['hits']['phate']
sets = [('autonomous', 'autonomous'), ('spatial', 'spatial only'),
        ('combined', 'combined'), ('spatial_orth', r'spatial $\perp$ autonomous')]
f, axes = plt.subplots(2, 2, figsize=(7.6, 7.4))
for axx, (k, ttl) in zip(axes.ravel(), sets):
    P = E[f'phate_{k}']
    o = lab == 'other'
    axx.scatter(P[o, 0], P[o, 1], s=3, c=C['mute'], alpha=0.28, linewidths=0)
    for m in ['40S/60S ribosome', 'proteasome', 'Arp2/3']:
        kk = lab == m
        axx.scatter(P[kk, 0], P[kk, 1], s=16, c=MODC[m], alpha=0.95, linewidths=0.3,
                    edgecolors='white', label=m)
    axx.set_title(ttl, loc='left', fontsize=11.5, pad=6, color=C['ink'])
    axx.text(0.98, 0.03, f"purity {ph[k]['purity_phate']:.4f}", transform=axx.transAxes,
             ha='right', va='bottom', fontsize=10, color=C['ink2'], fontweight='bold')
    axx.set_xticks([]); axx.set_yticks([])
    for sp in axx.spines.values(): sp.set_color(C['grid'])
axes[0, 0].legend(loc='upper left', fontsize=9.2)
f.suptitle('PHATE at the perturbation level', x=0.012, ha='left', fontsize=13,
           fontweight='bold', color=C['ink'])
f.text(0.008, 0.008, 'CORUM 10-NN purity, 338 complexes, 1,135 labelled genes. Chance = 0.0029. '
       'Same genes and parameters; only the input features change.',
       fontsize=8.6, color=C['ink3'], ha='left', va='bottom')
f.tight_layout(rect=(0, 0.032, 1, 0.965))
for ext in ('png', 'pdf', 'svg'):
    f.savefig(f'{OUT}/G_phate.{ext}', dpi=300, bbox_inches='tight')
plt.close(f); print('  G_phate.png')

# ------------------------------------------------------------------ H
f, ax = panel(6.2, 3.7)
d = [('autonomous', ph['autonomous']['purity_phate']), ('combined', ph['combined']['purity_phate']),
     ('spatial only', ph['spatial']['purity_phate']),
     (r'spatial $\perp$ auto', ph['spatial_orth']['purity_phate']),
     ('random', ph['random_baseline'])]
cols = [C['s1']] * 4 + [C['mute']]
hbars(ax, [x[0] for x in d], [x[1] for x in d], cols, '{:.4f}')
ax.axvline(ph['random_baseline'], color=C['bad'], lw=1.4, ls=(0, (4, 3)), zorder=4)
finish(f, ax, 'H_corum_purity', 'CORUM k-NN purity by representation',
       'fraction of 10 nearest neighbours sharing a complex', None,
       'Spatial-only is 9× chance but 3× worse than autonomous; combining adds nothing; '
       'the orthogonal component is at chance (dashed).')

# ------------------------------------------------------------------ I
f, ax = panel(7.0, 4.4)
rows = D['gh2ax_sets']; CLS = [('DSB', 'replication/DSB', C['s1']),
                               ('ribosome', 'ribosome', C['s2']),
                               ('proteasome', 'proteasome', C['s3'])]
n = len(rows); yb = np.arange(n)[::-1]; hgt = 0.26
for j, (k, nm, cc) in enumerate(CLS):
    off = (1 - j) * hgt
    vals = [r[k] for r in rows]
    ax.barh(yb + off, vals, height=hgt * 0.92, color=cc, label=nm, zorder=3)
    for yy, v in zip(yb + off, vals):
        ax.text(v + 0.12, yy, f'{v:.2f}', va='center', ha='left', fontsize=8.8, color=C['ink'])
ax.set_yticks(yb)
ax.set_yticklabels([r['feat'].replace('γH2AX ', '') + f"\n({r['cmp']} mask)" for r in rows])
for t, r in zip(ax.get_yticklabels(), rows):
    if r['cmp'] == 'cell': t.set_color(C['bad'])
ax.set_xlim(0, 9.6); ax.xaxis.grid(True, color=C['grid'], lw=0.8, zorder=0); ax.set_axisbelow(True)
finish(f, ax, 'I_gh2ax_setlevel', 'γH2AX set-level z by sender class',
       'set-level z (exact permutation null, all p ≤ 0.005)', None,
       'Every nucleus-restricted readout ranks ribosome/proteasome above DSB senders. Only the '
       'cell-mask foci count shows DSB specificity.',
       [Patch(facecolor=c, label=n_) for _, n_, c in CLS], 'lower right')

# ------------------------------------------------------------------ J
f, ax = panel(6.6, 3.8)
d = D['gh2ax_ceiling']
cols = [C['bad'] if x['pct'] > 100 else (C['s1'] if x['cmp'] == 'nucleus' else C['mute']) for x in d]
hbars(ax, [x['f'].replace('γH2AX ', '') for x in d], [x['pct'] for x in d], cols, '{:.0f}%')
ax.axvline(100, color=C['bad'], lw=1.4, ls=(0, (4, 3)), zorder=4)
finish(f, ax, 'J_gh2ax_ceiling', 'γH2AX contamination ceiling',
       'share of the effect explainable by contamination (%)', None,
       'Worst-case rate from the minimum mirror slope in each compartment. Above 100% (dashed) = '
       'fully inside the bound.')

# ------------------------------------------------------------------ K
f, ax = panel(6.4, 3.4)
d = D['gh2ax_norm']
hbars(ax, [x['cls'] for x in d], [x['ratio'] for x in d],
      [C['s1'] if x['ratio'] > 2 else C['mute'] for x in d], '{:.2f}')
finish(f, ax, 'K_gh2ax_selectivity', 'γH2AX selectivity over cell-cycle shift',
       'γH2AX z ÷ neighbour DAPI z', None,
       'DSB senders raise neighbour γH2AX with almost no DNA-content shift; ribosome senders '
       'shift the cell cycle instead.')

# ------------------------------------------------------------------ L
f, ax = panel(6.8, 3.9)
d = D['own_nbr']
hbars(ax, [x['k'] for x in d], [x['v'] for x in d],
      [C['s1']] * 4 + [C['mute']] * (len(d) - 4), '+{:.3f}')
finish(f, ax, 'L_own_to_neighbour', 'Own → neighbour, and its controls',
       'Spearman ρ across 5,021 genes', None,
       'The γH2AX relationship is channel-specific and survives cell-cycle control, but '
       'barcode misassignment predicts the same pattern.')

# ------------------------------------------------------------------ M
X = D['cross']
f, ax = panel(6.2, 3.0)
hbars(ax, ['Funk', 'PERISCOPE HeLa'], [X['funk']['hits'], X['pscope']['hits']],
      [C['s1'], C['mute']])
finish(f, ax, 'M_crossscreen_hits', 'Global spatial-only PC hits, each screen on its own channels',
       'genes called', None,
       'Funk 5,021 testable / 58 features / z* 4.89 · PERISCOPE 20,039 / 125 / z* 5.16. '
       'Zero control calls in both. Strict overlap: 0.')

# ------------------------------------------------------------------ N
f, ax = panel(6.4, 3.6)
labs, vals, cols = [], [], []
for c in X['chan']:
    labs += [f"{c['c']}\nreplicating set", f"{c['c']}\ngenome-wide"]
    vals += [c['rho_repl'], c['rho_gw']]
    cols += [C['s2'] if c['c'] == 'Phalloidin' else C['s1'], C['mute']]
hbars(ax, labs, vals, cols, '+{:.3f}')
finish(f, ax, 'N_crossscreen_channels', 'Shared-stain agreement, replicating set vs genome-wide',
       'cross-screen magnitude Spearman ρ', None,
       'Replicating set = top 500 by |PC z| in both screens → 65 genes, 1.26× expected, '
       'p = 0.026. Phalloidin beats DAPI.')

# ------------------------------------------------------------------ O
f, ax = panel(6.4, 4.4)
rows = [c for c in X['chan'] if c['c'] == 'Phalloidin'][0]['top']
y = np.arange(len(rows))[::-1]
ax.barh(y, [r[1] for r in rows], height=0.6, color=C['s2'], zorder=3, label='Funk |PC z|')
for yy, r in zip(y, rows):
    ax.text(r[1] + 0.25, yy, f'{r[1]:.1f}', va='center', ha='left', fontsize=9.2, color=C['ink'])
ax2 = ax.twiny()
ax2.scatter([r[2] for r in rows], y, s=[18 + r[2] * 22 for r in rows], c=C['s3'],
            alpha=0.9, linewidths=0.4, edgecolors='white', zorder=5, label='PERISCOPE |PC z|')
ax2.set_xlim(0, 6); ax2.set_xlabel('PERISCOPE |PC z|  (dot)', color=C['s3'])
ax2.tick_params(colors=C['s3'])
for sp in ('top', 'right'): ax2.spines[sp].set_visible(False)
ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 20); ax.xaxis.grid(True, color=C['grid'], lw=0.8, zorder=0); ax.set_axisbelow(True)
finish(f, ax, 'O_phalloidin_replicating', 'Phalloidin PC, replicating genes',
       'Funk |PC z|  (bar)', None,
       'Actin and proteostasis machinery dominate the genes that rank highly in both screens.')

# ------------------------------------------------------------------ P
f, ax = panel(6.4, 3.2)
d = D['arms_sets']
cols = [C['bad'] if x['rb'] < 0 else (C['s1'] if x['set'] == 'intersection' else C['mute'])
        for x in d]
y = np.arange(len(d))[::-1]
ax.barh(y, [x['rb'] for x in d], height=0.58, color=cols, zorder=3)
for yy, x in zip(y, d):
    ax.text(x['rb'] + (0.012 if x['rb'] > 0 else -0.012), yy, f"{x['rb']:+.3f}",
            va='center', ha='left' if x['rb'] > 0 else 'right', **VAL)
ax.set_yticks(y); ax.set_yticklabels([f"{x['set']}  (n={x['n']})" for x in d])
ax.axvline(0, color=C['ink3'], lw=1.0, zorder=4)
ax.set_xlim(-0.27, 0.33)
ax.xaxis.grid(True, color=C['grid'], lw=0.8, zorder=0); ax.set_axisbelow(True)
finish(f, ax, 'P_replication_by_set', 'External replication by gene set',
       'PERISCOPE geometry-channel rank-biserial', None,
       'The intersection of the two outcome representations beats either alone; the genes unique '
       'to the conditioned arm anti-replicate.')

print(f'\n{len([x for x in os.listdir(OUT) if x.endswith(".png")])} PNG + '
      f'{len([x for x in os.listdir(OUT) if x.endswith(".pdf")])} PDF in {OUT}')
