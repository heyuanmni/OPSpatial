"""vNext -- four standalone SVG figures (text kept as text for Illustrator editing).

  1 phate_autonomous_vs_spatial.svg   PHATE on autonomous vs spatial-only features, functional
                                      modules coloured AND directly labelled, legend at the side
  2 volcano_spatial_over_autonomous.svg  per-gene spatial excess over autonomous, against the
                                      significance of the spatial effect
  3 modules_autonomous_vs_spatial.svg  every functional module x channel, self z beside neighbour z,
                                      with the sign flips marked
  4 cdc7_analysis.svg                 everything the data says about CDC7, including what fails
"""
import os, sys, json, collections, re
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from scipy.stats import norm, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_modules

OUT = '/home/unix/hni/OPSpatial/docs/figures/svg'
os.makedirs(OUT, exist_ok=True)
C = dict(s1='#2a78d6', s2='#eb6834', s3='#1baf7a', s4='#eda100', s5='#e87ba4', s6='#008300',
         s7='#4a3aa7', s8='#e34948', ink='#11141a', ink2='#4b5563', ink3='#7a8190',
         mute='#c3c6cc', bad='#c0392f', good='#1a7f45', grid='#e3e5e9')
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 10,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.labelsize': 10.5,
    'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5, 'legend.fontsize': 9.2,
    'axes.edgecolor': C['ink3'], 'axes.linewidth': 0.9, 'xtick.color': C['ink2'],
    'ytick.color': C['ink2'], 'axes.labelcolor': C['ink2'], 'text.color': C['ink'],
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'legend.frameon': False, 'svg.fonttype': 'none'})


def save(f, name, note=None):
    if note:
        f.text(0.006, 0.006, note, fontsize=8.2, color=C['ink3'], ha='left', va='bottom')
    f.savefig(f'{OUT}/{name}.svg', format='svg', bbox_inches='tight')
    f.savefig(f'{OUT}/{name}.png', dpi=220, bbox_inches='tight')
    plt.close(f); print(f'  {name}.svg')


# ------------------------------------------------------------------ data
GD = '/mnt/SPATIAL/vnext/gh2ax'
S_ = np.load(f'{GD}/stat.npz', allow_pickle=True); DR = np.load(f'{GD}/draws.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
names = [str(x) for x in S_['names']]; CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH]); ac = np.array([feats.index(f) for f in CH])
genes = S_['genes'].astype(str); isor = S_['is_or']; gi = {g: i for i, g in enumerate(genes)}
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~isor & ~ntc
Sp = S_['obs_or'][:, sc]; A = S_['auto'][:, ac]; A = A - A[isor].mean(0, keepdims=True)
Dn = DR['draws_or'][:, :, sc]; NP = Dn.shape[0]
mu = Dn.mean(0); sd = np.maximum(Dn.std(0), 1e-12)
Zn = (Sp - mu) / sd; DF = int(isor.sum()) - 1
Za = A / np.maximum(A[isor].std(0, ddof=1), 1e-12)
chan = np.array([('dapi' if 'dapi' in f else 'tubulin' if 'tubulin' in f
                  else 'phalloidin' if 'phalloidin' in f else 'shape') for f in CH])
CHS = ['dapi', 'tubulin', 'phalloidin', 'shape']
lab_all = vn_modules.assign(genes)
MODS = ['40S/60S ribosome', 'proteasome', 'spliceosome/snRNP', 'cullin-RING ligase',
        'replication', 'mitochondrial/OXPHOS', 'actin/Arp2/3', 'RNA Pol II']
MC = dict(zip(MODS, [C['s1'], C['s2'], C['s3'], C['s4'], C['s5'], C['s6'], C['s7'], C['s8']]))

# ============================================================== FIG 1 : PHATE
E = np.load('/mnt/SPATIAL/vnext/spatial_only/embed.npz', allow_pickle=True)
gk = E['genes'].astype(str); lab = np.array([lab_all[g] for g in gk])
ph = json.load(open('/mnt/SPATIAL/vnext/spatial_only/hits.json'))['phate']
f = plt.figure(figsize=(13.2, 6.0))
gs = f.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.12)
for j, (key, ttl) in enumerate([('autonomous', 'Autonomous features (473 CP)'),
                                ('spatial', 'Spatial features only (58 neighbour)')]):
    ax = f.add_subplot(gs[0, j])
    P = E[f'phate_{key}']
    o = lab == 'other'
    ax.scatter(P[o, 0], P[o, 1], s=3.5, c=C['mute'], alpha=.35, linewidths=0, zorder=1)
    for m in MODS:
        k = lab == m
        if k.sum():
            # In-plot module labels removed: the modules pile up in the dense region, so the
            # boxes collided and had nowhere to go at this figure size. Identity is carried by the
            # side legend. Markers enlarged slightly to compensate for the lost redundancy.
            ax.scatter(P[k, 0], P[k, 1], s=24, c=MC[m], alpha=.92, linewidths=.3,
                       edgecolors='white', zorder=3)
    ax.set_title(ttl, loc='left', pad=8, fontsize=11.5)
    ax.text(0.98, 0.02, f"CORUM purity {ph[key]['purity_phate']:.4f}", transform=ax.transAxes,
            ha='right', va='bottom', fontsize=9.5, color=C['ink2'], fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_color(C['grid'])
axl = f.add_subplot(gs[0, 2]); axl.axis('off')
cnt = collections.Counter(lab)
h = [Line2D([], [], marker='o', ls='', ms=8, mfc=MC[m], mec='white',
            label=f'{m}  ({cnt.get(m,0)})') for m in MODS]
h.append(Line2D([], [], marker='o', ls='', ms=6, mfc=C['mute'], mec='none',
                label=f'other  ({cnt.get("other",0)})'))
axl.legend(handles=h, loc='center left', fontsize=9.4, labelspacing=1.05,
           title='functional module', title_fontproperties={'weight': 'bold', 'size': 10})
f.suptitle('Perturbation-level PHATE: autonomous vs spatial-only features', x=0.006, ha='left',
           fontsize=13.5, fontweight='bold', color=C['ink'])
f.tight_layout(rect=(0, 0.03, 1, 0.955))
save(f, 'phate_autonomous_vs_spatial',
     'Same 5,021 genes and PHATE parameters; only the input features change. Module identity is '
     'carried by colour, keyed to the legend at right. Spatial-only recovers real structure '
     '(9x chance) but 3x weaker than autonomous.')

# ============================================================== FIG 2 : volcano
zmag = np.sqrt((Zn ** 2).mean(1)); amag_z = np.sqrt((Za ** 2).mean(1))
nullmag = np.sqrt((((Dn - mu) / sd) ** 2).mean(2))
# continuous significance: z of the magnitude statistic against its own permutation moments.
# (-log10 p is unusable here: 200 draws quantise it into ~200 levels and saturate at 1/201.)
magz = (zmag - nullmag.mean(0)) / np.maximum(nullmag.std(0), 1e-12)
excess = np.log2(np.maximum(zmag, 1e-3) / np.maximum(amag_z, 1e-3))
keep = real & (amag_z > np.quantile(amag_z[real], .10))
TH = json.load(open('/mnt/SPATIAL/vnext/spatial_only/mag_thresholds.json'))
f, ax = plt.subplots(figsize=(10.6, 7.6))
ax.scatter(excess[keep], magz[keep], s=7, c=C['mute'], alpha=.38, linewidths=0, zorder=1)
for m in MODS:
    k = keep & np.array([lab_all[g] == m for g in genes])
    if k.sum():
        ax.scatter(excess[k], magz[k], s=30, c=MC[m], alpha=.92, linewidths=.35,
                   edgecolors='white', zorder=3, label=m)
fw = (TH['fw'] - nullmag.mean(0).mean()) / nullmag.std(0).mean()
ax.axhline(fw, color=C['s1'], lw=1.6, zorder=2)
ax.axvline(0, color=C['ink3'], lw=1.0, zorder=2)
xlo, xhi = np.percentile(excess[keep], [0.2, 99.8]); xlo -= .25; xhi += .45
ax.set_xlim(xlo, xhi)
# Anchored at the RIGHT end of the threshold line: the left end sits in the densest part of the
# distribution, where the enlarged gene labels overwrote it.
ax.text(xhi - .05, fw + 2.0, f"family-wise 5%  ({TH['n_fw']} genes)", ha='right', va='bottom',
        fontsize=12.5, color=C['s1'], fontweight='bold', zorder=8,
        bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='none', alpha=.92))
sel = np.where(keep & (magz >= fw))[0]
lo_, hi_ = np.percentile(excess[sel], 8), np.percentile(excess[sel], 92)
cand = sorted(sel, key=lambda i: -magz[i])
pick, used = [], []
for i in cand:
    if not (excess[i] >= hi_ or excess[i] <= lo_):
        continue
    if any(abs(excess[i] - excess[j]) < (xhi - xlo) * .065 and abs(magz[i] - magz[j]) < 1.6
           for j in used):
        continue
    pick.append(i); used.append(i)
    if len(pick) >= 18: break
for i in pick:
    right = excess[i] < (xlo + xhi) / 2
    ax.annotate(genes[i], (excess[i], magz[i]), fontsize=12.5, color=C['ink'], zorder=7,
                xytext=(9 if right else -9, 4), textcoords='offset points',
                ha='left' if right else 'right',
                bbox=dict(boxstyle='round,pad=0.20', fc='white', ec='none', alpha=.88),
                arrowprops=dict(arrowstyle='-', color=C['ink3'], lw=.6, shrinkA=0, shrinkB=2))
ax.set_xlabel('spatial excess   log$_2$( spatial RMS z  /  autonomous RMS z )')
ax.set_ylabel('spatial effect size   z of the magnitude statistic')
ax.set_title('Which genes disturb their neighbours more than themselves?', loc='left', pad=11)
ax.grid(True, color=C['grid'], lw=.7); ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.legend(loc='center left', bbox_to_anchor=(1.015, 0.5), fontsize=12.5, labelspacing=0.85,
          markerscale=1.35,
          title='functional module', title_fontproperties={'weight': 'bold', 'size': 13.5})
f.tight_layout(rect=(0, 0.055, 1, 1))
save(f, 'volcano_spatial_over_autonomous',
     'Right of zero: the gene moves its neighbours more, relative to how much it moves itself '
     '(both referenced to the 28 cutting controls). The vertical axis is the permutation z of the\n'
     'magnitude statistic rather than -log10 p, because 200 draws quantise p into ~200 levels and '
     'saturate it. Labels are the most extreme genes on each flank that do not collide.')

# ============================================================== FIG 3 : modules x channels
rows = []
for m in vn_modules.ORDER:
    ii = np.array([gi[g] for g in genes if lab_all[g] == m and real[gi[g]]])
    if len(ii) < 4: continue
    r = dict(module=m, n=len(ii))
    for k, c in enumerate(CHS):
        cm = chan == c
        a = Za[np.ix_(ii, np.where(cm)[0])].mean(); nb = Zn[np.ix_(ii, np.where(cm)[0])].mean()
        nul = ((Dn[:, ii][:, :, cm] - mu[np.ix_(ii, np.where(cm)[0])]) /
               sd[np.ix_(ii, np.where(cm)[0])]).mean(axis=(1, 2))
        zz = (nb - nul.mean()) / max(nul.std(), 1e-12)
        r[c] = (a, nb, float(norm.sf(abs(zz))), a * nb < 0)
    rows.append(r)
f, axes = plt.subplots(1, 2, figsize=(12.4, 7.4), sharey=True,
                       gridspec_kw={'wspace': 0.06})
yy = np.arange(len(rows))[::-1]
for ax, which, ttl in ((axes[0], 0, 'SELF  (the perturbed cell)'),
                       (axes[1], 1, 'NEIGHBOUR  (contact band)')):
    lim = 16 if which == 0 else 10
    for k, c in enumerate(CHS):
        off = (1.5 - k) * 0.19
        v = np.array([r[c][which] for r in rows])
        ax.scatter(np.clip(v, -lim, lim), yy + off, s=52, c=MC.get(c, C['s1']) if False else
                   [C['s1'], C['s3'], C['s2'], C['s4']][k], zorder=4, edgecolors='white',
                   linewidths=.5, label=c if which == 0 else None)
        for a_, b_ in zip(np.clip(v, -lim, lim), yy + off):
            ax.plot([0, a_], [b_, b_], color=C['grid'], lw=1.0, zorder=2)
    for j, r in enumerate(rows):
        for k, c in enumerate(CHS):
            if r[c][3] and r[c][2] < .05:
                ax.scatter([np.clip(r[c][which], -lim, lim)], [yy[j] + (1.5 - k) * 0.19], s=130,
                           facecolors='none', edgecolors=C['bad'], linewidths=1.4, zorder=6)
    ax.axvline(0, color=C['ink'], lw=1.1, zorder=3)
    ax.set_xlim(-lim, lim); ax.set_title(ttl, loc='left', pad=9, fontsize=11.5)
    ax.set_xlabel('z'); ax.grid(True, axis='x', color=C['grid'], lw=.7); ax.set_axisbelow(True)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axes[0].set_yticks(yy)
axes[0].set_yticklabels([f"{r['module']}  ({r['n']})" for r in rows], fontsize=9.6)
axes[0].legend(loc='lower left', fontsize=9.2, title='channel',
               title_fontproperties={'weight': 'bold', 'size': 9.4})
f.suptitle('Functional modules: own-cell effect beside neighbour effect, channel by channel',
           x=0.006, ha='left', fontsize=13.5, fontweight='bold', color=C['ink'])
f.tight_layout(rect=(0, 0.045, 1, 0.95))
save(f, 'modules_autonomous_vs_spatial',
     'Red rings mark sign flips (self and neighbour opposite, neighbour p < 0.05) — the '
     'configuration perturbation miscalling cannot produce, since bleedover only ever pulls the two\n'
     'toward the same sign. Values clipped at the axis limit. Self z is referenced to the 28 '
     'cutting controls; neighbour z to the 200-draw permutation null.')
print('figs 1-3 done')

# ============================================================== FIG 4 : CDC7
TEX = [k for k, ff in enumerate(CH) if 'dapi' in ff and
       any(s in ff for s in ('_std', '_mad', '_max', '_upper_quartile'))]
REPL = ['CDC7', 'DBF4', 'CDC45', 'MCM10', 'DONSON', 'TICRR', 'ORC1', 'ORC2', 'ORC3', 'ORC4',
        'ORC5', 'ORC6', 'CDC6', 'CDT1', 'MCM2', 'MCM3', 'MCM4', 'MCM5', 'MCM6', 'MCM7',
        'GINS1', 'GINS2', 'GINS3', 'GINS4', 'PCNA', 'RPA1', 'RPA2', 'POLA1', 'POLE', 'POLD1',
        'RRM1', 'RRM2', 'CHEK1', 'CLSPN', 'TIMELESS', 'LRR1', 'MTBP', 'DTL', 'TOPBP1']
i7 = gi['CDC7']
f = plt.figure(figsize=(13.6, 10.4))
gs = f.add_gridspec(2, 2, height_ratios=[1, 1.08], width_ratios=[1, 1.22],
                    hspace=0.34, wspace=0.24)

# (a) all 58 features
ax = f.add_subplot(gs[0, 0])
lim = 17
ax.axhspan(0, lim, xmin=0, xmax=.5, color=C['bad'], alpha=.055, zorder=0)
ax.axhspan(-lim, 0, xmin=.5, xmax=1, color=C['bad'], alpha=.055, zorder=0)
CC4 = {'dapi': C['s1'], 'tubulin': C['s3'], 'phalloidin': C['s2'], 'shape': C['s4']}
for c in CHS:
    k = chan == c
    ax.scatter(np.clip(Za[i7, k], -lim, lim), np.clip(Zn[i7, k], -lim, lim), s=46, c=CC4[c],
               alpha=.92, edgecolors='white', linewidths=.5, zorder=4, label=c)
for k, ff in enumerate(CH):
    if Za[i7, k] * Zn[i7, k] < 0 and abs(Zn[i7, k]) > 3.5:
        ax.annotate(ff.replace('nucleus_', 'nuc ').replace('cell_', 'cell ').replace('dapi_', ''),
                    (np.clip(Za[i7, k], -lim, lim), Zn[i7, k]), fontsize=8, color=C['ink'],
                    xytext=(7, 2), textcoords='offset points', zorder=7,
                    bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.85))
ax.axhline(0, color=C['ink'], lw=1.0); ax.axvline(0, color=C['ink'], lw=1.0)
ax.set_xlim(-lim, lim); ax.set_ylim(-8, 8)
ax.set_xlabel('CDC7 self z'); ax.set_ylabel('CDC7 neighbour z')
ax.set_title('a   All 58 features', loc='left', pad=8, fontsize=11.5)
ax.legend(loc='lower left', fontsize=8.8); ax.grid(True, color=C['grid'], lw=.7)
ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)

# (b) CDC7 DAPI features in detail
ax = f.add_subplot(gs[0, 1])
di = [k for k, ff in enumerate(CH) if 'dapi' in ff]
order = sorted(di, key=lambda k: -Zn[i7, k])
yy = np.arange(len(order))[::-1]
ax.barh(yy + .2, [np.clip(Za[i7, k], -18, 18) for k in order], height=.36, color=C['s1'],
        label='self', zorder=3)
ax.barh(yy - .2, [Zn[i7, k] for k in order], height=.36, color=C['s2'], label='neighbour', zorder=3)
ax.set_yticks(yy)
ax.set_yticklabels([CH[k].replace('nucleus_dapi_', 'nuc ').replace('cell_dapi_', 'cell ')
                    for k in order], fontsize=8.8)
ax.axvline(0, color=C['ink'], lw=1.1, zorder=4)
ax.set_xlabel('z   (self clipped at ±18)')
ax.set_title('b   CDC7, DAPI features', loc='left', pad=8, fontsize=11.5)
ax.legend(loc='lower left', fontsize=9); ax.grid(True, axis='x', color=C['grid'], lw=.7)
ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)

# (c) replication machinery ranked
ax = f.add_subplot(gs[1, :])
rr = []
for g in REPL:
    if g not in gi: continue
    i = gi[g]; a = Za[i, TEX].mean(); nb = Zn[i, TEX].mean()
    p = max(tdist.sf(abs(a), DF), norm.sf(abs(nb))) if a * nb < 0 else 1.0
    rr.append((p, g, a, nb))
rr.sort()
gsn = [x[1] for x in rr]; xs = np.arange(len(rr))
ax.axhline(0, color=C['ink'], lw=1.1, zorder=3)
ax.bar(xs - .2, [np.clip(x[2], -14, 14) for x in rr], width=.38, color=C['s1'], label='self',
       zorder=3)
ax.bar(xs + .2, [x[3] for x in rr], width=.38, color=C['s2'], label='neighbour', zorder=3)
for j, x in enumerate(rr):
    if x[0] < .05:
        ax.text(j, max(x[3], 0) + .35, '*', ha='center', fontsize=13, color=C['bad'],
                fontweight='bold')
for nm, col in (('CDC7', C['good']), ('DBF4', C['bad'])):
    if nm in gsn:
        j = gsn.index(nm)
        ax.add_patch(Rectangle((j - .48, -14), .96, 28, facecolor=col, alpha=.09, zorder=0))
ax.set_xticks(xs); ax.set_xticklabels(gsn, rotation=60, ha='right', fontsize=8.6)
for t in ax.get_xticklabels():
    if t.get_text() == 'CDC7': t.set_color(C['good']); t.set_fontweight('bold')
    if t.get_text() == 'DBF4': t.set_color(C['bad']); t.set_fontweight('bold')
ax.set_ylabel('z on DAPI-texture features (std / mad / max / upper-q)')
ax.set_ylim(-14.5, 8)
ax.set_title('c   CDC7 is not alone, and its obligate partner DBF4 does not reproduce it',
             loc='left', pad=9, fontsize=11.5)
ax.legend(loc='lower right', fontsize=9.4); ax.grid(True, axis='y', color=C['grid'], lw=.7)
ax.set_axisbelow(True)
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
ax.text(.012, .04, '*  sign flip with neighbour p < 0.05', transform=ax.transAxes,
        fontsize=9, color=C['bad'])
f.suptitle('CDC7: what the data support, and what they do not', x=0.006, ha='left',
           fontsize=13.5, fontweight='bold', color=C['ink'])
f.tight_layout(rect=(0, 0.05, 1, 0.962))
save(f, 'cdc7_analysis',
     'a-b  CDC7 knockout collapses the cell’s own nuclear DNA texture (self z −9 to −15) while raising '
     'it in contact neighbours; the flip is confined to dispersion measures (std, mad, max) — central\n'
     'and lower-quantile measures move the same way in both, so the neighbour’s DNA distribution '
     'becomes more right-skewed rather than uniformly brighter.  c  CDC45 and DONSON show the same\n'
     'flip, so the unit is replication-initiation machinery rather than CDC7; and DBF4, without which '
     'CDC7 has no kinase activity, shows self −0.69 against CDC7’s −12.31. There is no complex-level '
     'validation.')
print('fig 4 done')
