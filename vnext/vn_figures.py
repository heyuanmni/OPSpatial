"""vNext -- Figures 1-3, Nature style, SVG + PDF + PNG.

Fig 1  Deriving spatial features from OPS, and the clonal confound that must be overcome.
Fig 2  The corrected estimator recovers true effects.
Fig 3  What the existing data support -- and what they do not.

Nature style: sans-serif, 5-7 pt type, 183 mm double-column width, thin rules, lowercase bold
panel letters, no panel titles (captions carry the message).

usage:  vn_figures.py [outdir]
"""
import os, sys, json, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

MM = 1 / 25.4
W2 = 183 * MM                      # Nature double-column width
COL = {'naive': '#4D4D4D', 'fitness-stratified': '#E69F00', '+degree': '#56B4E9',
       '+clonesize': '#009E73', 'corrected': '#D55E00'}
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 5.5, 'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'legend.frameon': False,
    'figure.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    'svg.fonttype': 'none'})


def lab(ax, s, x=-0.42, y=1.16):
    """Panel letter placed clear of the y-axis label."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='left')


def save(fig, outdir, name):
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(f'{outdir}/{name}.{ext}')
    plt.close(fig)
    C.log(f'[fig] {outdir}/{name}.svg/.pdf/.png')


# ---------------------------------------------------------------- Figure 1
def fig1(outdir):
    q = json.load(open(f'{C.VN_Q}/q_diagnostics.json'))
    bias = json.load(open(f'{C.VN}/pipeline_bias_hard_clone.json'))['arms']
    gen = json.load(open(f'{C.VN_SIM}/generality_sweep.json'))['rows']
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.55))

    # a  the graph is overwhelmingly clonal, and clonality decays with distance
    a = ax[0]; lab(a, 'a', x=-0.46)
    bands = ['0-16', '16-24', '24-32']
    sg = [100 * x for x in q['same_guide_frac_by_band']]
    fold = q['fold_clonal_by_band']
    a.bar(range(3), sg, color='#4D4D4D', width=.6)
    for i, (s, f) in enumerate(zip(sg, fold)):
        a.text(i, s + 1.5, f'{f:.0f}$\\times$', ha='center', fontsize=5.5)
    a.set_xticks(range(3)); a.set_xticklabels(bands)
    a.set_xlabel('neighbour distance (µm)'); a.set_ylabel('same-guide edges (%)')
    a.set_ylim(0, 62)

    # b  synthetic outcomes with NO gene-specific signal still produce calls
    b = ax[1]; lab(b, 'b')
    v = [bias['noise']['block']['genes_called'], bias['density']['block']['genes_called'],
         bias['density']['clonesize']['genes_called']]
    bars = b.bar(range(3), v, color=['#BBBBBB', COL['naive'], COL['+clonesize']], width=.6)
    b.axhline(278, ls='--', lw=0.8, color=COL['corrected'])
    b.text(2.45, 287, 'real data', color=COL['corrected'], ha='right', fontsize=5.5)
    for bb, vv in zip(bars, v):
        b.text(bb.get_x() + bb.get_width() / 2, vv + 8, str(vv), ha='center', fontsize=5.5)
    b.set_xticks(range(3))
    b.set_xticklabels(['noise', 'density', 'density\n+clone-size\nnull'], fontsize=5.5)
    b.set_ylabel('genes called'); b.set_ylim(0, 320)

    # c  the artefact requires clone-size variation and scales with it
    c = ax[2]; lab(c, 'c', x=-0.40)
    fits = sorted({r['fitness_sd'] for r in gen})
    for e in ['naive', '+degree', '+clonesize', 'corrected']:
        y = [np.mean([r[e]['corr_absZ_clonesize'] for r in gen if r['fitness_sd'] == f])
             for f in fits]
        c.plot(fits, y, 'o-', ms=2.4, color=COL[e], label=e)
    c.axhline(0, color='k', lw=0.4)
    c.axhline(-0.187, ls=':', lw=0.8, color=COL['corrected'])
    c.text(fits[-1], -0.175, 'real data', ha='right', fontsize=5, color=COL['corrected'])
    c.set_xlabel('gene-specific fitness spread')
    c.set_ylabel(r'corr($|z|$, clone size)')
    c.legend(loc='lower left', handlelength=1.1, borderpad=0.1, labelspacing=0.2,
             bbox_to_anchor=(-0.02, -0.03))

    # d  the fix
    d = ax[3]; lab(d, 'd', x=-0.46)
    v = [247, 10, 7]
    bars = d.bar(range(3), v, color=[COL['naive'], COL['+degree'], COL['corrected']], width=.55)
    for bb, vv in zip(bars, v):
        d.text(bb.get_x() + bb.get_width() / 2, vv + 7, str(vv), ha='center', fontsize=6,
               fontweight='bold')
    d.set_xticks(range(3))
    d.set_xticklabels(['none', 'degree', 'degree +\nclone-size'], fontsize=5.5)
    d.set_xlabel('correction applied')
    d.set_ylabel('false calls,\npure-density outcome'); d.set_ylim(0, 285)
    d.text(1.3, 150, '97%\nreduction', fontsize=6, fontweight='bold')

    fig.tight_layout(w_pad=2.6)
    save(fig, outdir, 'figure1')


# ---------------------------------------------------------------- Figure 2
def fig2(outdir):
    bm = json.load(open(f'{C.VN_SIM}/benchmark.json'))['rows']
    sp = json.load(open(f'{C.VN}/spike_power_hard_clone.json'))['rows']
    spills = sorted({r['spill'] for r in bm if r['spill'] > 0})
    ests = ['naive', 'fitness-stratified', '+degree', '+clonesize', 'corrected']
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.55))

    def S(e, k):
        return [next(r[k] for r in bm if r['spill'] == s and r['estimator'] == e) for s in spills]

    def logx(a):
        a.set_xscale('log'); a.set_xticks(spills)
        a.set_xticklabels([f'{v:g}' for v in spills]); a.minorticks_off()

    a = ax[0]; lab(a, 'a')
    for e in ests:
        a.plot(spills, S(e, 'power'), 'o-', ms=2.4, color=COL[e], label=e)
    logx(a); a.yaxis.set_major_formatter(PercentFormatter(1.0))
    a.set_xlabel('true spillover magnitude'); a.set_ylabel('power')
    a.legend(loc='lower right', handlelength=1.1, borderpad=0.1, labelspacing=0.25)
    lo, hi = S('naive', 'power')[0], S('corrected', 'power')[0]
    a.annotate('', xy=(spills[0], hi), xytext=(spills[0], lo),
               arrowprops=dict(arrowstyle='<->', lw=0.7, color='k'))
    a.text(spills[0] * 1.14, (lo + hi) / 2, f'{hi/lo:.1f}$\\times$', fontsize=6.5,
           fontweight='bold', va='center')

    b = ax[1]; lab(b, 'b')
    v = [next(r['fdr'] for r in bm if r['spill'] == spills[0] and r['estimator'] == e)
         for e in ests]
    sd = [next(r.get('fdr_sd', 0) for r in bm if r['spill'] == spills[0] and r['estimator'] == e)
          for e in ests]
    b.bar(range(5), v, yerr=sd, color=[COL[e] for e in ests], width=.6,
          error_kw=dict(lw=0.5, capsize=1.3))
    b.set_xticks(range(5))
    b.set_xticklabels(['naive', 'fitness-\nstrat.', '+degree', '+clone-\nsize', 'corrected'],
                      fontsize=5.2)
    b.yaxis.set_major_formatter(PercentFormatter(1.0))
    b.set_ylabel(f'FDR at spillover {spills[0]:g}')

    c = ax[2]; lab(c, 'c')
    c.plot(spills, S('naive', 'rmse'), 'o-', ms=2.4, color=COL['naive'],
           label='no degree control')
    c.plot(spills, S('corrected', 'rmse'), 'o-', ms=2.4, color=COL['corrected'],
           label='degree partialled out')
    logx(c); c.set_yscale('log')
    c.set_xlabel('true spillover magnitude'); c.set_ylabel('RMSE of estimate')
    c.legend(loc='upper left', handlelength=1.1, borderpad=0.1, labelspacing=0.25)
    r0 = S('naive', 'rmse')[0] / S('corrected', 'rmse')[0]
    c.text(spills[0] * 1.06, S('corrected', 'rmse')[0] * 1.12,
           f'{100*(1-1/r0):.0f}% lower', fontsize=5.5, fontweight='bold', color=COL['corrected'])

    d = ax[3]; lab(d, 'd')
    dd = [r['delta_sd_units'] for r in sp][1:]; pw = [r['power'] for r in sp][1:]
    d.plot(dd, pw, 'o-', ms=2.6, color=COL['corrected'])
    d.axhline(0.8, ls=':', lw=0.6, color='k')
    d.set_xscale('log'); d.set_xticks(dd); d.set_xticklabels([f'{v:g}' for v in dd])
    d.minorticks_off(); d.yaxis.set_major_formatter(PercentFormatter(1.0))
    d.axvline(0.1, ls='--', lw=0.6, color='#999999')
    d.set_xlabel('spiked spillover\n(per-cell residual s.d.)')
    d.set_ylabel('power, real data')
    d.text(0.105, 0.30, '0.1 s.d.\n97%', fontsize=5.5, color='#555555')

    fig.tight_layout(w_pad=2.4)
    save(fig, outdir, 'figure2')


# ---------------------------------------------------------------- Figure 3
def fig3(outdir):
    shr = json.load(open(f'{C.VN}/shared_basis_replication.json'))['results']
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.55))

    # a calibration transfers across three screens
    a = ax[0]; lab(a, 'a', x=-0.40)
    ds = ['Funk\nHeLa', 'PERI.\nHeLa', 'PERI.\nA549']
    lam = [1.140, 1.151, 1.150]
    a.bar(range(3), lam, color='#4D4D4D', width=.55)
    a.axhline(1.0, ls='--', lw=0.7, color=COL['corrected'])
    a.set_xticks(range(3)); a.set_xticklabels(ds, fontsize=5.2)
    a.set_ylabel(r'$\lambda$, OR cutting controls'); a.set_ylim(0, 1.45)
    a.text(2.45, 1.02, 'target', ha='right', fontsize=5, color=COL['corrected'])
    for i, v in enumerate(lam):
        a.text(i, v + .03, f'{v:.3f}', ha='center', fontsize=5.5)

    # b cross-dataset replication needs a COMMON basis
    b = ax[1]; lab(b, 'b')
    x = np.arange(2); w = 0.36
    perpc = [0.027, 0.016]
    common = [shr['HeLa']['magnitude_spearman'], shr['A549']['magnitude_spearman']]
    b.bar(x - w / 2, perpc, w, color='#BBBBBB', label='per-dataset PCs')
    b.bar(x + w / 2, common, w, color=COL['corrected'], label='common 30-feature basis')
    b.set_xticks(x); b.set_xticklabels(['vs HeLa', 'vs A549'], fontsize=5.5)
    b.set_ylabel('effect-magnitude\nreplication (Spearman)')
    b.set_ylim(0, 0.255)
    b.legend(handlelength=1.1, borderpad=0.1, labelspacing=0.2, loc='upper center',
             bbox_to_anchor=(0.5, 1.03))
    b.text(0 + w / 2, common[0] + .006, '7$\\times$', ha='center', fontsize=6,
           fontweight='bold')

    # c direction replicates within cell line, not across
    c = ax[2]; lab(c, 'c')
    z = [shr['HeLa']['z'], shr['A549']['z']]
    c.bar(range(2), z, color=[COL['corrected'], '#BBBBBB'], width=.5)
    c.axhline(1.96, ls=':', lw=0.7, color='k')
    c.text(1.45, 2.3, 'P = 0.05', ha='right', fontsize=5)
    c.set_xticks(range(2))
    c.set_xticklabels(['HeLa\n(same line)', 'A549\n(different)'], fontsize=5.5)
    c.set_ylabel('effect-direction\nreplication ($z$)')

    # d the pathway-level takeaway does NOT replicate
    d = ax[3]; lab(d, 'd')
    x = np.arange(2); w = 0.26
    funk = [0.158, 0.286]
    hela = [-0.008, 0.084]
    a549 = [0.013, -0.031]
    d.bar(x - w, funk, w, color='#4D4D4D', label='Funk')
    d.bar(x, hela, w, color=COL['+degree'], label='PERISCOPE HeLa')
    d.bar(x + w, a549, w, color='#BBBBBB', label='PERISCOPE A549')
    d.axhline(0, color='k', lw=0.4)
    d.axhline(0.118, ls=':', lw=0.7, color=COL['corrected'])
    d.text(1.45, 0.128, 'detectable', ha='right', fontsize=5, color=COL['corrected'])
    d.set_xticks(x)
    d.set_xticklabels(['proteasome\n$\\rightarrow$ phenotype', 'translation\n$\\rightarrow$ geometry'],
                      fontsize=5.2)
    d.set_ylabel('pathway enrichment\n(rank-biserial)')
    d.set_ylim(-0.07, 0.40)
    d.legend(handlelength=1.1, borderpad=0.1, labelspacing=0.2, loc='upper left',
             bbox_to_anchor=(-0.02, 1.04))

    fig.tight_layout(w_pad=2.6)
    save(fig, outdir, 'figure3')


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else f'{C.VN}/figures'
    os.makedirs(out, exist_ok=True)
    fig1(out); fig2(out); fig3(out)
