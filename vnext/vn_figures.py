"""vNext -- Figures 1 and 2.

Fig 1  THE ARTEFACT.  A neighbour-mean estimator with a block-permutation null converts local
       density and clone-size structure into gene-specific calls.  Shown on synthetic outcomes
       (where the truth is zero by construction), on the real hit list, and across a parameter
       sweep establishing that it is a property of clonal screens rather than of one dataset.

Fig 2  THE CORRECTION RECOVERS TRUTH.  Two exact, permutation-preserving corrections roughly
       double power and more than halve the false-discovery rate at realistic effect sizes, while
       the existing fitness-stratified fix does neither; and on real data they raise cross-dataset
       replication rather than lowering it.

usage:  vn_figures.py [outdir]
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

# colour-blind-safe, consistent across both figures
COL = {'naive': '#4C4C4C', 'fitness-stratified': '#E69F00', '+degree': '#56B4E9',
       '+clonesize': '#009E73', 'corrected': '#D55E00'}
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'xtick.major.width': 0.8,
                     'ytick.major.width': 0.8, 'figure.dpi': 200,
                     'savefig.bbox': 'tight', 'axes.titlesize': 8.5,
                     'axes.titleweight': 'bold', 'legend.frameon': False})


def panel_label(ax, s):
    ax.text(-0.22, 1.10, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='top')


def fig1(outdir):
    bias = json.load(open(f'{C.VN}/pipeline_bias_hard_clone.json'))['arms']
    gen = json.load(open(f'{C.VN_SIM}/generality_sweep.json'))['rows']
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 2.9))

    # --- A: genes called on outcomes with NO gene-specific signal --------------------------
    ax = axes[0]; panel_label(ax, 'a')
    labs = ['noise\nblock', 'noise\nclone-size', 'density\nblock', 'density\nclone-size']
    vals = [bias['noise']['block']['genes_called'], bias['noise']['clonesize']['genes_called'],
            bias['density']['block']['genes_called'], bias['density']['clonesize']['genes_called']]
    bars = ax.bar(range(4), vals, color=['#BBBBBB', '#BBBBBB', COL['naive'], COL['+clonesize']],
                  width=.65)
    ax.axhline(278, ls='--', lw=1.1, color=COL['corrected'])
    ax.text(3.45, 288, 'real data\n278 calls', color=COL['corrected'], ha='right', fontsize=7)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha='center', fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=7)
    ax.set_ylabel('genes called'); ax.set_ylim(0, 330)
    ax.set_title('Synthetic outcomes with no\ngene-specific spatial signal', fontsize=8)

    # --- B: overlap of real calls with the density artefact --------------------------------
    ax = axes[1]; panel_label(ax, 'b')
    ax.bar([0, 1], [13.7, 92], color=['#BBBBBB', COL['naive']], width=.55)
    ax.text(0, 17, 'expected\nby chance', ha='center', fontsize=7)
    ax.text(1, 96, '33% of the\nreal hit list', ha='center', fontsize=7,
            color=COL['naive'], fontweight='bold')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['chance', 'observed'], fontsize=7.5)
    ax.set_ylabel('real calls also called\non pure density'); ax.set_ylim(0, 118)
    ax.set_title('Fisher OR 14.6\n$p = 2\\times10^{-56}$', fontsize=8)

    # --- C: generality -- artefact scales with clone-size variation ------------------------
    ax = axes[2]; panel_label(ax, 'c')
    fits = sorted({r['fitness_sd'] for r in gen})
    for est in ['naive', '+degree', '+clonesize', 'corrected']:
        y = [np.mean([r[est]['corr_absZ_clonesize'] for r in gen if r['fitness_sd'] == f])
             for f in fits]
        ax.plot(fits, y, 'o-', ms=3.5, lw=1.4, color=COL[est], label=est)
    ax.axhline(0, color='k', lw=.6)
    ax.axhline(-0.187, ls=':', lw=1.1, color=COL['corrected'])
    ax.text(fits[-1], -0.176, 'real data', ha='right', fontsize=6.5, color=COL['corrected'])
    ax.set_xlabel('gene-specific fitness spread\n(creates clone-size variation)', fontsize=7.5)
    ax.set_ylabel(r'corr($|z|$, clone size)')
    ax.legend(fontsize=6.3, loc='lower left')
    ax.set_title('No true spillover anywhere:\nevery signal is artefact', fontsize=8)

    # --- D: the fix ------------------------------------------------------------------------
    ax = axes[3]; panel_label(ax, 'd')
    vals = [247, 10, 7]
    bars = ax.bar(range(3), vals, color=[COL['naive'], COL['+degree'], COL['corrected']],
                  width=.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 7, str(v), ha='center', fontsize=8,
                fontweight='bold')
    ax.set_xticks(range(3))
    ax.set_xticklabels(['naive', '+degree', '+degree\n+clone-size'], fontsize=7)
    ax.set_ylabel('false calls on a\npure-density outcome'); ax.set_ylim(0, 285)
    ax.annotate('', xy=(2, 30), xytext=(0, 235),
                arrowprops=dict(arrowstyle='->', lw=1.3, color='k'))
    ax.text(1.08, 150, '97%\nreduction', fontsize=7.5, fontweight='bold')
    ax.set_title('Two exact corrections', fontsize=8)

    fig.tight_layout(w_pad=2.2)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{outdir}/figure1.{ext}')
    plt.close(fig)
    C.log(f'[fig] wrote {outdir}/figure1.png/.pdf')


def fig2(outdir):
    bm = json.load(open(f'{C.VN_SIM}/benchmark.json'))['rows']
    sp = json.load(open(f'{C.VN}/spike_power_hard_clone.json'))['rows']
    spills = sorted({r['spill'] for r in bm if r['spill'] > 0})
    ests = ['naive', 'fitness-stratified', '+degree', '+clonesize', 'corrected']
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.0))

    def series(est, key):
        return [next(r[key] for r in bm if r['spill'] == s and r['estimator'] == est)
                for s in spills]

    def logx(ax):
        ax.set_xscale('log')
        ax.set_xticks(spills)
        ax.set_xticklabels([f'{v:g}' for v in spills], fontsize=7)
        ax.minorticks_off()

    # --- A: power ---------------------------------------------------------------------------
    ax = axes[0]; panel_label(ax, 'a')
    for e in ests:
        ax.plot(spills, series(e, 'power'), 'o-', ms=3.5, lw=1.5, color=COL[e], label=e)
    logx(ax); ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel('true spillover magnitude'); ax.set_ylabel('power (true senders recovered)')
    ax.legend(fontsize=6.2, loc='lower right')
    lo = series('naive', 'power')[0]; hi = series('corrected', 'power')[0]
    ax.annotate('', xy=(spills[0], hi), xytext=(spills[0], lo),
                arrowprops=dict(arrowstyle='<->', lw=1.2, color='k'))
    ax.text(spills[0] * 1.16, (lo + hi) / 2, f'{hi/lo:.1f}$\\times$', fontsize=9,
            fontweight='bold', va='center')
    ax.set_title('Power roughly doubles where\nit matters: small effects', fontsize=8)

    # --- B: FDR at the smallest effect, where the artefact dominates -------------------------
    ax = axes[1]; panel_label(ax, 'b')
    v = [next(r['fdr'] for r in bm if r['spill'] == spills[0] and r['estimator'] == e)
         for e in ests]
    sd = [next(r.get('fdr_sd', 0) for r in bm if r['spill'] == spills[0] and r['estimator'] == e)
          for e in ests]
    ax.bar(range(len(ests)), v, yerr=sd, color=[COL[e] for e in ests], width=.62,
           error_kw=dict(lw=.8, capsize=2))
    ax.set_xticks(range(len(ests)))
    ax.set_xticklabels([e.replace('fitness-stratified', 'fitness-\nstratified')
                        .replace('+clonesize', '+clone-\nsize') for e in ests],
                       fontsize=6.4, rotation=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel('false discovery rate')
    ax.set_title(f'FDR at the smallest effect\n(spillover = {spills[0]:g})', fontsize=8)

    # --- C: estimation accuracy.  Only DEGREE changes the point estimate --------------------
    ax = axes[2]; panel_label(ax, 'c')
    # the permutation null affects calibration, not the estimate, so only two curves exist
    ax.plot(spills, series('naive', 'rmse'), 'o-', ms=4, lw=1.6, color=COL['naive'],
            label='no degree control\n(naive, fitness-strat., +clone-size)')
    ax.plot(spills, series('corrected', 'rmse'), 'o-', ms=4, lw=1.6, color=COL['corrected'],
            label='degree partialled out\n(+degree, corrected)')
    logx(ax); ax.set_yscale('log')
    ax.set_xlabel('true spillover magnitude')
    ax.set_ylabel('RMSE of the estimated effect')
    ax.legend(fontsize=6.0, loc='upper left')
    r0 = series('naive', 'rmse')[0] / series('corrected', 'rmse')[0]
    ax.text(spills[0] * 1.06, series('corrected', 'rmse')[0] * 1.14,
            f'{100*(1-1/r0):.0f}% lower\nRMSE', fontsize=7, fontweight='bold',
            color=COL['corrected'], va='bottom')
    ax.set_title('The null affects calibration;\nonly degree affects the estimate', fontsize=8)

    # --- D: real data detection limit --------------------------------------------------------
    ax = axes[3]; panel_label(ax, 'd')
    d = [r['delta_sd_units'] for r in sp][1:]; p = [r['power'] for r in sp][1:]
    ax.plot(d, p, 'o-', ms=4.5, lw=1.7, color=COL['corrected'])
    ax.axhline(0.8, ls=':', lw=.9, color='k')
    ax.set_xscale('log'); ax.set_xticks(d); ax.set_xticklabels([f'{v:g}' for v in d], fontsize=7)
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel('spiked spillover\n(per-cell residual SD)', fontsize=7.5)
    ax.set_ylabel('power, real data')
    ax.text(d[0] * 1.05, 0.83, '80%', fontsize=6.5)
    ax.axvline(0.1, ls='--', lw=1, color='#888888')
    ax.text(0.105, 0.28, '0.1 SD\n97% power', fontsize=6.8, color='#555555')
    ax.set_title('Detection limit, real data:\neffects >0.1 SD are excluded', fontsize=8)

    fig.tight_layout(w_pad=2.4)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{outdir}/figure2.{ext}')
    plt.close(fig)
    C.log(f'[fig] wrote {outdir}/figure2.png/.pdf')


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else f'{C.VN}/figures'
    os.makedirs(out, exist_ok=True)
    fig1(out)
    fig2(out)
