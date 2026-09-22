"""vNext -- Figure 4: cross-screen replication in the shared DAPI+actin basis.

a  genome-wide direction z, DAPI-only vs +actin, raw vs degree-partialled, HeLa vs A549
b  hit-restricted mean direction cosine by shared-channel hit class
c  channel decomposition: reproducible cosine per channel for the two modules
d  unbiased category enrichment of top replicating genes (odds ratio, actin included)

usage: vn_fig_repl.py [outdir]
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

MM = 1 / 25.4; W2 = 183 * MM
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 5.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'legend.frameon': False, 'figure.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'svg.fonttype': 'none'})
HELA = '#D55E00'; A549 = '#999999'; ACT = '#56B4E9'; DNA = '#009E73'; SHP = '#E69F00'

def lab(ax, s, x=-0.42, y=1.16):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='left')

def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else f'{C.VN}/figures'
    os.makedirs(outdir, exist_ok=True)
    ph = json.load(open(f'{C.VN}/replhits_phall.json'))['arms']
    hit = json.load(open(f'{C.VN}/hitrepl.json'))
    an = json.load(open(f'{C.VN}/replanalysis_phall.json'))
    fig, ax = plt.subplots(1, 4, figsize=(W2, 1.7))

    # a  genome-wide direction z
    a = ax[0]; lab(a, 'a', x=-0.5)
    # bars: (DAPI raw, DAPI part, actin raw, actin part) for HeLa; actin part for A549
    hela = [6.9, 5.2, ph['raw/HeLa']['z'], ph['degree_partialled/HeLa']['z']]
    a549 = [0.0, -0.4, ph['raw/A549']['z'], ph['degree_partialled/A549']['z']]
    x = np.arange(4); w = 0.38
    a.bar(x - w/2, hela, w, color=HELA, label='HeLa')
    a.bar(x + w/2, a549, w, color=A549, label='A549')
    a.axhline(0, color='k', lw=0.5); a.axhline(1.96, color='k', lw=0.4, ls=':')
    a.set_xticks(x); a.set_xticklabels(['DAPI\nraw', 'DAPI\npart', '+actin\nraw', '+actin\npart'], fontsize=5)
    a.set_ylabel('direction z vs null'); a.legend(loc='upper left', handlelength=1.0)
    a.set_title('genome-wide replication', fontsize=6, pad=2)

    # b  hit-restricted cosine
    b = ax[1]; lab(b, 'b', x=-0.5)
    order = [('all_shared_genes', 'all'), ('DAPI_hit', 'DAPI hit'),
             ('DAPI_AND_phalloidin_hit', 'DAPI∧actin'), ('phalloidin_hit', 'actin hit')]
    vals = [hit['A_direction'][k]['mean_cosine'] for k, _ in order]
    zs = [hit['A_direction'][k].get('z', 0) for k, _ in order]
    cols = ['#BBBBBB', DNA, '#8888CC', ACT]
    xb = np.arange(len(order))
    b.bar(xb, vals, 0.62, color=cols)
    for i, (v, z) in enumerate(zip(vals, zs)):
        b.text(i, v + 0.003, f'z={z:+.1f}' if z else '', ha='center', fontsize=5)
    b.set_xticks(xb); b.set_xticklabels([l for _, l in order], fontsize=5, rotation=20, ha='right')
    b.set_ylabel('mean direction cosine'); b.set_ylim(0, max(vals) * 1.35)
    b.set_title('replication concentrates\nin actin-channel hits', fontsize=6, pad=2)

    # c  channel decomposition
    c = ax[2]; lab(c, 'c', x=-0.5)
    ch = an['channels']; mods = ['ribosome', 'adhesion']
    chans = [('shape', SHP), ('dna', DNA), ('actin', ACT)]
    xc = np.arange(len(mods)); w = 0.26
    for j, (cn, col) in enumerate(chans):
        c.bar(xc + (j - 1) * w, [ch[m][cn] for m in mods], w, color=col, label=cn)
    c.set_xticks(xc); c.set_xticklabels(['ribosome', 'adhesion/\njunction'], fontsize=5.5)
    c.set_ylabel('reproducible cosine'); c.legend(loc='upper right', handlelength=1.0, ncol=1)
    c.set_title('which channel carries it', fontsize=6, pad=2)

    # d  competition (validated) vs communication (external, null)
    d = ax[3]; lab(d, 'd', x=-0.5)
    up = {r['cat']: r for r in an['enrichment']['top150']}
    # external OmniPath intercell roles among top-150 replicating genes
    import json as _j
    from scipy.stats import fisher_exact
    g2p = _j.load(open(f'{C.VN}/omnipath_intercell.json'))
    zz = np.load(f'{C.VN}/replhits_hela_full_phall.npz', allow_pickle=True)
    gs = zz['genes'].astype(str); sc = zz['cosine'] * np.sqrt(zz['funk_mag'] * zz['pscope_mag'])
    top = set(gs[np.argsort(-sc)][:150])
    def omni_or(role):
        A = sum(1 for g in top if g in g2p and role in g2p[g])
        Cc = sum(1 for g in gs if g in g2p and role in g2p[g]) - A
        orr, p = fisher_exact([[A, 150 - A], [Cc, len(gs) - 150 - Cc]], alternative='greater'); return orr, p
    items = [('ribosome\n(proteostasis)', up['ribosome']['OR'], up['ribosome']['q'], True),
             ('proteasome', up['proteasome']['OR'], up['proteasome']['q'], True)]
    for rl, nm in [('adhesion', 'adhesion'), ('cell_adhesion', 'cell adhesion'),
                   ('ligand', 'ligand'), ('receptor', 'receptor')]:
        orr, p = omni_or(rl); items.append((nm, orr, p, False))
    ys = np.arange(len(items))[::-1]
    ors = [i[1] for i in items]
    cols = [HELA if (i[3] and i[2] < 0.05) else '#CCCCCC' for i in items]
    d.barh(ys, ors, 0.62, color=cols)
    d.axvline(1, color='k', lw=0.5, ls=':')
    for y, i in zip(ys, items):
        d.text(i[1] + 0.05, y, (f"q={i[2]:.0e}" if i[3] and i[2] < 0.05 else 'ns'), va='center', fontsize=4.6)
    d.set_yticks(ys); d.set_yticklabels([i[0] for i in items], fontsize=5)
    d.set_xlabel('odds ratio (top-150)'); d.set_xlim(0, max(ors) * 1.3)
    d.set_title('proteostasis, not\ncommunication', fontsize=6, pad=2)
    d.text(0.98, -0.34, 'UniProt (orange) · OmniPath intercell (grey)', transform=d.transAxes,
           ha='right', fontsize=4.3, color='#666666')

    fig.subplots_adjust(wspace=0.55, left=0.06, right=0.99, bottom=0.2, top=0.82)
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(f'{outdir}/fig4_replication.{ext}')
    plt.close(fig)
    C.log(f'[fig] {outdir}/fig4_replication.svg/.pdf/.png')

if __name__ == '__main__':
    main()
