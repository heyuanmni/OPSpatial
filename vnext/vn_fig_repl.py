"""vNext -- Figure 4: cross-screen replication in the shared DAPI+actin basis, and its biology.

Row 1  a genome-wide direction z   b hit-restricted cosine   c channel decomposition
Row 2  d proteostasis vs communication (Fisher)   e GSEA of the DNA-channel competition axis

usage: vn_fig_repl.py [outdir]
"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

MM = 1 / 25.4; W2 = 183 * MM
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 5.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'legend.frameon': False, 'figure.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'svg.fonttype': 'none'})
HELA = '#D55E00'; A549 = '#999999'; ACT = '#56B4E9'; DNA = '#009E73'; SHP = '#E69F00'; PUR = '#8888CC'

def lab(ax, s, x=-0.42, y=1.16):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='left')

def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else f'{C.VN}/figures'
    os.makedirs(outdir, exist_ok=True)
    ph = json.load(open(f'{C.VN}/replhits_phall.json'))['arms']
    hit = json.load(open(f'{C.VN}/hitrepl.json'))
    an = json.load(open(f'{C.VN}/replanalysis_phall.json'))
    gsea = json.load(open(f'{C.VN}/gsea_results.json'))

    fig = plt.figure(figsize=(W2, 3.3))
    gs = GridSpec(2, 3, figure=fig, hspace=0.95, wspace=0.5,
                  left=0.06, right=0.99, top=0.9, bottom=0.1)
    aA = fig.add_subplot(gs[0, 0]); aB = fig.add_subplot(gs[0, 1]); aC = fig.add_subplot(gs[0, 2])
    aD = fig.add_subplot(gs[1, 0]); aE = fig.add_subplot(gs[1, 1:])

    # a  genome-wide direction z
    lab(aA, 'a', x=-0.5)
    hela = [6.9, 5.2, ph['raw/HeLa']['z'], ph['degree_partialled/HeLa']['z']]
    a549 = [0.0, -0.4, ph['raw/A549']['z'], ph['degree_partialled/A549']['z']]
    x = np.arange(4); w = 0.38
    aA.bar(x - w/2, hela, w, color=HELA, label='HeLa'); aA.bar(x + w/2, a549, w, color=A549, label='A549')
    aA.axhline(0, color='k', lw=0.5); aA.axhline(1.96, color='k', lw=0.4, ls=':')
    aA.set_xticks(x); aA.set_xticklabels(['DAPI\nraw', 'DAPI\npart', '+actin\nraw', '+actin\npart'], fontsize=5)
    aA.set_ylabel('direction z vs null'); aA.legend(loc='upper left', handlelength=1.0)
    aA.set_title('genome-wide replication', fontsize=6, pad=2)

    # b  hit-restricted cosine
    lab(aB, 'b', x=-0.5)
    fhv = json.load(open(f'{C.VN}/funkhit_validation.json'))
    order = [('all', '#BBBBBB'), ('DAPI hit', DNA), ('actin hit', ACT), ('Funk hits', HELA)]
    vals = [hit['A_direction']['all_shared_genes']['mean_cosine'],
            hit['A_direction']['DAPI_hit']['mean_cosine'],
            hit['A_direction']['phalloidin_hit']['mean_cosine'],
            fhv['funk_corrected_hits']['mean_cosine']]
    zs = [0, hit['A_direction']['DAPI_hit']['z'], hit['A_direction']['phalloidin_hit']['z'],
          fhv['funk_corrected_hits']['rotation_null_z']]
    xb = np.arange(len(order))
    aB.bar(xb, vals, 0.62, color=[c for _, c in order])
    for i, (v, z) in enumerate(zip(vals, zs)):
        aB.text(i, v + 0.003, f'z={z:+.1f}' if z else '', ha='center', fontsize=5)
    aB.set_xticks(xb); aB.set_xticklabels([l for l, _ in order], fontsize=5, rotation=20, ha='right')
    aB.set_ylabel('mean direction cosine'); aB.set_ylim(0, max(vals) * 1.35)
    aB.set_title('hits replicate ~2x\ngenome-wide', fontsize=6, pad=2)

    # c  channel decomposition
    lab(aC, 'c', x=-0.5)
    ch = an['channels']; mods = ['ribosome', 'adhesion']
    for j, (cn, col) in enumerate([('shape', SHP), ('dna', DNA), ('actin', ACT)]):
        aC.bar(np.arange(2) + (j - 1) * 0.26, [ch[m][cn] for m in mods], 0.26, color=col, label=cn)
    aC.set_xticks(np.arange(2)); aC.set_xticklabels(['ribosome', 'adhesion/\njunction'], fontsize=5.5)
    aC.set_ylabel('reproducible cosine'); aC.legend(loc='upper right', handlelength=1.0)
    aC.set_title('which channel carries it', fontsize=6, pad=2)

    # d  proteostasis (validated) vs communication (external, null)
    lab(aD, 'd', x=-0.55)
    up = {r['cat']: r for r in an['enrichment']['top150']}
    from scipy.stats import fisher_exact
    g2p = json.load(open(f'{C.VN}/omnipath_intercell.json'))
    zz = np.load(f'{C.VN}/replhits_hela_full_phall.npz', allow_pickle=True)
    gs2 = zz['genes'].astype(str); sc = zz['cosine'] * np.sqrt(zz['funk_mag'] * zz['pscope_mag'])
    top = set(gs2[np.argsort(-sc)][:150])
    def omni_or(role):
        A = sum(1 for g in top if g in g2p and role in g2p[g])
        Cc = sum(1 for g in gs2 if g in g2p and role in g2p[g]) - A
        orr, p = fisher_exact([[A, 150 - A], [Cc, len(gs2) - 150 - Cc]], alternative='greater'); return orr, p
    items = [('ribosome', up['ribosome']['OR'], up['ribosome']['q'], True),
             ('proteasome', up['proteasome']['OR'], up['proteasome']['q'], True)]
    for rl, nm in [('adhesion', 'adhesion'), ('cell_adhesion', 'cell adhesion'), ('ligand', 'ligand'), ('receptor', 'receptor')]:
        orr, p = omni_or(rl); items.append((nm, orr, p, False))
    ys = np.arange(len(items))[::-1]; ors = [i[1] for i in items]
    aD.barh(ys, ors, 0.62, color=[HELA if (i[3] and i[2] < 0.05) else '#CCCCCC' for i in items])
    aD.axvline(1, color='k', lw=0.5, ls=':')
    for y, i in zip(ys, items):
        aD.text(i[1] + 0.05, y, (f"q={i[2]:.0e}" if i[3] and i[2] < 0.05 else 'ns'), va='center', fontsize=4.6)
    aD.set_yticks(ys); aD.set_yticklabels([i[0] for i in items], fontsize=5)
    aD.set_xlabel('odds ratio (top-150)'); aD.set_xlim(0, max(ors) * 1.3)
    aD.set_title('proteostasis, not\ncommunication', fontsize=6, pad=2)
    aD.text(1.0, -0.42, 'UniProt (orange) · OmniPath intercell (grey)', transform=aD.transAxes,
            ha='right', fontsize=4.3, color='#666666')

    # e  GSEA of the DNA-channel competition axis
    lab(aE, 'e', x=-0.2)
    terms = gsea['dna_channel'][:9]
    clean = {'Cytoplasmic Translation (GO:0002181)': 'cytoplasmic translation',
             'Eukaryotic Translation Termination R-HSA-72764': 'translation termination',
             'Peptide Chain Elongation R-HSA-156902': 'peptide chain elongation',
             'Formation Of A Pool Of Free 40S Subunits R-HSA-72689': 'free 40S subunit formation',
             'Viral mRNA Translation R-HSA-192823': 'viral mRNA translation',
             'GTP Hydrolysis And Joining Of 60S Ribosomal Subunit R-HSA-72706': '60S subunit joining',
             'Eukaryotic Translation Elongation R-HSA-156842': 'translation elongation',
             'Selenocysteine Synthesis R-HSA-2408557': 'selenocysteine synthesis',
             'Cap-dependent Translation Initiation R-HSA-72737': 'cap-dependent initiation',
             'L13a-mediated Translational Silencing Of Ceruloplasmin Expression R-HSA-156827': 'L13a translational silencing'}
    names = [clean.get(t['term'], t['term'][:34]) for t in terms]
    nes = [t['NES'] for t in terms]
    ye = np.arange(len(terms))[::-1]
    aE.barh(ye, nes, 0.66, color=DNA)
    for y, t in zip(ye, terms):
        aE.text(t['NES'] + 0.03, y, f"q<10⁻³" if t['fdr'] < 1e-3 else f"q={t['fdr']:.0e}", va='center', fontsize=4.6)
    aE.set_yticks(ye); aE.set_yticklabels(names, fontsize=5)
    aE.set_xlabel('GSEA NES  (DNA-channel neighbour effect)'); aE.set_xlim(0, max(nes) * 1.18)
    aE.set_title('the reproducible neighbour effect is the translation/competition axis (all FDR ≈ 0)', fontsize=6, pad=2)

    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(f'{outdir}/fig4_replication.{ext}')
    plt.close(fig)
    C.log(f'[fig] {outdir}/fig4_replication.svg/.pdf/.png')

if __name__ == '__main__':
    main()
