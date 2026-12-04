"""vNext -- per-perturbation comparison of the NEIGHBOUR profile against the AUTONOMOUS profile.

Across all genes the two are concordant (median per-gene cosine ~+0.6), which is why the spatial
signature adds nothing to autonomous in retrieval. But that average hides real heterogeneity, and
the heterogeneity is the interesting part: some perturbations produce a neighbour profile that is
close to a scaled copy of their own (ribosome, actin/Arp2/3, RNA Pol II, integrin/talin), while
others produce a strong neighbour effect that is nearly ORTHOGONAL to their own (proteasome,
spliceosome -- PSMD12 has a top-10 neighbour magnitude at cosine +0.06).

Contamination cannot produce the second kind. Bleedover and barcode misassignment both inject a
scaled copy of the sender's OWN profile, so they can only ever raise the cosine. A strong neighbour
effect at cosine ~0 is therefore the cleanest available evidence of a genuine non-autonomous
response, and these are the genes to take forward.

Panel A: one scatter per gene, A_f vs S_f over the 58 channel-labelled features.
Panel B: the whole gated set -- neighbour magnitude against concordance, by module.

usage: vn_mirror_figs.py [outdir]
"""
import os, sys, re, json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/unix/hni/OPSpatial/docs/figures/svg'
os.makedirs(OUT, exist_ok=True)
VN = '/mnt/SPATIAL/vnext'
C = dict(s1='#2a78d6', s2='#eb6834', s3='#1baf7a', s4='#eda100', s5='#e87ba4', s6='#008300',
         s7='#4a3aa7', s8='#e34948', ink='#11141a', ink2='#4b5563', ink3='#7a8190',
         mute='#c3c6cc', grid='#e3e5e9')
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 10,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.labelsize': 9.5,
    'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5, 'legend.fontsize': 9,
    'axes.edgecolor': C['ink3'], 'axes.linewidth': 0.9, 'figure.facecolor': 'white',
    'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'none'})

B = np.load(f'{VN}/bleedover.npz', allow_pickle=True)
genes = B['gene_real'].astype(str); A = B['A']; S = B['S']
feats = B['feats'].astype(str); chan = B['chan'].astype(str)
D = np.load(f'{VN}/discord_tables.npz', allow_pickle=True)
gmap = {x: i for i, x in enumerate(D['genes'].astype(str))}
gate = np.array([bool(D['gate'][gmap[x]]) if x in gmap else False for x in genes])

zf = lambda X: (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)
Az, Sz = zf(A), zf(S)
slope = (Sz*Az).sum(1) / np.maximum((Az*Az).sum(1), 1e-12)
cos = (Sz*Az).sum(1) / np.maximum(np.linalg.norm(Sz,1e-12+0*Sz[:,0],axis=1) if False else
                                  np.linalg.norm(Sz,axis=1)*np.linalg.norm(Az,axis=1), 1e-12)
smag = np.linalg.norm(Sz, axis=1); amag = np.linalg.norm(Az, axis=1)

MOD = {'40S/60S ribosome': r'^RP[LS]\d+[AX]?$', 'proteasome': r'^PSM[ABCD]\d+$|^POMP$',
       'spliceosome/snRNP': r'^(SF3|SNRP|LSM|PRPF|PLRG|U2AF|EFTUD)',
       'actin/Arp2/3': r'^(ACTR2|ACTR3|ARPC\d|CFL1|CAPZB|WDR1|DNM2|TLN1|ITGAV)$',
       'RNA Pol II': r'^POLR2[A-L]$', 'cullin-RING': r'^(CUL3|RBX1|KCTD10|NEDD8|CAND1)$'}
MC = dict(zip(MOD, [C['s1'], C['s2'], C['s3'], C['s7'], C['s8'], C['s4']]))
lab = np.array(['other'] * len(genes), dtype='<U24')
for nm, pat in MOD.items():
    lab[np.array([bool(re.match(pat, x)) for x in genes])] = nm

CHC = {'dapi': C['s1'], 'phalloidin': C['s2'], 'tubulin': C['s3'], 'shape': C['ink3']}
PICK = ['ITGAV', 'EIF3B', 'TLN1', 'DNM2', 'PSMC6', 'RPL7', 'RBX1', 'PSMA6', 'SNRPD1', 'PSMD12']
PICK = [g for g in PICK if g in set(genes)]
gi = {x: i for i, x in enumerate(genes)}

f = plt.figure(figsize=(19.5, 8.2))
gs = f.add_gridspec(2, 5, hspace=0.42, wspace=0.28)
for k, gn in enumerate(PICK):
    i = gi[gn]; ax = f.add_subplot(gs[k//5, k%5])
    lim = max(np.abs(Az[i]).max(), np.abs(Sz[i]).max()) * 1.12
    ax.axhline(0, color=C['grid'], lw=.8, zorder=0); ax.axvline(0, color=C['grid'], lw=.8, zorder=0)
    ax.plot([-lim, lim], [-lim, lim], ls=':', lw=1.1, color=C['ink3'], zorder=1)
    xs = np.array([-lim, lim])
    ax.plot(xs, slope[i]*xs, lw=1.8, color=C['ink'], alpha=.75, zorder=2)
    for c in ('dapi', 'phalloidin', 'tubulin', 'shape'):
        m = chan == c
        ax.scatter(Az[i][m], Sz[i][m], s=26, c=CHC[c], alpha=.88, linewidths=.4,
                   edgecolors='white', zorder=3)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f'{gn}', pad=6)
    ax.text(0.03, 0.96, f'cos {cos[i]:+.2f}\nslope {slope[i]:+.2f}\n|S| {smag[i]:.0f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.6, color=C['ink2'],
            linespacing=1.45)
    if k % 5 == 0: ax.set_ylabel('neighbour effect  $S_f$  (z)')
    if k // 5 == 1: ax.set_xlabel('autonomous effect  $A_f$  (z)')
f.legend(handles=[Line2D([], [], marker='o', ls='', ms=7, mfc=CHC[c], mec='white', label=c)
                  for c in ('dapi', 'phalloidin', 'tubulin', 'shape')] +
                 [Line2D([], [], ls=':', color=C['ink3'], label='identity (perfect mirror)'),
                  Line2D([], [], ls='-', color=C['ink'], label='fitted mirror slope')],
         loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.035))
f.suptitle('Neighbour profile vs autonomous profile, per perturbation (58 features)',
           x=0.008, ha='left', fontsize=14, fontweight='bold', y=0.985)
f.text(0.008, -0.075,
       'Each point is one CellProfiler feature, both profiles z-scored per feature across genes. The dotted line is a perfect mirror; the solid line is the '
       'fitted slope.\nContamination (optical bleed, barcode misassignment) injects a scaled copy of the sender\'s OWN profile, so it can only ever push points '
       'toward the identity line —\nit cannot produce a strong neighbour effect at cosine ~0. PSMD12 (|S| top-10, cos +0.06) and the spliceosome genes are therefore '
       'the cleanest candidates\nfor a genuine non-autonomous response, and ribosome / actin / integrin-talin the most mirror-like.',
       ha='left', va='top', fontsize=8.8, color=C['ink2'])
for ext in ('svg', 'png'):
    f.savefig(f'{OUT}/mirror_per_gene.{ext}', dpi=200, bbox_inches='tight')
plt.close(f)

# ---- split-half reproducibility of the per-gene cosine, on the full 202-feature block ----
# Across ALL genes the per-gene cosine is noise (r=+0.05); among genes with a real neighbour
# effect it is reproducible (r=+0.67 for the top 100 by |S|). Only the latter may be read
# per gene, so the reproducibility is shown rather than asserted.
Hh = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
Ff = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
g2 = Hh['genes'].astype(str)
o2 = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', x)) for x in g2])
n2 = np.char.startswith(g2, 'nontarget')
ok2 = ~o2 & ~n2 & (Hh['n0'] > 100) & (Hh['n1'] > 100)
c2 = lambda X: X - X[o2].mean(0, keepdims=True)
Ar = c2(Ff['auto']); mu2 = Ar[ok2].mean(0); sd2 = np.maximum(Ar[ok2].std(0), 1e-12)
vv = Ar[ok2].std(0) > 1e-12
zz = lambda X: ((X - mu2) / sd2)[:, vv]
A2 = zz(Ar)[ok2]; h0 = zz(c2(Hh['S0']))[ok2]; h1 = zz(c2(Hh['S1']))[ok2]
gk2 = g2[ok2]
cf = lambda M: (M*A2).sum(1)/np.maximum(np.linalg.norm(M,axis=1)*np.linalg.norm(A2,axis=1),1e-12)
c0h, c1h = cf(h0), cf(h1)
sm2 = np.linalg.norm(0.5*(h0+h1), axis=1)
top = sm2 >= np.sort(sm2)[-100]
r_all = np.corrcoef(c0h, c1h)[0, 1]; r_top = np.corrcoef(c0h[top], c1h[top])[0, 1]

# ---- Panel B: the whole gated set --------------------------------------------------
f2, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(18.6, 5.0),
                                  gridspec_kw={'width_ratios': [1.35, 1, 0.95]})
o = lab == 'other'
ax.scatter(cos[gate & o], smag[gate & o], s=13, c=C['mute'], alpha=.5, linewidths=0)
for nm in MOD:
    m = gate & (lab == nm)
    if m.any():
        ax.scatter(cos[m], smag[m], s=40, c=MC[nm], alpha=.92, linewidths=.4, edgecolors='white')
ax.axvline(0, color=C['ink3'], lw=1, ls='--')
ax.set_xlabel('concordance with own autonomous profile   cos($S$, $A$)')
ax.set_ylabel('neighbour effect magnitude  |$S$|')
ax.set_title('Strong neighbour effects occur at every level of concordance', pad=8)
for gn in ('PSMD12', 'ITGAV', 'DNM2', 'SNRPD1'):
    if gn in gi:
        i = gi[gn]
        ax.annotate(gn, (cos[i], smag[i]), fontsize=8.8, fontweight='bold', color=C['ink'],
                    xytext=(5, 4), textcoords='offset points')
ax.legend(handles=[Line2D([], [], marker='o', ls='', ms=7, mfc=MC[n], mec='white', label=n)
                   for n in MOD], loc='upper left', frameon=False, fontsize=8.4)
order = [n for n in MOD]
data = [cos[gate & (lab == n)] for n in order]
keep = [(n, d) for n, d in zip(order, data) if len(d)]
bp = ax2.boxplot([d for _, d in keep], vert=False, patch_artist=True, widths=.62,
                 tick_labels=[n for n, _ in keep], medianprops=dict(color=C['ink']))
for patch, (n, _) in zip(bp['boxes'], keep):
    patch.set_facecolor(MC[n]); patch.set_alpha(.55); patch.set_edgecolor(C['ink3'])
ax2.axvline(0, color=C['ink3'], lw=1, ls='--')
ax2.set_xlabel('cos($S$, $A$)'); ax2.set_title('Concordance by module (gated genes)', pad=8)
ax3.scatter(c0h, c1h, s=7, c=C['mute'], alpha=.35, linewidths=0)
ax3.scatter(c0h[top], c1h[top], s=26, c=C['s8'], alpha=.9, linewidths=.3, edgecolors='white')
ax3.plot([-1, 1], [-1, 1], ls=':', lw=1.1, color=C['ink3'])
ax3.axhline(0, color=C['grid'], lw=.8); ax3.axvline(0, color=C['grid'], lw=.8)
ax3.set_xlabel('cos($S$, $A$), plate group 0'); ax3.set_ylabel('plate group 1')
ax3.set_title('Is per-gene concordance reproducible?', pad=8)
ax3.text(0.04, 0.96, f'all genes   r = {r_all:+.2f}\ntop 100 |S|  r = {r_top:+.2f}',
         transform=ax3.transAxes, ha='left', va='top', fontsize=9, color=C['ink2'],
         fontweight='bold', linespacing=1.5)
f2.suptitle('Which perturbations mirror themselves in their neighbours?', x=0.008, ha='left',
            fontsize=13.5, fontweight='bold', y=1.03)
f2.text(0.008, -0.10,
        'Per-gene concordance is noise across all 5,021 genes (r = %+.2f between plate groups) and reproducible among genes with a real neighbour effect '
        '(r = %+.2f for the top 100 by |S|), so only the\nlatter may be read gene by gene; SE on a single gene\'s cosine is ~0.10. Nothing is reliably NEGATIVE — '
        'SNRPD1, the most extreme, is -0.09 +/- 0.10 on the full feature set, consistent with zero.\nThe finding is the reproducible spread from ~0.85 '
        '(ribosome, actin/Arp2/3, RNA Pol II) down to ~0.1 (PSMD12). Contamination can only RAISE the cosine, so low-concordance strong senders are the\n'
        'candidates it cannot explain.' % (r_all, r_top),
        ha='left', va='top', fontsize=8.8, color=C['ink2'])
for ext in ('svg', 'png'):
    f2.savefig(f'{OUT}/mirror_summary.{ext}', dpi=200, bbox_inches='tight')
plt.close(f2)

rows = [dict(gene=str(genes[i]), cos=float(cos[i]), slope=float(slope[i]),
             Smag=float(smag[i]), Amag=float(amag[i]), module=str(lab[i]))
        for i in np.argsort(-np.where(gate, smag, -1))[:60]]
json.dump(rows, open(f'{VN}/mirror_per_gene.json', 'w'), indent=1)
np.savez(f'{VN}/mirror_per_gene.npz', genes=genes, cos=cos, slope=slope,
         smag=smag, amag=amag, gate=gate, lab=lab)
print(f'wrote {OUT}/mirror_per_gene.svg/.png and mirror_summary.svg/.png')
print(f'\n{"gene":10s}{"module":20s}{"|S|":>8}{"cos":>8}{"slope":>8}')
print('-' * 54)
for r in rows[:16]:
    print(f'{r["gene"]:10s}{r["module"][:18]:20s}{r["Smag"]:>8.1f}{r["cos"]:>+8.2f}{r["slope"]:>+8.2f}')
