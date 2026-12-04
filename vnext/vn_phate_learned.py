"""vNext -- PHATE of the learned model readouts, beside the linear ones.

Five perturbation-level representations, identical PHATE parameters (knn=10, decay=40, seed 0) and
identical CORUM k-NN purity (k=10), so only the input representation differs:

  autonomous      the cell's own CP profile -- the reference ceiling
  spatial PC      the neighbour signature on its own top PCs (what the figures currently use)
  spatial whitened  the same signature after whitening by the estimator's noise covariance
  learned cell    the full-data per-cell model's readout (22.6M edges)
  learned joint   the full-data joint-neighbourhood model's readout

The point of putting them on one page: retrieval numbers say the whitened readout wins and the
learned ones lose, and the embeddings show WHY -- whether a representation has module structure at
all, or only reproduces the autonomous axes more cleanly.

usage: vn_phate_learned.py [outdir]
"""
import os, sys, json, collections
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_modules
from vn_spatial_only import corum_map, knn_purity

OUT = sys.argv[1] if len(sys.argv) > 1 else '/home/unix/hni/OPSpatial/docs/figures/svg'
os.makedirs(OUT, exist_ok=True)
VN = '/mnt/SPATIAL/vnext'; SH = 0.10
C = dict(s1='#2a78d6', s2='#eb6834', s3='#1baf7a', s4='#eda100', s5='#e87ba4', s6='#008300',
         s7='#4a3aa7', s8='#e34948', ink='#11141a', ink2='#4b5563', ink3='#7a8190',
         mute='#c3c6cc', grid='#e3e5e9')
plt.rcParams.update({'font.family': 'Liberation Sans', 'font.size': 10,
    'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.labelsize': 10,
    'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9.2,
    'axes.edgecolor': C['ink3'], 'axes.linewidth': 0.9, 'figure.facecolor': 'white',
    'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'none'})

import re
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]
S0 = H['S0'] - H['S0'][orm].mean(0, keepdims=True)
S1 = H['S1'] - H['S1'][orm].mean(0, keepdims=True)
M = 0.5 * (S0 + S1); Dh = S0 - S1
A202 = F['auto'] - F['auto'][orm].mean(0, keepdims=True)


def whiten(Mf, Df, mask):
    Wn = np.cov(Df[mask].T) / 2.0
    Wn = (1 - SH) * Wn + SH * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mf[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi; Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw)
    return Wi @ Vk[:, np.argsort(-lam)]


def z(X):
    return (X - X.mean(0)) / np.maximum(X.std(0), 1e-9)


muA = A202[ok].mean(0); _u, _s, VtA = np.linalg.svd(A202[ok] - muA, full_matrices=False)
muS = M[ok].mean(0); _u, _s, VtS = np.linalg.svd(M[ok] - muS, full_matrices=False)
Pw = whiten(M, Dh, ok)
reps = collections.OrderedDict()
reps['autonomous'] = (z(((A202 - muA) @ VtA[:40].T)[keep]), 'Autonomous (CP, 40 PC)')
reps['spatial_pc'] = (z(((M - muS) @ VtS[:40].T)[keep]), 'Spatial, PC readout (40 PC)')
reps['spatial_white'] = (z((M @ Pw[:, :20])[keep]), 'Spatial, noise-whitened (20)')
# Each of the 5 fold models converges to its own output offset and scale, so without correction
# every gene's nearest neighbours are the genes its OWN model scored (k-NN fold purity = 1.000
# against a chance of 0.20, between/within-fold variance ratio 84). The fixed prediction basis
# pins the axes but not the calibration. Removing the per-fold offset and scale uses only the fold
# id, which is label-free, so it is a nuisance correction rather than leakage.
gfold_all = np.load(f'{VN}/dl_cache2/_basis.npz', allow_pickle=True)['gfold'].astype(int)
for a, ttl in (('cell', 'Learned per-cell (full data)'),
               ('joint', 'Learned joint neighbourhood')):
    p = f'{VN}/halfsplit_full_{a}.npz'
    if os.path.exists(p):
        Z = np.load(p, allow_pickle=True)
        Ma = 0.5 * ((Z['S0'] - Z['S0'][orm].mean(0, keepdims=True)) +
                    (Z['S1'] - Z['S1'][orm].mean(0, keepdims=True)))
        Mc = Ma.copy()
        for fo in range(5):
            m_ = (gfold_all == fo) & ok
            if m_.sum() >= 10:
                Mc[gfold_all == fo] = ((Ma[gfold_all == fo] - Ma[m_].mean(0)) /
                                       np.maximum(Ma[m_].std(0), 1e-9))
        reps[f'learned_{a}'] = (z(Mc[keep]), ttl + ', fold-normed')

import phate
cx = corum_map(gk)
lab_all = vn_modules.assign(genes)
lab = np.array([lab_all[g] for g in gk])
MODS = ['40S/60S ribosome', 'proteasome', 'spliceosome/snRNP', 'cullin-RING ligase',
        'replication', 'mitochondrial/OXPHOS', 'actin/Arp2/3', 'RNA Pol II']
MC = dict(zip(MODS, [C['s1'], C['s2'], C['s3'], C['s4'], C['s5'], C['s6'], C['s7'], C['s8']]))
print(f'{len(gk)} genes | {len(cx)} CORUM complexes >=3 members')

emb, pur = {}, {}
for nm, (X, ttl) in reps.items():
    op = phate.PHATE(n_components=2, knn=10, decay=40, n_jobs=8, verbose=0, random_state=0)
    emb[nm] = op.fit_transform(X)
    pur[nm] = dict(phate=float(knn_purity(emb[nm], cx, gk)[0]),
                   fullspace=float(knn_purity(X, cx, gk)[0]))
    print(f'  {nm:16s} PHATE purity {pur[nm]["phate"]:.4f} | full space {pur[nm]["fullspace"]:.4f}')
rng = np.random.default_rng(0)
chance = float(np.mean([knn_purity(rng.normal(size=(len(gk), 2)), cx, gk)[0] for _ in range(5)]))
print(f'  {"random":16s} PHATE purity {chance:.4f}  <- chance')

n = len(reps)
f = plt.figure(figsize=(4.1 * n + 2.6, 4.4))
gs = f.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.55], wspace=0.16)
for j, (nm, (X, ttl)) in enumerate(reps.items()):
    ax = f.add_subplot(gs[0, j]); P = emb[nm]
    o = lab == 'other'
    ax.scatter(P[o, 0], P[o, 1], s=3.5, c=C['mute'], alpha=.35, linewidths=0, zorder=1)
    for m in MODS:
        k = lab == m
        if k.any():
            ax.scatter(P[k, 0], P[k, 1], s=13, c=MC[m], alpha=.92, linewidths=.3,
                       edgecolors='white', zorder=3)
    ax.set_title(ttl, pad=8)
    ax.text(0.98, 0.02, f'CORUM purity {pur[nm]["phate"]:.4f}', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=9.5, color=C['ink2'], fontweight='bold')
    ax.set_xticks([]); ax.set_yticks([])
axl = f.add_subplot(gs[0, n]); axl.axis('off')
axl.legend(handles=[Line2D([], [], marker='o', ls='', ms=7, mfc=MC[m], mec='white',
                           label=f'{m}  ({int((lab==m).sum())})') for m in MODS] +
                   [Line2D([], [], marker='o', ls='', ms=6, mfc=C['mute'], mec='white',
                           label=f'other  ({int((lab=="other").sum())})')],
           loc='center left', frameon=False, title='functional module',
           title_fontproperties={'weight': 'bold', 'size': 10})
f.suptitle('Perturbation-level PHATE: linear readouts vs the learned models', x=0.012,
           ha='left', fontsize=13.5, fontweight='bold', y=1.03)
f.text(0.012, -0.06, f'Same {len(gk)} genes, same PHATE parameters (knn=10, decay=40, seed 0); only the '
       f'representation changes. CORUM k-NN purity (k=10), chance {chance:.4f}.\n'
       'The learned panels are fold-normalised: each of the 5 fold models converges to its own output '
       'offset and scale, and uncorrected that dominates everything (k-NN purity w.r.t. fold id = 1.000 '
       'vs 0.20 chance).\n'
       'After correction the learned readouts MATCH the whitened one on local neighbourhood purity and '
       'exceed it in their own feature space (0.038 vs 0.035) — yet lose badly on mAP (0.034 vs 0.054). '
       'Tight local\nclusters, worse global ranking: a 20-d readout whose non-gene-specific component '
       'distorts distances between distant genes, which is what mAP scores and k-NN purity does not.',
       ha='left', va='top', fontsize=9, color=C['ink2'])
for ext in ('svg', 'png'):
    f.savefig(f'{OUT}/phate_learned_vs_linear.{ext}', dpi=220, bbox_inches='tight')
plt.close(f)
np.savez(f'{VN}/phate_learned.npz', genes=gk, lab=lab,
         **{f'phate_{k}': v for k, v in emb.items()})
json.dump(dict(purity=pur, chance=chance), open(f'{VN}/phate_learned.json', 'w'), indent=1)
print(f'\nwrote {OUT}/phate_learned_vs_linear.svg/.png')
