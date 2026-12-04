"""vNext -- the final maps, at the alpha and gate the sweep chose.

alpha and the SNR gate are set by vn_cond_alpha.py, not by eye: alpha 0.15 for the autonomous
contrast (CORUM peak) and 0.30 for the sender contrast (ties the CORUM max while winning
neighbour preservation and panel occupancy). The gate is SNR >= 2 rather than 4 -- that is what
actually fixes the threadbare scatter, admitting 4,291 and 1,374 genes against 3,262 and 367.
Partial magnitude does NOT fill the panel; it empties it, by flinging a few very strong genes to
the edges and compressing the rest.

Each panel shows the same points twice over: a hexbin density underneath, so the crowded core
reads as crowded rather than as a smear of overplotted dots, and the genes themselves on top.
Genes whose DIRECTION is distinguishable from magnitude-matched peers are labelled -- those are
the ones for which "this perturbation does X" is a supportable sentence.

usage: vn_cond_maps.py [arch]
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN, BEST = 2.0, {'d_self': 0.15, 'd_nbr': 0.3}
A = np.load(f'{VN}/cond_alpha_{ARCH}.npz', allow_pickle=True)
CHAN = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']

fig, ax = plt.subplots(2, 2, figsize=(17, 15))
for r, WHICH in enumerate(('d_self', 'd_nbr')):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    idx = np.where(m & (snr >= SNRMIN))[0]
    g = genes[idx]
    Y = A[f'{WHICH}_a{BEST[WHICH]}']
    assert len(Y) == len(idx), (len(Y), len(idx))
    dom = np.argmax(np.stack([z[f'exc_channel_{c}'][idx] for c in CHAN], 1), 1)
    named = z['called'][idx] & (z['pv_dir'][idx] <= 0.05)

    a0 = ax[r, 0]
    hb = a0.hexbin(Y[:, 0], Y[:, 1], gridsize=48, cmap='Blues', mincnt=1, linewidths=0)
    plt.colorbar(hb, ax=a0, shrink=.7, label='genes per cell')
    a0.set_title(f'{WHICH}  —  density of {len(idx):,} genes '
                 f'(SNR≥2, α={BEST[WHICH]})', fontsize=12)

    a1 = ax[r, 1]
    a1.hexbin(Y[:, 0], Y[:, 1], gridsize=48, cmap='Greys', mincnt=1, alpha=.30, linewidths=0)
    pal = plt.get_cmap('tab10')
    for k, c in enumerate(CHAN):
        s = dom == k
        a1.scatter(Y[s, 0], Y[s, 1], s=16, alpha=.8, color=pal(k), linewidths=0,
                   label=f'{c} ({int(s.sum())})')
    a1.scatter(Y[named, 0], Y[named, 1], s=62, facecolors='none', edgecolors='k', linewidths=.9)
    for i in np.where(named)[0]:
        a1.annotate(g[i], (Y[i, 0], Y[i, 1]), fontsize=7.5, alpha=.95,
                    xytext=(4, 3), textcoords='offset points')
    a1.legend(markerscale=2, fontsize=9, frameon=False, loc='best')
    a1.set_title(f'{WHICH}  —  dominant channel; circled+named = direction distinguishable '
                 f'from magnitude-matched peers ({int(named.sum())})', fontsize=11)
    for a in (a0, a1):
        a.set_xticks([]); a.set_yticks([])
        a.set_xlabel('UMAP 1'); a.set_ylabel('UMAP 2')
    print(f'{WHICH}: {len(idx):,} genes, {int(named.sum())} direction-specific', flush=True)

plt.tight_layout()
plt.savefig(f'{FIG}/maps_{ARCH}.png', dpi=140)
print(f'wrote {FIG}/maps_{ARCH}.png')
