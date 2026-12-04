"""vNext -- the presentation figure: PHATE at alpha = 0, labels that do not collide.

alpha = 0 is what the titration chose, on both the CORUM score (monotone decreasing in alpha:
162 -> 0 for the autonomous contrast, 41 -> 0 for the sender) and the picture, which collapses
from a filled manifold into a crowded core with thin spokes as magnitude comes back. The 0.15 /
0.30 used earlier came from the UMAP sweep and do not transfer to PHATE.

Labels: only the genes whose DIRECTION is distinguishable from magnitude-matched peers are named,
and they are placed by simple iterative repulsion against each other and against the point cloud,
with a leader line back to the point. The previous version let them pile up, which made the one
part of the figure that carries gene-level meaning the least readable part of it.

usage: vn_cond_maps_final.py [arch]
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import phate

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN, ALPHA = 2.0, 0.0
CHAN = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']
COL = ['#2F6FD0', '#E8A33D', '#3FA06B', '#D94F3D', '#8B6BB7', '#8494A8']
t0 = time.time()


def repel(px, py, w, h, xlim, ylim, iters=320):
    """push labels apart and off the cloud; px,py are anchor points in data units"""
    lx, ly = px.copy(), py.copy() + h * 1.1
    for _ in range(iters):
        moved = False
        for i in range(len(lx)):
            dx = dy = 0.0
            for j in range(len(lx)):
                if i == j: continue
                ox, oy = lx[i] - lx[j], ly[i] - ly[j]
                if abs(ox) < w[i] / 2 + w[j] / 2 and abs(oy) < h * 1.15:
                    dx += np.sign(ox or 1) * (w[i] / 2 + w[j] / 2 - abs(ox)) * 0.22
                    dy += np.sign(oy or 1) * (h * 1.15 - abs(oy)) * 0.5
                    moved = True
            lx[i] += dx; ly[i] += dy
        if not moved: break
    lx = np.clip(lx, xlim[0] + w / 2, xlim[1] - w / 2)
    ly = np.clip(ly, ylim[0] + h, ylim[1] - h)
    return lx, ly


plt.rcParams.update({'font.size': 12, 'axes.edgecolor': '#C9D0D9', 'axes.linewidth': 0.9})
fig, AX = plt.subplots(1, 2, figsize=(19.5, 9.4))
for c, (WHICH, nice) in enumerate((('d_self', 'Autonomous effect — what the perturbation does to its own cell'),
                                   ('d_nbr', 'Neighbour effect — what that cell does to the cells touching it'))):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    idx = np.where(m)[0]; hi = snr[idx] >= SNRMIN if WHICH == 'd_nbr' else np.ones(len(idx), bool)
    if WHICH != 'd_nbr': idx = idx[hi]; hi = np.ones(len(idx), bool)
    g = genes[idx]; X = SIG[idx]; n = len(idx)
    mag = np.linalg.norm(X, axis=1)
    V = X / np.maximum(mag[:, None], 1e-12)
    Y = phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8,
                    random_state=0, verbose=0).fit_transform(V)
    dom = np.argmax(np.stack([z[f'exc_channel_{c_}'][idx] for c_ in CHAN], 1), 1)
    named = np.where(z['called'][idx] & (z['pv_dir'][idx] <= 0.05))[0]
    ax = AX[c]
    for k_, cc in enumerate(COL):
        s = dom == k_
        ax.scatter(Y[s & ~hi, 0], Y[s & ~hi, 1], s=11, c=cc, alpha=.28, linewidths=0, rasterized=True)
        ax.scatter(Y[s & hi, 0], Y[s & hi, 1], s=13, c=cc, alpha=.62, linewidths=0, rasterized=True,
                   label=f'{CHAN[k_]} ({int(s.sum())})')
    ax.scatter(Y[named, 0], Y[named, 1], s=58, facecolors='none', edgecolors='#10203A',
               linewidths=1.15, zorder=4)
    xr = Y[:, 0].max() - Y[:, 0].min(); yr = Y[:, 1].max() - Y[:, 1].min()
    pad = 0.14
    xlim = (Y[:, 0].min() - pad * xr, Y[:, 0].max() + pad * xr)
    ylim = (Y[:, 1].min() - pad * yr, Y[:, 1].max() + pad * yr)
    wid = np.array([len(g[i]) * 0.0135 * xr for i in named])
    hgt = 0.030 * yr
    lx, ly = repel(Y[named, 0], Y[named, 1], wid, hgt, xlim, ylim)
    for i, gi_ in enumerate(named):
        ax.annotate(g[gi_], (Y[gi_, 0], Y[gi_, 1]), xytext=(lx[i], ly[i]),
                    textcoords='data', ha='center', va='center', fontsize=10.5,
                    fontweight='bold', color='#10203A', zorder=6,
                    bbox=dict(boxstyle='round,pad=0.16', fc='#FFFFFFE0', ec='none'),
                    arrowprops=dict(arrowstyle='-', color='#8494A8', lw=0.75,
                                    shrinkA=0, shrinkB=3))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(nice, fontsize=15, fontweight='bold', color='#10203A', pad=12)
    ax.text(.5, -.035, (f'{n:,} genes, all scored ({int(hi.sum()):,} with SNR >= 2 drawn solid)   ·   ' if WHICH == 'd_nbr' else f'{n:,} genes with a measurable direction   ·   ') + 
                       f'{len(named)} named: direction distinguishable from magnitude-matched peers',
            transform=ax.transAxes, ha='center', va='top', fontsize=11.5, color='#5A6B80')
    ax.legend(markerscale=2.1, fontsize=11, frameon=False, loc='upper left',
              handletextpad=.25, labelspacing=.3)
    print(f'{WHICH}: {n:,} genes, {len(named)} named [{time.time()-t0:.0f}s]', flush=True)

fig.suptitle('Perturbations placed by the direction of their effect  (PHATE, $\\alpha$ = 0)',
             fontsize=19, fontweight='bold', color='#10203A', y=.985)
plt.tight_layout(rect=[0, .025, 1, .95])
plt.savefig(f'{FIG}/maps_final_{ARCH}_allgenes.png', dpi=170)
print(f'wrote {FIG}/maps_final_{ARCH}_allgenes.png [{time.time()-t0:.0f}s]')
