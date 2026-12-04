"""vNext -- alpha titration for the contrast maps, scored and shown.

alpha controls how much effect MAGNITUDE the embedding keeps:

    x_alpha(g) = unit(d_g) * (||d_g|| / median||d||) ** alpha

alpha 0 is pure direction, alpha 1 the raw contrast. The earlier sweep picked 0.15 / 0.30 from a
coarse grid on one score. This titrates finely through the region that matters and draws every
step, so the choice can be made on the picture as well as the number -- the two do not have to
agree, and when they disagree that is worth seeing rather than averaging away.

Scored per step: CORUM complexes landing tighter than size-matched random sets (the biological
check, independent of everything upstream) and 15-NN preservation from the original 192-d space.

usage: vn_cond_titrate.py [arch] [snrmin]
"""
import os, sys, json, time, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
import phate, umap

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
# alpha > 1 AMPLIFIES magnitude beyond the raw contrast, stretching strong genes further from
# weak ones. Worth running: it tests whether the CORUM collapse saturates or keeps going, and
# whether kNN preservation keeps RISING as the map becomes less useful -- which would show
# that neighbour preservation alone cannot pick alpha.
ALPHAS = [float(x) for x in os.environ.get('ALPHAS', '0,0.25,0.5,1,1.5,2,3').split(',')]
CHAN = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']
COL = ['#2F6FD0', '#E8A33D', '#3FA06B', '#D94F3D', '#8B6BB7', '#8494A8']
K, NPERM = 15, 150
TAG = os.environ.get('TAG', '')
# PHATE and UMAP answer alpha very differently, so the titration is run per method
# rather than assuming a choice made with one transfers to the other.
METHOD = os.environ.get('METHOD', 'phate').lower()
def embed(V):
    if METHOD == 'umap':
        return umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                         metric='euclidean', random_state=0).fit_transform(V)
    return phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8,
                       random_state=0, verbose=0).fit_transform(V)
t0 = time.time()

CX = collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',
          encoding='utf-8', errors='replace') as fh:
    hdr = fh.readline().rstrip('\n').split('\t')
    ci = [i for i, h in enumerate(hdr) if 'Gene name' in h][0]
    ni = [i for i, h in enumerate(hdr) if h.lower().startswith('complexname')][0]
    for ln in fh:
        f = ln.rstrip('\n').split('\t')
        if len(f) > max(ci, ni):
            for g in f[ci].replace(' ', '').split(';'):
                if g: CX[f[ni]].add(g)

plt.rcParams.update({'font.size': 11, 'axes.edgecolor': '#C9D0D9', 'axes.linewidth': 0.8})
fig, AX = plt.subplots(2, len(ALPHAS), figsize=(3.05 * len(ALPHAS), 6.9))
RES = {}
for r, WHICH in enumerate(('d_self', 'd_nbr')):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    idx = np.where(m & (snr >= SNRMIN))[0]
    g = genes[idx]; X = SIG[idx]; n = len(idx)
    mag = np.linalg.norm(X, axis=1); rel = mag / np.median(mag)
    U = X / np.maximum(mag[:, None], 1e-12)
    dom = np.argmax(np.stack([z[f'exc_channel_{c}'][idx] for c in CHAN], 1), 1)
    gi = {x: i for i, x in enumerate(g)}
    print(f'\n{WHICH}: {n:,} genes', flush=True)
    for c, a in enumerate(ALPHAS):
        V = U * (rel[:, None] ** a)
        Y = embed(V)
        nn_hi = cKDTree(V).query(V, k=K + 1)[1][:, 1:]
        nn_lo = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
        keep = np.mean([len(set(p) & set(q)) / K for p, q in zip(nn_hi, nn_lo)])
        Dlo = squareform(pdist(Y)); rng = np.random.default_rng(1); pv = []
        for cname, mem in CX.items():
            mm = [gi[x] for x in mem if x in gi]
            if len(mm) < 4: continue
            obs = Dlo[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
            null = np.array([Dlo[np.ix_(q, q)][np.triu_indices(len(mm), 1)].mean()
                             for q in (rng.choice(n, len(mm), replace=False)
                                       for _ in range(NPERM))])
            pv.append((1 + (null <= obs).sum()) / (NPERM + 1))
        pv = np.array(pv); srt = np.sort(pv); M = len(pv)
        sig = srt <= 0.05 * np.arange(1, M + 1) / M
        thr = srt[np.max(np.where(sig)[0])] if sig.any() else 0.0
        ns = int((pv <= thr).sum())
        RES[f'{WHICH}|{a}'] = dict(corum=ns, tested=M, knn=float(keep), n=n)
        ax = AX[r, c]
        for k_, cc in enumerate(COL):
            s = dom == k_
            ax.scatter(Y[s, 0], Y[s, 1], s=5.5, c=cc, alpha=.78, linewidths=0, rasterized=True)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_title(f'$\\alpha$ = {a:g}', fontsize=13, fontweight='bold', pad=7,
                     color='#10203A')
        ax.text(.5, -.055, f'CORUM {ns}/{M}   kNN {keep:.2f}', transform=ax.transAxes,
                ha='center', va='top', fontsize=10, color='#5A6B80')
        if c == 0:
            ax.set_ylabel(('autonomous' if WHICH == 'd_self' else 'neighbour') +
                          f'\n{n:,} genes', fontsize=13, fontweight='bold', color='#10203A')
        print(f'  alpha {a:4.2f}  CORUM {ns:4d}/{M}  kNN {keep:.3f}  [{time.time()-t0:.0f}s]',
              flush=True)

fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=8, mfc=c, mec='none', label=l)
                    for l, c in zip(CHAN, COL)],
           loc='lower center', ncol=6, frameon=False, fontsize=12, bbox_to_anchor=(.5, -.004))
fig.suptitle(f'How much effect magnitude should the map keep?  ({METHOD.upper()})',
             fontsize=17, fontweight='bold', color='#10203A', y=.99)
plt.tight_layout(rect=[0, .045, 1, .965])
plt.savefig(f'{FIG}/titration_alpha_{ARCH}{TAG}.png', dpi=170)
json.dump(RES, open(f'{VN}/cond_titration_{ARCH}{TAG}.json', 'w'), indent=1, default=float)
print(f'\nwrote {FIG}/titration_alpha_{ARCH}.png [{time.time()-t0:.0f}s]')
