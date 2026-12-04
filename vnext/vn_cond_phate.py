"""vNext -- PHATE maps of the per-gene contrast vectors, coloured by what the effect IS.

A PHATE of genes laid out by their CONTRAST (not by their raw profiles) answers a different
question from a hit list: neighbours in this map are genes whose perturbation produces the same
KIND of change, whether or not either is called significant. That is the "how are they different"
view -- the hit list is the "whether".

Both contrasts are embedded: the autonomous effect (what the perturbation does to its own cell)
and the sender effect (what it does to its neighbours). They are NOT the same map, and the
colouring makes the difference legible: each gene is coloured by the facet its effect is
enriched in, so a region of the map reads as a mechanism rather than as a cluster id.

Signal is the mean of the two disjoint training halves, as in vn_cond_interpret.py, so nothing
here is inflated by shared training data.

usage: vn_cond_phate.py [arch]
"""
import os, sys, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import phate

VN = '/mnt/SPATIAL/vnext'
FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
os.makedirs(FIG, exist_ok=True)
t0 = time.time()
OUT = {}

for WHICH in ('d_self', 'd_nbr'):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    m = z['m']; called = z['called']; mag = z['mag']
    # ONLY genes whose direction is measurable. Unit-normalising a contrast that is mostly noise
    # returns a random direction on the sphere, so embedding all 5,021 genes buries the ~500 with
    # real signal under ~4,500 random unit vectors and the map is a featureless blob -- which is
    # what the first version of this figure showed. Gate on whole-contrast SNR first.
    snr = (SIG ** 2).sum(1) / np.maximum((z['noise'].astype(np.float64) ** 2).sum(1), 1e-12)
    idx = np.where(m & (snr >= SNRMIN))[0]
    X = SIG[idx]
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    Xd = X / np.maximum(nrm, 1e-12)
    op = phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8, random_state=0, verbose=0)
    Y = op.fit_transform(Xd)
    # with a participation ratio near 3, a linear 2-D view may be the more honest picture;
    # both are drawn so the reader can see whether PHATE added anything
    Xc = Xd - Xd.mean(0)
    EVp = np.linalg.eigh(np.cov(Xc.T))[1][:, ::-1][:, :2]
    Yp = Xc @ EVp
    print(f'{WHICH}: {len(idx):,} genes pass SNR>={SNRMIN} of {int(m.sum()):,} '
          f'[{time.time()-t0:.0f}s]', flush=True)

    chan = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']
    E = np.stack([z[f'exc_channel_{c}'][idx] for c in chan], 1)
    dom = np.argmax(E, 1)
    cls = ['level', 'spread', 'position', 'shape', 'coloc', 'foci']
    Ec = np.stack([z[f'exc_class_{c}'][idx] for c in cls], 1)
    domc = np.argmax(Ec, 1)
    OUT[WHICH] = dict(genes=genes[idx], xy=Y, pca=Yp, dom_channel=np.array(chan)[dom],
                      dom_class=np.array(cls)[domc], called=called[idx], mag=mag[idx])

    fig, ax = plt.subplots(1, 4, figsize=(25, 6))
    pal = plt.get_cmap('tab10')
    for a, (lab, grp, names) in zip(ax[:2], [('dominant channel', dom, chan),
                                             ('dominant feature class', domc, cls)]):
        for k, nm in enumerate(names):
            s = grp == k
            a.scatter(Y[s, 0], Y[s, 1], s=10, alpha=.55, color=pal(k), label=f'{nm} ({s.sum()})',
                      linewidths=0)
        a.set_title(f'{WHICH} — {lab}', fontsize=12)
        a.legend(markerscale=3, fontsize=8, frameon=False, loc='best')
    for k, nm in enumerate(chan):
        sP = dom == k
        ax[3].scatter(Yp[sP, 0], Yp[sP, 1], s=8, alpha=.7, color=pal(k), linewidths=0, label=nm)
    ax[3].set_title(f'{WHICH} \u2014 linear PC1/PC2, same genes', fontsize=12)
    ax[3].legend(markerscale=2, fontsize=8, frameon=False)
    c = ax[2].scatter(Y[:, 0], Y[:, 1], s=14, c=np.log10(np.maximum(mag[idx], 1e-6)),
                      cmap='viridis', alpha=.7, linewidths=0)
    hit = called[idx]
    ax[2].scatter(Y[hit, 0], Y[hit, 1], s=34, facecolors='none', edgecolors='k', linewidths=.4)
    ax[2].set_title(f'{WHICH} — log10 effect magnitude (circled = top-decile SNR)', fontsize=12)
    plt.colorbar(c, ax=ax[2], shrink=.8)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
        a.set_xlabel('PHATE 1'); a.set_ylabel('PHATE 2')
    plt.tight_layout()
    plt.savefig(f'{FIG}/phate_{ARCH}_{WHICH}.png', dpi=150)
    plt.close()
    print(f'   wrote {FIG}/phate_{ARCH}_{WHICH}.png', flush=True)

# Do the two maps place genes together? Only on the genes present in BOTH maps -- the two
# contrasts pass the SNR gate in very different numbers, so the sets are not the same.
from scipy.spatial import cKDTree
common = sorted(set(OUT['d_self']['genes']) & set(OUT['d_nbr']['genes']))
if len(common) >= 60:
    K = 25
    ps = {g: i for i, g in enumerate(OUT['d_self']['genes'])}
    pn = {g: i for i, g in enumerate(OUT['d_nbr']['genes'])}
    Ys = OUT['d_self']['xy'][[ps[g] for g in common]]
    Yn = OUT['d_nbr']['xy'][[pn[g] for g in common]]
    ns = cKDTree(Ys).query(Ys, k=K + 1)[1][:, 1:]
    nn = cKDTree(Yn).query(Yn, k=K + 1)[1][:, 1:]
    ov = np.array([len(set(a) & set(b)) / K for a, b in zip(ns, nn)])
    exp = K / (len(common) - 1)
    print(f'\n{len(common)} genes have measurable signal in BOTH contrasts')
    print(f'  mean {K}-NN overlap between the autonomous map and the sender map: {ov.mean():.3f}')
    print(f'  random expectation {exp:.3f}  =>  {ov.mean()/max(exp,1e-9):.2f}x')
    print(f'  {100*(ov==0).mean():.0f}% of them share NO neighbour between the two maps')
else:
    ov = np.zeros(0)
    print(f'\nonly {len(common)} genes in both maps -- overlap not computed')

np.savez(f'{VN}/cond_phate_{ARCH}.npz',
         **{f'{w}_{k}': v for w, d in OUT.items() for k, v in d.items()}, knn_overlap=ov)
print(f'\nwrote {VN}/cond_phate_{ARCH}.npz [{time.time()-t0:.0f}s]')
