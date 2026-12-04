"""vNext -- how much of the embedding's structure is effect MAGNITUDE?

The maps in vn_cond_embed.py unit-normalise every contrast, so they show which KIND of phenotype a
perturbation produces and deliberately discard how big it is. They came out as rings, and the
striking hub-and-spokes structure of the project's earlier PHATEs was gone. The earlier maps
(vn_sp_phate.py) embedded profiles WITH magnitude.

That suggests the familiar structure is largely magnitude -- a dense core of weak genes with arms
of strong ones -- rather than a rich taxonomy of phenotypes. This checks it, because the
distinction decides what the picture is evidence for:

  if CORUM complexes cohere only WITH magnitude, the map is grouping genes by "all strong",
  which the hit list already says;
  if they cohere WITHOUT it too, the complexes genuinely share a DIRECTION, which is a claim
  about mechanism.

Both versions are embedded identically and scored identically: correlation of embedded position
with log magnitude, k-NN preservation, and CORUM coherence against size-matched random sets.

usage: vn_cond_magstruct.py [arch] [snrmin]
"""
import os, sys, json, time, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
import phate, umap

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
K = 15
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

RES = {}
for WHICH in ('d_self', 'd_nbr'):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    idx = np.where(m & (snr >= SNRMIN))[0]
    g = genes[idx]; X = SIG[idx]; n = len(idx)
    mag = np.linalg.norm(X, axis=1)
    VER = {'with magnitude': X, 'direction only': X / np.maximum(mag[:, None], 1e-12)}
    gi = {x: i for i, x in enumerate(g)}
    print(f'\n{"="*96}\n{WHICH}: {n:,} genes', flush=True)
    print(f'  {"version":16s}{"method":7s}{"r(pos, log mag)":>17}{"kNN kept":>10}'
          f'{"CORUM sig":>12}', flush=True)
    print('  ' + '-' * 62)
    RES[WHICH] = {}
    FIGS = {}
    for vname, V in VER.items():
        Vc = V - V.mean(0)
        EVv = np.linalg.eigh(np.cov(Vc.T))[1][:, ::-1][:, :2]
        E = {'PCA': Vc @ EVv,
             'PHATE': phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8,
                                  random_state=0, verbose=0).fit_transform(V),
             'UMAP': umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                               metric='euclidean', random_state=0).fit_transform(V)}
        nn_hi = cKDTree(V).query(V, k=K + 1)[1][:, 1:]
        for nm, Y in E.items():
            rad = np.linalg.norm(Y - Y.mean(0), axis=1)
            rmag = abs(stats.spearmanr(rad, np.log10(np.maximum(mag, 1e-9)))[0])
            nn_lo = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
            keep = np.mean([len(set(a) & set(b)) / K for a, b in zip(nn_hi, nn_lo)])
            Dlo = squareform(pdist(Y)); rng = np.random.default_rng(1)
            pv = []
            for cname, mem in CX.items():
                mm = [gi[x] for x in mem if x in gi]
                if len(mm) < 4: continue
                obs = Dlo[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
                null = np.array([Dlo[np.ix_(r, r)][np.triu_indices(len(mm), 1)].mean()
                                 for r in (rng.choice(n, len(mm), replace=False)
                                           for _ in range(200))])
                pv.append((1 + (null <= obs).sum()) / 201)
            pv = np.array(pv); srt = np.sort(pv); M = len(pv)
            sig = srt <= 0.05 * np.arange(1, M + 1) / M
            thr = srt[np.max(np.where(sig)[0])] if sig.any() else 0.0
            RES[WHICH][f'{vname}|{nm}'] = dict(r_mag=float(rmag), knn=float(keep),
                                               corum=int((pv <= thr).sum()), tested=M)
            print(f'  {vname:16s}{nm:7s}{rmag:>17.3f}{keep:>10.3f}'
                  f'{f"{int((pv<=thr).sum())}/{M}":>12}', flush=True)
            FIGS[f'{vname}|{nm}'] = Y

    fig, ax = plt.subplots(2, 3, figsize=(19, 11))
    lm = np.log10(np.maximum(mag, 1e-9))
    for r, vname in enumerate(VER):
        for c, nm in enumerate(('PCA', 'PHATE', 'UMAP')):
            Y = FIGS[f'{vname}|{nm}']; a = ax[r, c]
            s = a.scatter(Y[:, 0], Y[:, 1], s=7, c=lm, cmap='viridis', alpha=.75, linewidths=0)
            k = RES[WHICH][f'{vname}|{nm}']
            a.set_title(f'{vname} — {nm}\nr(radius, log mag)={k["r_mag"]:.2f}   '
                        f'kNN {k["knn"]:.2f}   CORUM {k["corum"]}/{k["tested"]}', fontsize=10)
            a.set_xticks([]); a.set_yticks([])
    fig.colorbar(s, ax=ax, shrink=.5, label='log10 effect magnitude')
    fig.suptitle(f'{WHICH}: the familiar structure is effect magnitude', fontsize=13)
    plt.savefig(f'{FIG}/magstruct_{ARCH}_{WHICH}.png', dpi=140, bbox_inches='tight'); plt.close()
    print(f'  wrote {FIG}/magstruct_{ARCH}_{WHICH}.png', flush=True)

json.dump(RES, open(f'{VN}/cond_magstruct_{ARCH}.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_magstruct_{ARCH}.json [{time.time()-t0:.0f}s]')
