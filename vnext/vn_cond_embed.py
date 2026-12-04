"""vNext -- PHATE vs UMAP vs PCA on the contrast directions, scored rather than eyeballed.

Three 2-D views of the same per-gene contrast directions. Choosing between them by eye rewards
whichever one draws the crispest shapes, and both PHATE and UMAP will draw crisp shapes out of
noise -- the first PHATE of these data returned a confident-looking blob built almost entirely
from unit-normalised noise vectors. So both are scored:

  NEIGHBOUR PRESERVATION -- of each gene's k nearest neighbours in the original 192-d direction
  space, what fraction survive in the 2-D embedding. This asks whether the picture is a faithful
  summary of the space or a new shape invented by the algorithm.

  CORUM COHERENCE -- do members of a protein complex land near each other? Scored as the complex's
  mean pairwise embedded distance against 200 size-matched random gene sets. This is the
  biologically meaningful test and it is independent of the features: nothing in the pipeline
  knows about complexes.

An embedding can win one and lose the other. High neighbour preservation with no CORUM signal
means a faithful map of a space with no complex structure in it; the reverse means the algorithm
is imposing groups.

usage: vn_cond_embed.py [arch] [snrmin]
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

VN = '/mnt/SPATIAL/vnext'
FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
K = 15
os.makedirs(FIG, exist_ok=True)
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
    g = genes[idx]
    X = SIG[idx]
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n = len(idx)
    print(f'\n{"="*92}\n{WHICH}: {n:,} genes with SNR >= {SNRMIN}', flush=True)

    Xc = X - X.mean(0)
    EV = np.linalg.eigh(np.cov(Xc.T))[1][:, ::-1][:, :2]
    E = {'PCA': Xc @ EV,
         'PHATE': phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8,
                              random_state=0, verbose=0).fit_transform(X),
         'UMAP': umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric='cosine',
                           random_state=0).fit_transform(X)}
    print(f'  embedded [{time.time()-t0:.0f}s]', flush=True)

    nn_hi = cKDTree(X).query(X, k=K + 1)[1][:, 1:]
    Dhi = squareform(pdist(X))
    sub = np.random.default_rng(0).choice(n, min(n, 900), replace=False)
    dhi = squareform(Dhi[np.ix_(sub, sub)], checks=False)

    print(f'\n  {"method":8s}{"kNN kept":>11}{"vs random":>11}{"dist rho":>11}'
          f'{"CORUM complexes tighter than random (q<0.05)":>48}')
    print('  ' + '-' * 88)
    RES[WHICH] = {}
    for nm, Y in E.items():
        nn_lo = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
        keep = np.mean([len(set(a) & set(b)) / K for a, b in zip(nn_hi, nn_lo)])
        rnd = K / (n - 1)
        dlo = squareform(squareform(pdist(Y))[np.ix_(sub, sub)], checks=False)
        rho = stats.spearmanr(dhi, dlo)[0]
        # CORUM coherence in this embedding
        gi = {x: i for i, x in enumerate(g)}
        Dlo = squareform(pdist(Y))
        rng = np.random.default_rng(1)
        pv, names = [], []
        for cname, mem in CX.items():
            mm = [gi[x] for x in mem if x in gi]
            if len(mm) < 4: continue
            obs = Dlo[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
            null = np.array([Dlo[np.ix_(r, r)][np.triu_indices(len(mm), 1)].mean()
                             for r in (rng.choice(n, len(mm), replace=False) for _ in range(200))])
            pv.append((1 + (null <= obs).sum()) / 201); names.append(cname)
        pv = np.array(pv)
        srt = np.sort(pv); M = len(pv)
        sig = srt <= 0.05 * np.arange(1, M + 1) / M
        thr = srt[np.max(np.where(sig)[0])] if sig.any() else 0.0
        nsig = int((pv <= thr).sum())
        RES[WHICH][nm] = dict(knn_kept=float(keep), knn_random=float(rnd),
                              dist_rho=float(rho), corum_tested=M, corum_sig=nsig,
                              top=[names[i] for i in np.argsort(pv)[:4]])
        print(f'  {nm:8s}{keep:>11.3f}{keep/rnd:>10.1f}x{rho:>11.3f}'
              f'{f"{nsig} of {M}":>48}')
    for nm in E:
        print(f'    {nm:6s} tightest: ' + '; '.join(x[:44] for x in RES[WHICH][nm]['top'][:3]))

    chan = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']
    dom = np.argmax(np.stack([z[f'exc_channel_{c}'][idx] for c in chan], 1), 1)
    fig, ax = plt.subplots(1, 3, figsize=(19, 6))
    pal = plt.get_cmap('tab10')
    for a, (nm, Y) in zip(ax, E.items()):
        for k, c in enumerate(chan):
            s = dom == k
            a.scatter(Y[s, 0], Y[s, 1], s=9, alpha=.65, color=pal(k), linewidths=0,
                      label=f'{c} ({s.sum()})')
        r = RES[WHICH][nm]
        a.set_title(f'{WHICH} — {nm}   kNN kept {r["knn_kept"]:.2f}, '
                    f'CORUM {r["corum_sig"]}/{r["corum_tested"]}', fontsize=11)
        a.set_xticks([]); a.set_yticks([])
        a.legend(markerscale=2, fontsize=8, frameon=False, loc='best')
    plt.tight_layout(); plt.savefig(f'{FIG}/embed_{ARCH}_{WHICH}.png', dpi=150); plt.close()
    print(f'  wrote {FIG}/embed_{ARCH}_{WHICH}.png', flush=True)

json.dump(RES, open(f'{VN}/cond_embed_{ARCH}.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_embed_{ARCH}.json [{time.time()-t0:.0f}s]')
