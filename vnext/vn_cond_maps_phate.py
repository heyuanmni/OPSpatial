"""vNext -- the final maps drawn with PHATE instead of UMAP, scored at the SAME settings.

The published comparison of PHATE, UMAP and PCA was run at SNR >= 4 on unit-normalised contrasts
(alpha = 0). The maps actually shipped use alpha 0.15 / 0.30 and SNR >= 2, which is a different
regime: more genes, and some magnitude restored. A method chosen under one setting does not
automatically win under another, so both are recomputed and scored here before either is drawn.

Scored on the two things that matter and can disagree: how many of each gene's 15 nearest
neighbours in the original 192-d space survive in 2-D, and whether CORUM complexes land together
against size-matched random sets. Neither is a look.

usage: vn_cond_maps_phate.py [arch]
"""
import os, sys, json, time, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
import phate, umap

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN, BEST = 2.0, {'d_self': 0.15, 'd_nbr': 0.3}
CHAN = ['dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc']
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

SCORE, XY, META = {}, {}, {}
for WHICH in ('d_self', 'd_nbr'):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    idx = np.where(m & (snr >= SNRMIN))[0]
    g = genes[idx]; X = SIG[idx]; n = len(idx)
    mag = np.linalg.norm(X, axis=1); rel = mag / np.median(mag)
    a = BEST[WHICH]
    V = (X / np.maximum(mag[:, None], 1e-12)) * (rel[:, None] ** a)
    gi = {x: i for i, x in enumerate(g)}
    dom = np.argmax(np.stack([z[f'exc_channel_{c}'][idx] for c in CHAN], 1), 1)
    named = z['called'][idx] & (z['pv_dir'][idx] <= 0.05)
    META[WHICH] = (g, dom, named, n)
    nn_hi = cKDTree(V).query(V, k=K + 1)[1][:, 1:]
    print(f'\n{WHICH}: {n:,} genes, alpha {a}  [{time.time()-t0:.0f}s]', flush=True)
    print(f'  {"method":8s}{"kNN kept":>11}{"CORUM tighter than random":>29}', flush=True)
    print('  ' + '-' * 48)
    for nm, Y in (('PHATE', phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8,
                                        random_state=0, verbose=0).fit_transform(V)),
                  ('UMAP', umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                                     metric='euclidean', random_state=0).fit_transform(V))):
        nn_lo = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
        keep = np.mean([len(set(p) & set(q)) / K for p, q in zip(nn_hi, nn_lo)])
        Dlo = squareform(pdist(Y)); rng = np.random.default_rng(1); pv = []
        for cname, mem in CX.items():
            mm = [gi[x] for x in mem if x in gi]
            if len(mm) < 4: continue
            obs = Dlo[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
            null = np.array([Dlo[np.ix_(r, r)][np.triu_indices(len(mm), 1)].mean()
                             for r in (rng.choice(n, len(mm), replace=False) for _ in range(200))])
            pv.append((1 + (null <= obs).sum()) / 201)
        pv = np.array(pv); srt = np.sort(pv); M = len(pv)
        sig = srt <= 0.05 * np.arange(1, M + 1) / M
        thr = srt[np.max(np.where(sig)[0])] if sig.any() else 0.0
        ns = int((pv <= thr).sum())
        SCORE[f'{WHICH}|{nm}'] = dict(knn=float(keep), corum=ns, tested=M)
        XY[f'{WHICH}|{nm}'] = Y
        print(f'  {nm:8s}{keep:>11.3f}{f"{ns} of {M}":>29}', flush=True)

fig, ax = plt.subplots(2, 2, figsize=(17, 15))
for r, WHICH in enumerate(('d_self', 'd_nbr')):
    g, dom, named, n = META[WHICH]
    Y = XY[f'{WHICH}|PHATE']; s = SCORE[f'{WHICH}|PHATE']
    a0 = ax[r, 0]
    hb = a0.hexbin(Y[:, 0], Y[:, 1], gridsize=48, cmap='Blues', mincnt=1, linewidths=0)
    plt.colorbar(hb, ax=a0, shrink=.7, label='genes per cell')
    a0.set_title(f'{WHICH}  —  PHATE density of {n:,} genes '
                 f'(SNR≥2, α={BEST[WHICH]})', fontsize=12)
    a1 = ax[r, 1]
    a1.hexbin(Y[:, 0], Y[:, 1], gridsize=48, cmap='Greys', mincnt=1, alpha=.30, linewidths=0)
    pal = plt.get_cmap('tab10')
    for k, c in enumerate(CHAN):
        sel = dom == k
        a1.scatter(Y[sel, 0], Y[sel, 1], s=16, alpha=.8, color=pal(k), linewidths=0,
                   label=f'{c} ({int(sel.sum())})')
    a1.scatter(Y[named, 0], Y[named, 1], s=62, facecolors='none', edgecolors='k', linewidths=.9)
    for i in np.where(named)[0]:
        a1.annotate(g[i], (Y[i, 0], Y[i, 1]), fontsize=7.5, alpha=.95,
                    xytext=(4, 3), textcoords='offset points')
    a1.legend(markerscale=2, fontsize=9, frameon=False, loc='best')
    a1.set_title(f'{WHICH}  —  PHATE, dominant channel; circled = direction-specific '
                 f'({int(named.sum())})   kNN {s["knn"]:.2f}, CORUM {s["corum"]}/{s["tested"]}',
                 fontsize=10.5)
    for a in (a0, a1):
        a.set_xticks([]); a.set_yticks([])
        a.set_xlabel('PHATE 1'); a.set_ylabel('PHATE 2')
plt.tight_layout()
plt.savefig(f'{FIG}/maps_phate_{ARCH}.png', dpi=140)
json.dump(SCORE, open(f'{VN}/cond_maps_phate_{ARCH}.json', 'w'), indent=1, default=float)
print(f'\nwrote {FIG}/maps_phate_{ARCH}.png [{time.time()-t0:.0f}s]')
