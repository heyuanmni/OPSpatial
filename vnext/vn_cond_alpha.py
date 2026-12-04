"""vNext -- how much magnitude should the map keep? Sweep it, and let CORUM choose.

Full magnitude and no magnitude are both wrong in opposite ways. With magnitude the embedding
radius is effect size (r = 0.88) and complex coherence collapses, because a complex's weak and
strong subunits are pushed to opposite ends of the map. With none of it, complexes cohere but
every gene sits on a sphere of the same size and the picture is a thin ring with an empty middle.

So scale it back partially:

    x_alpha(g) = unit(d_g) * (||d_g|| / median||d||) ** alpha

alpha = 0 is direction only, alpha = 1 is the raw contrast. Intermediate values keep some of the
strong/weak ordering, which fills the plot and is real information, without letting it dominate
the neighbour structure. alpha is chosen by the CORUM signal -- an annotation nothing upstream
knows about -- not by which picture looks best.

The gate is also loosened here. At SNR >= 4 the sender contrast keeps only 367 genes and the
scatter is threadbare; the sweep reports how many genes each threshold admits so the density of
the picture is a stated choice rather than an accident.

usage: vn_cond_alpha.py [arch] [snrmin]
"""
import os, sys, json, time, collections
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
import umap

VN = '/mnt/SPATIAL/vnext'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
SNRMIN = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
ALPHAS = [0.0, 0.15, 0.3, 0.5, 0.75, 1.0]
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

OUT = {}
for WHICH in ('d_self', 'd_nbr'):
    z = np.load(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', allow_pickle=True)
    genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
    NOI = z['noise'].astype(np.float64); m = z['m']
    snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
    print(f'\n{"="*86}\n{WHICH}: genes admitted by SNR gate -- ' +
          ', '.join(f'>={t}: {int((m & (snr >= t)).sum()):,}' for t in (1, 2, 3, 4, 6)), flush=True)
    idx = np.where(m & (snr >= SNRMIN))[0]
    g = genes[idx]; X = SIG[idx]; n = len(idx)
    mag = np.linalg.norm(X, axis=1); rel = mag / np.median(mag)
    U = X / np.maximum(mag[:, None], 1e-12)
    gi = {x: i for i, x in enumerate(g)}
    print(f'  using SNR >= {SNRMIN}: {n:,} genes', flush=True)
    print(f'\n  {"alpha":>6}{"r(radius, log mag)":>20}{"kNN kept":>10}{"CORUM sig":>12}'
          f'{"filled area":>13}', flush=True)
    print('  ' + '-' * 61)
    OUT[WHICH] = {}
    for a in ALPHAS:
        V = U * (rel[:, None] ** a)
        Y = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                      metric='euclidean', random_state=0).fit_transform(V)
        rad = np.linalg.norm(Y - Y.mean(0), axis=1)
        rmag = abs(stats.spearmanr(rad, np.log10(np.maximum(mag, 1e-9)))[0])
        nn_hi = cKDTree(V).query(V, k=K + 1)[1][:, 1:]
        nn_lo = cKDTree(Y).query(Y, k=K + 1)[1][:, 1:]
        keep = np.mean([len(set(x) & set(y)) / K for x, y in zip(nn_hi, nn_lo)])
        # how much of the panel actually carries points: occupied cells of a 40x40 grid
        H = np.histogram2d(Y[:, 0], Y[:, 1], bins=40)[0]
        filled = (H > 0).mean()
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
        OUT[WHICH][a] = dict(r_mag=float(rmag), knn=float(keep), corum=ns, tested=M,
                             filled=float(filled), xy=Y, n=n)
        print(f'  {a:>6.2f}{rmag:>20.3f}{keep:>10.3f}{f"{ns}/{M}":>12}{100*filled:>12.0f}%',
              flush=True)
    best = max(ALPHAS, key=lambda a: OUT[WHICH][a]['corum'])
    print(f'\n  --> CORUM peaks at alpha = {best} '
          f'({OUT[WHICH][best]["corum"]}/{OUT[WHICH][best]["tested"]})', flush=True)
    OUT[WHICH]['best'] = best

np.savez(f'{VN}/cond_alpha_{ARCH}.npz',
         **{f'{w}_a{a}': OUT[w][a]['xy'] for w in OUT for a in ALPHAS},
         **{f'{w}_best': OUT[w]['best'] for w in OUT})
json.dump({w: {str(a): {k: v for k, v in OUT[w][a].items() if k != 'xy'}
               for a in ALPHAS} | {'best': OUT[w]['best']} for w in OUT},
          open(f'{VN}/cond_alpha_{ARCH}.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_alpha_{ARCH}.npz/.json [{time.time()-t0:.0f}s]')
