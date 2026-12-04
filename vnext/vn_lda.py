"""vNext -- the optimal LINEAR readout: whiten the gene signature by the estimator's own noise.

PC truncation ranks directions by total variance of the gene signature.  That is the wrong
objective for retrieval.  A direction helps only if genes differ along it by more than the
estimator's error, and variance and signal-to-noise rank directions differently whenever the noise
is anisotropic -- which it is here, because features differ enormously in how many effective edges
support them.

With split-half signatures S0, S1 (independent plate groups) the two pieces are measurable:

    W = cov(S0 - S1) / 2          pure estimator noise; the halves are independent
    M = (S0 + S1) / 2             the full signature
    B = cov(M) - W / 2            gene-to-gene signal, with the noise floor removed

The best linear readout is then the leading generalized eigenvectors of (B, W): PCA performed
AFTER whitening by W.  Nothing linear can beat it, so it is the honest bar a learned readout has
to clear -- and if it beats plain PCA, vNext's own PC readout was leaving information behind.

Shrinkage on W is required (202x202 from ~5,000 genes) and is reported, not tuned on the metric.
A gene-disjoint arm fits the projection on half the genes and scores the other half, because both
this and the PCA baseline otherwise see every gene they are evaluated on.

usage: vn_lda.py [shrink]
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

SHRINK = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
VN = '/mnt/SPATIAL/vnext'
RANKS = (5, 10, 20, 40, 80, 150)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = H['genes'].astype(str)
S0, S1, n0, n1 = H['S0'], H['S1'], H['n0'], H['n1']
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (n0 > 100) & (n1 > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)
print(f'{len(gk)} genes with >=100 edges in BOTH plate groups '
      f'(median {np.median(n0[keep]):.0f} / {np.median(n1[keep]):.0f})')

S0 = S0 - S0[orm].mean(0, keepdims=True)
S1 = S1 - S1[orm].mean(0, keepdims=True)
M = 0.5 * (S0 + S1)
Dh = S0 - S1


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X, adj=None):
    Cm = L.cos(prp(X))
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, a)[1])) for gn, a in gts.items()}


def whiten_basis(Mf, Df, shrink):
    """Generalized eigenvectors of (signal, noise) -> columns ordered by SNR."""
    Wn = np.cov(Df[ok].T) / 2.0
    Wn = (1 - shrink) * Wn + shrink * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mf[ok].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn)
    ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T          # W^{-1/2}
    Bw = Wi @ Bt @ Wi
    Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw)
    o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


print(f'\nnoise shrinkage = {SHRINK}')
P, lam = whiten_basis(M, Dh, SHRINK)
print(f'generalized eigenvalues (signal/noise ratio per direction): '
      f'top5 {np.round(lam[:5], 3)}  #>0: {(lam > 0).sum()}/{len(lam)}')

# plain PCA on the same signature, the vNext PC readout
mu = M[ok].mean(0)
_u, _s, Vt = np.linalg.svd(M[ok] - mu, full_matrices=False)

print(f'\n{"rank":<7}{"PCA (vNext)":>14}{"noise-whitened":>17}{"delta":>10}')
res = {}
for k in RANKS:
    if k > M.shape[1]:
        continue
    a = mAP(((M - mu) @ Vt[:k].T)[keep])['CORUM_filtered']
    b = mAP((M @ P[:, :k])[keep])['CORUM_filtered']
    res[k] = dict(pca=a, whitened=b)
    print(f'{k:<7}{a:>14.4f}{b:>17.4f}{b-a:>+10.4f}')
bp = max(res, key=lambda k: res[k]['pca']); bw = max(res, key=lambda k: res[k]['whitened'])
print(f'\nbest PCA       {res[bp]["pca"]:.4f} at rank {bp}')
print(f'best whitened  {res[bw]["whitened"]:.4f} at rank {bw}   '
      f'({100*(res[bw]["whitened"]-res[bp]["pca"])/res[bp]["pca"]:+.1f}% vs the PC readout)')

# gene-disjoint: fit the projection on half the genes, score the other half
rng = np.random.default_rng(20260915)
half = rng.permutation(np.where(ok)[0])
fit_g = np.zeros(len(genes), bool); fit_g[half[:len(half) // 2]] = True
ok_fit, ok_ev = fit_g & ok, (~fit_g) & ok
keep_ev = np.array([i for i in keep if ok_ev[i]])
gk2 = genes[keep_ev]
gts2 = L.all_gts(gk2)
print(f'\n=== gene-disjoint check: projection fitted on {ok_fit.sum()} genes, '
      f'scored on {len(keep_ev)} held-out genes ===')


def mAP2(X):
    Cm = L.cos(prp(X))
    return float(np.nanmean(L.ap_per_gene(Cm, gts2['CORUM_filtered'])[1]))


Wn = np.cov(Dh[ok_fit].T) / 2.0
Wn = (1 - SHRINK) * Wn + SHRINK * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
Bt = np.cov(M[ok_fit].T) - Wn / 2.0
ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
lam2, V2 = np.linalg.eigh(0.5 * ((Wi @ Bt @ Wi) + (Wi @ Bt @ Wi).T))
P2 = Wi @ V2[:, np.argsort(-lam2)]
mu2 = M[ok_fit].mean(0)
_u, _s, Vt2 = np.linalg.svd(M[ok_fit] - mu2, full_matrices=False)
print(f'{"rank":<7}{"PCA":>10}{"whitened":>12}{"delta":>10}')
res2 = {}
for k in RANKS:
    if k > M.shape[1]:
        continue
    a = mAP2(((M - mu2) @ Vt2[:k].T)[keep_ev])
    b = mAP2((M @ P2[:, :k])[keep_ev])
    res2[k] = dict(pca=a, whitened=b)
    print(f'{k:<7}{a:>10.4f}{b:>12.4f}{b-a:>+10.4f}')
bp2 = max(res2, key=lambda k: res2[k]['pca']); bw2 = max(res2, key=lambda k: res2[k]['whitened'])
print(f'\nheld-out genes: best PCA {res2[bp2]["pca"]:.4f} (rank {bp2})  '
      f'best whitened {res2[bw2]["whitened"]:.4f} (rank {bw2})  '
      f'{100*(res2[bw2]["whitened"]-res2[bp2]["pca"])/res2[bp2]["pca"]:+.1f}%')
json.dump(dict(shrink=SHRINK, all_genes=res, gene_disjoint=res2,
               eig_top=lam[:20].tolist()),
          open(f'{VN}/lda_grid.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/lda_grid.json')
