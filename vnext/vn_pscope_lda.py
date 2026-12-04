"""vNext -- does the noise-whitened readout transfer to PERISCOPE HeLa?

The +36% on Funk was measured on the dataset the method was built against. This repeats the test
on a screen it was not: different library (genome-wide vs essential-only), different assay
(6-channel Cell Painting vs 4-channel), different features (125 vs 202), different timepoint.

Same protocol throughout: split-half signatures from disjoint well groups, W = cov(S0-S1)/2,
B = cov(M) - W/2, readout = leading generalised eigenvectors of (B, W), rank swept, and a
gene-disjoint arm where the projection is fitted on half the genes and scored on the other half.

usage: vn_pscope_lda.py [shrink]
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

SH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
P = '/mnt/PERISCOPE/vnext'
RANKS = (5, 10, 20, 40, 80)
z = np.load(f'{P}/halfsplit_HeLa.npz', allow_pickle=True)
genes = z['genes'].astype(str); S0, S1 = z['S0'], z['S1']; n0, n1 = z['n0'], z['n1']
orm = z['is_or']
ntc = np.array([g.lower().startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (n0 > 100) & (n1 > 100)
gts = L.all_gts(genes[ok])
adj = gts['CORUM_filtered']
keep = np.where(ok)[0]
print(f'PERISCOPE HeLa: {ok.sum():,} genes with >100 edges in both halves | '
      f'{S0.shape[1]} features | median edges {np.median((n0+n1)[ok]):.0f}')


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X, a, sub=None):
    if sub is not None:
        s = {i: j for j, i in enumerate(sub)}
        a = {s[g]: {x for x in v if x in s} for g, v in a.items() if g in s}
        a = {g: v for g, v in a.items() if v}
        if not a:
            return float('nan')
    return float(np.nanmean(L.ap_per_gene(L.cos(prp(X)), a)[1]))


def whiten(M, D, mask):
    W = np.cov(D[mask].T) / 2.0
    W = (1 - SH) * W + SH * np.eye(W.shape[0]) * np.trace(W) / W.shape[0]
    B = np.cov(M[mask].T) - W / 2.0
    ev, Ev = np.linalg.eigh(W); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ B @ Wi; Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw)
    return Wi @ Vk[:, np.argsort(-lam)], np.sort(lam)[::-1]


M = 0.5 * (S0 + S1); D = S0 - S1
mu = M[ok].mean(0)
_u, _s, Vt = np.linalg.svd(M[ok] - mu, full_matrices=False)
Pw, lam = whiten(M, D, ok)
# adjacency is indexed on the kept subset already
print(f'\n{"rank":<7}{"PCA":>10}{"whitened":>12}{"delta":>10}')
res = {}
for k in RANKS:
    if k > M.shape[1]:
        continue
    a = mAP(((M - mu) @ Vt[:k].T)[keep], adj)
    b = mAP((M @ Pw[:, :k])[keep], adj)
    res[k] = dict(pca=a, whitened=b)
    print(f'{k:<7}{a:>10.4f}{b:>12.4f}{b-a:>+10.4f}')
bp = max(res, key=lambda k: res[k]['pca']); bw = max(res, key=lambda k: res[k]['whitened'])
gain = 100 * (res[bw]['whitened'] - res[bp]['pca']) / res[bp]['pca']
print(f'\nbest PCA      {res[bp]["pca"]:.4f} (rank {bp})')
print(f'best whitened {res[bw]["whitened"]:.4f} (rank {bw})   {gain:+.1f}% vs the PC readout')
print(f'positive generalised eigenvalues: {(lam>0).sum()} of {len(lam)}   top3 {np.round(lam[:3],2)}')

print('\n=== gene-disjoint: projection fitted on half the genes, scored on the other half ===')
acc_p, acc_w = [], []
for t in range(3):
    rng = np.random.default_rng(500 + t)
    idx = rng.permutation(keep)
    fit = np.zeros(len(genes), bool); fit[idx[:len(idx) // 2]] = True
    evm = (~fit) & ok
    kv = np.where(evm)[0]
    a2 = L.all_gts(genes[evm])['CORUM_filtered']
    Pf, _ = whiten(M, D, fit & ok)
    muf = M[fit & ok].mean(0)
    _u, _s, Vf = np.linalg.svd(M[fit & ok] - muf, full_matrices=False)
    acc_p.append(max(mAP(((M - muf) @ Vf[:k].T)[kv], a2) for k in RANKS if k <= M.shape[1]))
    acc_w.append(max(mAP((M @ Pf[:, :k])[kv], a2) for k in RANKS if k <= M.shape[1]))
ap, aw = np.mean(acc_p), np.mean(acc_w)
print(f'  PCA      {ap:.4f}')
print(f'  whitened {aw:.4f}   {100*(aw-ap)/ap:+.1f}%   per-split '
      f'{np.round(np.array(acc_w)-np.array(acc_p),4)}')
json.dump(dict(shrink=SH, all_genes=res, pca_best=res[bp]['pca'], whitened_best=res[bw]['whitened'],
               gain_pct=gain, gene_disjoint_pca=float(ap), gene_disjoint_whitened=float(aw),
               n_pos_eig=int((lam > 0).sum())),
          open(f'{P}/lda_HeLa.json', 'w'), indent=1, default=float)
print(f'\nwrote {P}/lda_HeLa.json')
