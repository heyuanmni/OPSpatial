"""vNext -- train the readout directly on retrieval, instead of on a surrogate.

Every learned arm so far optimised something that was only *hoped* to correlate with retrieval:
MSE to the donor's profile, InfoNCE on gene aggregates, a split-half reliability ratio.  agg2
showed why that is dangerous -- it beat its own permutation null by 1.66x and still produced a
readout at the noise floor.  This optimises mAP itself.

CIRCULARITY, AND HOW IT IS CONTROLLED.  A readout trained on CORUM cannot then be validated on
CORUM.  Folds are therefore COMPLEX-DISJOINT, not gene-disjoint: complexes are split 5 ways, fold
k is scored only on pairs from fold-k complexes, and any gene appearing in a fold-k complex is
removed from fold k's training pairs entirely (genes sit in several complexes, so a gene-level
split alone would leak).  The unsupervised arms -- PCA and noise whitening -- use no labels at all,
so they are fitted once and scored on the same held-out complexes.

What this measures is the CEILING of CORUM-relevant information extractable from the spatial
signature, and whether noise whitening is leaving any of it on the table.  It is not a discovery
tool: a projection fitted on known complexes cannot be used to claim complex-level validation.

usage: vn_map_train.py [dim] [epochs]
"""
import csv, sys, re, json, collections
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

DIM = int(sys.argv[1]) if len(sys.argv) > 1 else 20
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 400
NFOLD, SH, TAU = 5, 0.10, 0.10
GT = '/mnt/QPROF/groundtruth'
VN = '/mnt/SPATIAL/vnext'
torch.manual_seed(20260915)

H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
use = ok & np.array([g in ai for g in genes])
gi = {g: i for i, g in enumerate(genes)}

S0 = H['S0'] - H['S0'][orm].mean(0, keepdims=True)
S1 = H['S1'] - H['S1'][orm].mean(0, keepdims=True)
M = 0.5 * (S0 + S1); D = S0 - S1

# ---- complexes -> folds ----
comps = []
with open(f'{GT}/corum_complexes_filtered.tsv') as fh:
    r = csv.reader(fh, delimiter='\t'); next(r)
    for row in r:
        gs = [g for g in row[3].split(';') if g in gi and use[gi[g]]]
        if len(gs) >= 3:
            comps.append(sorted(set(gs)))
rng = np.random.default_rng(20260915)
cf = rng.integers(0, NFOLD, len(comps))
print(f'{len(comps)} complexes with >=3 testable genes | {use.sum()} genes | dim {DIM}')


def adj_from(idxs):
    a = collections.defaultdict(set)
    for c in idxs:
        gs = [gi[g] for g in comps[c]]
        for x in gs:
            for y in gs:
                if x != y:
                    a[x].add(y)
    return a


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def whiten(Mf, Df, mask):
    Wn = np.cov(Df[mask].T) / 2.0
    Wn = (1 - SH) * Wn + SH * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mf[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi; Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw)
    return Wi @ Vk[:, np.argsort(-lam)]


def mAP_on(X, adj, keep_idx):
    """mAP restricted to the held-out complexes' genes."""
    sub = {i: j for j, i in enumerate(keep_idx)}
    a2 = {sub[g]: {sub[x] for x in v if x in sub} for g, v in adj.items() if g in sub}
    a2 = {g: v for g, v in a2.items() if v}
    if not a2:
        return float('nan')
    return float(np.nanmean(L.ap_per_gene(L.cos(prp(X[keep_idx])), a2)[1]))


Pw = whiten(M, D, ok)                      # label-free, fitted once
muM = M[ok].mean(0); _u, _s, Vt = np.linalg.svd(M[ok] - muM, full_matrices=False)
rows = []
for k in range(NFOLD):
    te_c = np.where(cf == k)[0]
    tr_c = np.where(cf != k)[0]
    te_adj = adj_from(te_c)
    te_genes = sorted({g for c in te_c for g in [gi[x] for x in comps[c]]})
    banned = set(te_genes)
    tr_adj = {g: {x for x in v if x not in banned} for g, v in adj_from(tr_c).items()
              if g not in banned}
    tr_adj = {g: v for g, v in tr_adj.items() if v}
    tr_genes = sorted(tr_adj)
    if len(te_genes) < 20 or len(tr_genes) < 50:
        continue
    # ---- supervised projection, trained only on training complexes ----
    Xt = torch.from_numpy(prp(M[tr_genes]).astype(np.float32))
    pos = torch.zeros(len(tr_genes), len(tr_genes))
    loc = {g: j for j, g in enumerate(tr_genes)}
    for g, v in tr_adj.items():
        for x in v:
            if x in loc:
                pos[loc[g], loc[x]] = 1.0
    eye = torch.eye(len(tr_genes)).bool()
    # inner split of the TRAINING complexes, for early stopping -- otherwise the projection just
    # memorises which axes separate the complexes it was shown
    icv = rng.random(len(tr_c)) < 0.25
    val_c, fit_c = tr_c[icv], tr_c[~icv]
    val_adj = adj_from(val_c); val_g = sorted({gi[x] for c in val_c for x in comps[c]}
                                              - banned)

    def train(init, tag):
        W = nn.Linear(M.shape[1], DIM, bias=False)
        if init is not None:
            with torch.no_grad():
                W.weight.copy_(torch.from_numpy(init.T.astype(np.float32)))
        opt = torch.optim.AdamW(W.parameters(), lr=3e-3, weight_decay=1e-4)
        bestv, bestW = -1.0, W.weight.detach().numpy().T.copy()
        for ep in range(EPOCHS):
            opt.zero_grad()
            Z = nn.functional.normalize(W(Xt), dim=1)
            Sm = ((Z @ Z.T) / TAU).masked_fill(eye, -1e9)
            logp = Sm - torch.logsumexp(Sm, 1, keepdim=True)
            npos = pos.sum(1).clamp(min=1)
            ls = -((logp * pos).sum(1) / npos)[pos.sum(1) > 0].mean()
            ls.backward(); opt.step()
            if (ep + 1) % 25 == 0 and len(val_g) > 20:
                Wm_ = W.weight.detach().numpy().T
                v = mAP_on(M @ Wm_, val_adj, val_g)
                if np.isfinite(v) and v > bestv:
                    bestv, bestW = v, Wm_.copy()
        return bestW, float(ls.detach())

    Wm, lossv = train(None, 'scratch')
    sup = mAP_on(M @ Wm, te_adj, te_genes)
    Wm2, _ = train(Pw[:, :DIM], 'whitened-init')
    sup_init = mAP_on(M @ Wm2, te_adj, te_genes)
    loss = lossv
    wh = max(mAP_on(M @ Pw[:, :d], te_adj, te_genes) for d in (10, 20, 40))
    pc = max(mAP_on((M - muM) @ Vt[:d].T, te_adj, te_genes) for d in (20, 40, 80))
    rows.append(dict(fold=k, n_te_complex=len(te_c), n_te_gene=len(te_genes),
                     n_tr_gene=len(tr_genes), supervised=sup, sup_from_whitened=sup_init,
                     whitened=wh, pca=pc, loss=float(loss)))
    print(f'  fold {k}: {len(te_c)} held-out complexes / {len(te_genes)} genes  '
          f'PCA {pc:.4f}  whitened {wh:.4f}  sup(scratch) {sup:.4f}  '
          f'sup(from-whitened) {sup_init:.4f}')

a = np.nanmean([r['pca'] for r in rows]); b = np.nanmean([r['whitened'] for r in rows])
c = np.nanmean([r['supervised'] for r in rows])
d_ = np.nanmean([r['sup_from_whitened'] for r in rows])
print(f'\nmean over {len(rows)} complex-disjoint folds')
print(f'   PCA         {a:.4f}')
print(f'   whitened    {b:.4f}   ({100*(b-a)/a:+.1f}% vs PCA)')
print(f'   supervised  {c:.4f}   ({100*(c-b)/b:+.1f}% vs whitened)   [from scratch]')
print(f'   supervised  {d_:.4f}   ({100*(d_-b)/b:+.1f}% vs whitened)   '
      f'[initialised AT the whitened projection, early-stopped]')
print('\n' + ('=> training on retrieval beats the unsupervised noise model'
              if max(c, d_) > b else
              '=> even training directly on retrieval does not beat the unsupervised noise model'))
json.dump(dict(dim=DIM, rows=rows, pca=a, whitened=b, supervised=c,
               supervised_from_whitened=d_),
          open(f'{VN}/map_train.json', 'w'), indent=1, default=float)
print(f'wrote {VN}/map_train.json')
