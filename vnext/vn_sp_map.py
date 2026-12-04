"""vNext -- does the SpatialProp-style learned readout ADD anything to the autonomous profile?

Two gene-level features come out of the trained neighbourhood model (vn_spatialprop.py):

  SENDER   f(A[g])                    what the model predicts a cell looks like when its whole
                                      neighbourhood is gene g.  Comparable to the estimator's
                                      beta(g) -- but note it is a function of A[g] ALONE, so it
                                      cannot by construction carry information orthogonal to the
                                      autonomous profile.  Its mAP measures whether the learned
                                      map is a better RETRIEVAL METRIC on A, not new information.

  RECEIVED  mean_i in g [f(expo_i) - f(expo_i^perm)]   aggregated by the CENTRE cell's own gene.
                                      This is NOT a function of A[g]: it depends on which
                                      neighbours that gene's cells actually drew.  So it is the
                                      arm that CAN in principle add orthogonal information.

Every arm is scored three ways -- raw full dimension, best PC truncation, best noise-whitened
readout -- over one shared rank grid, so the numbers sit directly against the established bars
(autonomous 0.1649, estimator spatial whitened 0.0539).  Both learned arms carry a split-half
(the two cross-fit directions), so whitening is available to them on the same footing.

usage: vn_sp_map.py [sig.npz ...]
"""
import sys, re, os, json, glob
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

VN = '/mnt/SPATIAL/vnext'
SHRINK, RANKS = 0.10, (5, 10, 20, 40, 80, 150, 202)
SIGS = sys.argv[1:] or sorted(glob.glob(f'{VN}/sp_signature_*.npz'))

H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)
assert (genes == F['genes'].astype(str)).all()
print(f'{len(gk)} genes scored | ground truths: {", ".join(gts)}\n')


def prp(X):
    X = np.nan_to_num(np.asarray(X, float)); return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X, only=None):
    Cm = L.cos(prp(X[keep]) if len(X) == len(genes) else prp(X))
    it = gts.items() if only is None else [(only, gts[only])]
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, a)[1])) for gn, a in it}


def whiten_basis(Mf, Df, shrink=SHRINK):
    Wn = np.cov(Df[ok].T) / 2.0
    Wn = (1 - shrink) * Wn + shrink * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(Mf[ok].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = 0.5 * ((Wi @ Bt @ Wi) + (Wi @ Bt @ Wi).T)
    lam, Vk = np.linalg.eigh(Bw); o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


def reliability(S0, S1):
    """Across-gene correlation of the two independent halves, per feature then pooled."""
    a, b = S0[ok], S1[ok]
    a = a - a.mean(0); b = b - b.mean(0)
    num = (a * b).sum(0); den = np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-30
    return float(np.median(num / den)), float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def score_block(name, S0, S1, best_of=('raw', 'pca', 'whitened')):
    """Raw / best-PC / best-whitened mAP for one split-half representation."""
    S0 = S0 - S0[orm].mean(0, keepdims=True); S1 = S1 - S1[orm].mean(0, keepdims=True)
    M = 0.5 * (S0 + S1); D = S0 - S1
    rel_f, rel_p = reliability(S0, S1)
    out = dict(name=name, rel_feat=rel_f, rel_pool=rel_p, raw=mAP(M)['CORUM_filtered'])
    mu = M[ok].mean(0); _u, _s, Vt = np.linalg.svd(M[ok] - mu, full_matrices=False)
    P, lam = whiten_basis(M, D)
    out['lam1'] = float(lam[0]); out['n_pos_lam'] = int((lam > 0).sum())
    pca, wh = {}, {}
    for k in RANKS:
        if k > M.shape[1]: continue
        pca[k] = mAP(((M - mu) @ Vt[:k].T), 'CORUM_filtered')['CORUM_filtered']
        wh[k] = mAP((M @ P[:, :k]), 'CORUM_filtered')['CORUM_filtered']
    out['best_pca'], out['pca_rank'] = max(pca.values()), max(pca, key=pca.get)
    out['best_wh'], out['wh_rank'] = max(wh.values()), max(wh, key=wh.get)
    kb = out['wh_rank'] if out['best_wh'] >= out['best_pca'] else out['pca_rank']
    out['best_repr'] = (M @ P[:, :kb]) if out['best_wh'] >= out['best_pca'] else ((M - mu) @ Vt[:kb].T)
    out['M'] = M
    return out


# ---- autonomous bar (no split-half available: raw + best PC only) -------------------
A202 = F['auto'] - F['auto'][orm].mean(0, keepdims=True)
muA = A202[ok].mean(0); _u, _s, VtA = np.linalg.svd(A202[ok] - muA, full_matrices=False)
apca = {k: mAP(((A202 - muA) @ VtA[:k].T), 'CORUM_filtered')['CORUM_filtered']
        for k in RANKS if k <= 202}
A_raw = mAP(A202)['CORUM_filtered']; kA = max(apca, key=apca.get)
Abest = (A202 - muA) @ VtA[:kA].T
print(f'AUTONOMOUS   raw {A_raw:.4f}   best PC {apca[kA]:.4f} at rank {kA}')


# ---- NULL CONTROLS for the nonlinearity trap ----------------------------------------
# f(A[g]) is a function of the autonomous profile ALONE, so it cannot contain information
# A does not.  Yet crossfit_resid removes only the LINEAR projection onto A, so any NONLINEAR
# map of A leaves a residual that is linearly independent of A while carrying no new biology.
# These two controls separate the two explanations: a random UNTRAINED net with the sender's
# architecture on the sender's input, and a random LINEAR map of the same input.  Both are
# given the sender's split-half reliability by adding matched Gaussian noise, so whitening and
# the whole rank sweep see the same noise structure.
APC20 = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)['APC'][:, :20]
_r = np.random.default_rng(7)
def _gelu(x): return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
def _rand_mlp(Z, nonlinear=True):
    h = Z @ _r.normal(0, np.sqrt(2/Z.shape[1]), (Z.shape[1], 128))
    if nonlinear:
        h = _gelu(h); h = (h - h.mean(1, keepdims=True)) / (h.std(1, keepdims=True) + 1e-9)
    h = h @ _r.normal(0, np.sqrt(2/128), (128, 256))
    if nonlinear: h = _gelu(h)
    return h @ _r.normal(0, np.sqrt(2/256), (256, 202))
def _halves(Y, rel=0.85):
    Y = Y / (Y[ok].std() + 1e-12)
    se = np.sqrt(1/rel - 1)
    return Y + _r.normal(0, se, Y.shape), Y + _r.normal(0, se, Y.shape)
Zs = (APC20 - APC20[ok].mean(0)) / (APC20[ok].std(0) + 1e-12)
CTRL = [('NULL rand-MLP(A)', _halves(_rand_mlp(Zs, True))),
        ('NULL rand-LINEAR(A)', _halves(_rand_mlp(Zs, False)))]

blocks = [score_block('estimator spatial', H['S0'], H['S1'])]
for f in SIGS:
    z = np.load(f); tag = os.path.basename(f).replace('sp_signature_', '').replace('.npz', '')
    blocks.append(score_block(f'sp SENDER {tag}', z['S0'], z['S1']))
    if 'R0' in z:
        blocks.append(score_block(f'sp RECEIVED {tag}', z['R0'], z['R1']))
for nm, (c0, c1) in CTRL:
    blocks.append(score_block(nm, c0, c1))

print(f'\n{"block":<26}{"rel(feat)":>10}{"rel(pool)":>10}{"lam1":>8}'
      f'{"raw":>9}{"bestPCA":>9}{"(k)":>6}{"bestWH":>9}{"(k)":>6}')
print('-' * 93)
for b in blocks:
    print(f'{b["name"]:<26}{b["rel_feat"]:>10.3f}{b["rel_pool"]:>10.3f}{b["lam1"]:>8.2f}'
          f'{b["raw"]:>9.4f}{b["best_pca"]:>9.4f}{b["pca_rank"]:>6}{b["best_wh"]:>9.4f}{b["wh_rank"]:>6}')

# ---- does it ADD to autonomous? -----------------------------------------------------
print(f'\n{"block":<26}{"A":>9}{"A+S":>9}{"(w)":>7}{"delta":>9}{"S_perp":>9}{"r(S,est)":>10}')
print('-' * 79)
Aemb = prp(Abest[keep]); rows = []
est_M = blocks[0]['M']
for b in blocks:
    Semb = prp(b['best_repr'][keep])
    best = max(((w, mAP(L.coembed(Aemb, Semb, w), 'CORUM_filtered')['CORUM_filtered']) for w in
                (0.05, 0.1, 0.2, 0.35, 0.5)), key=lambda t: t[1])
    Sp, _r2, _pool = L.crossfit_resid(Semb, Aemb)
    sperp = mAP(prp(Sp), 'CORUM_filtered')['CORUM_filtered']
    # is the learned signature even measuring the same thing the estimator measured?
    x, y = b['M'][ok].ravel(), est_M[ok].ravel()
    r = float(np.corrcoef(x, y)[0, 1]) if b is not blocks[0] else 1.0
    d = 100 * (best[1] - apca[kA]) / apca[kA]
    print(f'{b["name"]:<26}{apca[kA]:>9.4f}{best[1]:>9.4f}{best[0]:>7}{d:>+8.1f}%'
          f'{sperp:>9.4f}{r:>+10.3f}')
    rows.append(dict(name=b['name'], A=apca[kA], AS=best[1], w=best[0], delta_pct=d,
                     S_perp=sperp, r_vs_est=r, raw=b['raw'], best_pca=b['best_pca'],
                     best_wh=b['best_wh'], rel_feat=b['rel_feat'], lam1=b['lam1']))

json.dump(dict(A_raw=A_raw, A_best=apca[kA], A_rank=int(kA), n_genes=len(gk), rows=rows),
          open(f'{VN}/sp_map.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/sp_map_repr.npz', genes=gk, A=Abest[keep],
         **{f'r{i}': b['best_repr'][keep] for i, b in enumerate(blocks)},
         names=np.array([b['name'] for b in blocks]))
print(f'\nwrote {VN}/sp_map.json and sp_map_repr.npz')
