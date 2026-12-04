"""vNext -- does the learned non-linear basis add anything on top of noise whitening?

Noise whitening raised the raw-feature readout from 0.0393 (best PC truncation) to ~0.054.  That
is a linear method, so the learned arm is only interesting if it improves on the whitened readout,
not merely on the PC one.  Both representations are therefore put through the identical pipeline:
split-half signatures from independent plate groups, whitening by the measured noise covariance,
rank swept, scored by the same retrieval metric.

  raw202   the 202 deposited features
  ae80     the unsupervised autoencoder basis (36% better reconstruction at equal dimension)
  both     the two concatenated, whitened jointly

usage: vn_lda_ae.py [shrink]
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

SH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
VN = '/mnt/SPATIAL/vnext'
RANKS = (5, 10, 20, 40, 80)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
A = np.load(f'{VN}/halfsplit_ae.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X):
    return float(np.nanmean(L.ap_per_gene(L.cos(prp(X)), gts['CORUM_filtered'])[1]))


def halves(z, key0='S0', key1='S1'):
    s0 = z[key0] - z[key0][orm].mean(0, keepdims=True)
    s1 = z[key1] - z[key1][orm].mean(0, keepdims=True)
    return 0.5 * (s0 + s1), s0 - s1


def whiten(M, Dh, sh, mask):
    Wn = np.cov(Dh[mask].T) / 2.0
    Wn = (1 - sh) * Wn + sh * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(M[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi; Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw); o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


Mr, Dr = halves(H)
Ma, Da = halves(A)
reps = {'raw202': (Mr, Dr), f'ae{int(A["dim"])}': (Ma, Da),
        'both': (np.hstack([Mr, Ma]), np.hstack([Dr, Da]))}
print(f'{len(gk)} genes | shrink {SH}\n')
print(f'{"repr":<10}{"dim":>5}{"  PCA best":>12}{"  whitened best":>17}{"  gain":>9}{"  #eig>0":>9}')
print('-' * 64)
out = {}
for nm, (M, Dh) in reps.items():
    mu = M[ok].mean(0)
    _u, _s, Vt = np.linalg.svd(M[ok] - mu, full_matrices=False)
    pca = {k: mAP(((M - mu) @ Vt[:k].T)[keep]) for k in RANKS if k <= M.shape[1]}
    P, lam = whiten(M, Dh, SH, ok)
    wh = {k: mAP((M @ P[:, :k])[keep]) for k in RANKS if k <= M.shape[1]}
    bp, bw = max(pca.values()), max(wh.values())
    out[nm] = dict(dim=int(M.shape[1]), pca=pca, whitened=wh, pca_best=bp, whitened_best=bw,
                   n_pos_eig=int((lam > 0).sum()))
    print(f'{nm:<10}{M.shape[1]:>5}{bp:>12.4f}{bw:>17.4f}{100*(bw-bp)/bp:>+8.1f}%{(lam>0).sum():>9}')

r = out['raw202']['whitened_best']
print(f'\nreference: raw202 whitened = {r:.4f}')
for nm in reps:
    if nm != 'raw202':
        b = out[nm]['whitened_best']
        print(f'   {nm:<8} whitened {b:.4f}  ({100*(b-r)/r:+.1f}% vs raw202 whitened)'
              + ('   <-- learned basis helps' if b > r else '   <-- no gain from the learned basis'))
json.dump(out, open(f'{VN}/lda_ae.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/lda_ae.json')
