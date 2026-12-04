"""vNext -- do the full-data per-cell and joint-neighbourhood readouts beat the linear one?

Both learned arms are put through the identical pipeline the linear readout won with: split-half
signatures from independent plate groups, whitening by the measured noise covariance, rank swept,
and a gene-disjoint arm where the projection is fitted on half the genes and scored on the other
half.  Nothing is compared at its raw dimension, because PC/whitening denoising is available to
every arm equally.

usage: vn_full_grid.py [shrink]
"""
import os, sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

SH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
VN = '/mnt/SPATIAL/vnext'
RANKS = (5, 10, 20, 40, 80)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gts = L.all_gts(genes[keep])


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X, adj):
    return float(np.nanmean(L.ap_per_gene(L.cos(prp(X)), adj)[1]))


def halves(z):
    s0 = z['S0'] - z['S0'][orm].mean(0, keepdims=True)
    s1 = z['S1'] - z['S1'][orm].mean(0, keepdims=True)
    return 0.5 * (s0 + s1), s0 - s1


def whiten(M, Dh, mask):
    Wn = np.cov(Dh[mask].T) / 2.0
    Wn = (1 - SH) * Wn + SH * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(M[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi; Bw = 0.5 * (Bw + Bw.T)
    lam, Vk = np.linalg.eigh(Bw)
    return Wi @ Vk[:, np.argsort(-lam)], np.sort(lam)[::-1]


reps = {'raw202': halves(H)}
for a in ('cell', 'joint'):
    p = f'{VN}/halfsplit_full_{a}.npz'
    if os.path.exists(p):
        reps[f'full_{a}'] = halves(np.load(p, allow_pickle=True))
adj = gts['CORUM_filtered']
print(f'{len(keep)} genes | shrink {SH}\n')
print(f'{"repr":<12}{"dim":>5}{"PCA best":>11}{"whitened":>11}{"#eig>0":>8}')
print('-' * 48)
out = {}
for nm, (M, Dh) in reps.items():
    mu = M[ok].mean(0)
    _u, _s, Vt = np.linalg.svd(M[ok] - mu, full_matrices=False)
    pca = max(mAP(((M - mu) @ Vt[:k].T)[keep], adj) for k in RANKS if k <= M.shape[1])
    P, lam = whiten(M, Dh, ok)
    wh = max(mAP((M @ P[:, :k])[keep], adj) for k in RANKS if k <= M.shape[1])
    out[nm] = dict(dim=int(M.shape[1]), pca=pca, whitened=wh, n_pos=int((lam > 0).sum()))
    print(f'{nm:<12}{M.shape[1]:>5}{pca:>11.4f}{wh:>11.4f}{(lam>0).sum():>8}')

ref = out['raw202']['whitened']
print(f'\nlinear benchmark (raw202 whitened) = {ref:.4f}')
for nm in reps:
    if nm != 'raw202':
        w = out[nm]['whitened']
        print(f'   {nm:<12} {w:.4f}   {100*(w-ref)/ref:+.1f}%'
              + ('   <-- BEATS THE LINEAR READOUT' if w > ref else ''))

print('\n=== gene-disjoint: projection fitted on half the genes, scored on the other half ===')
acc = {k: [] for k in reps}
for trial in range(3):
    rng = np.random.default_rng(2000 + trial)
    idx = rng.permutation(np.where(ok)[0])
    fit = np.zeros(len(genes), bool); fit[idx[:len(idx) // 2]] = True
    evm = (~fit) & ok & np.array([g in ai for g in genes])
    kv = np.where(evm)[0]
    a2 = L.all_gts(genes[evm])['CORUM_filtered']
    for nm, (M, Dh) in reps.items():
        P, _ = whiten(M, Dh, fit & ok)
        acc[nm].append(max(mAP((M @ P[:, :k])[kv], a2) for k in RANKS if k <= M.shape[1]))
r2 = np.mean(acc['raw202'])
for nm in reps:
    v = np.mean(acc[nm])
    print(f'   {nm:<12} {v:.4f}' + ('' if nm == 'raw202' else
          f'   {100*(v-r2)/r2:+.1f}% vs raw202   per-split '
          f'{np.round(np.array(acc[nm])-np.array(acc["raw202"]),4)}'))
    out[nm]['gene_disjoint'] = float(v)
json.dump(out, open(f'{VN}/full_grid.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/full_grid.json')
