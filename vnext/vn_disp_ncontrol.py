"""Is the dispersion signature's retrieval an abundance artifact?

corr(|log var|, 1/sqrt(cells per gene)) = +0.52. Cells per gene tracks essentiality, and essential
genes cluster in exactly the CORUM complexes the metric scores, so a dispersion signature whose
magnitude is set by abundance could retrieve without carrying phenotype.

Control: regress each feature's signature on [1, 1/sqrt(n), log n] ACROSS GENES and rescore the
residual. Applied identically to the mean profile, which is the fair reference -- if the mean
survives and dispersion does not, the dispersion result is the artifact.
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L
VN = '/mnt/SPATIAL/vnext'
SHRINK, RANKS = 0.10, (5, 10, 20, 40, 80, 150, 202)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
A = np.load(f'{VN}/auto_split.npz', allow_pickle=True)
genes = H['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
nv = np.minimum(A['nvar_0'], A['nvar_1'])
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100) & (nv > 50)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)
prp = lambda X: L.blockprep(np.nan_to_num(np.asarray(X, float)) /
                            L.mad_scale(np.nan_to_num(np.asarray(X, float))), 'mag')
mAP = lambda X: float(np.nanmean(L.ap_per_gene(
    L.cos(prp(X[keep]) if len(X) == len(genes) else prp(X)), gts['CORUM_filtered'])[1]))
ctr = lambda X: X - X[orm].mean(0, keepdims=True)


def whiten_basis(Mf, Df, shrink=SHRINK):
    Wn = np.cov(Df[ok].T)/2.0
    Wn = (1-shrink)*Wn + shrink*np.eye(Wn.shape[0])*np.trace(Wn)/Wn.shape[0]
    Bt = np.cov(Mf[ok].T) - Wn/2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev**-0.5) @ Ev.T
    Bw = 0.5*((Wi@Bt@Wi)+(Wi@Bt@Wi).T)
    lam, Vk = np.linalg.eigh(Bw); o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


nn = 0.5*(np.asarray(A['nvar_0'], float) + np.asarray(A['nvar_1'], float))
Dz = np.column_stack([np.ones(ok.sum()), 1/np.sqrt(np.maximum(nn[ok], 1)), np.log(np.maximum(nn[ok], 1))])


def denoise(X):
    """remove the across-gene component predictable from abundance, per feature"""
    Y = np.asarray(X, float).copy()
    B = np.linalg.lstsq(Dz, Y[ok], rcond=None)[0]
    Y[ok] = Y[ok] - Dz @ B
    return Y


def score(nm, h0, h1):
    h0, h1 = ctr(np.asarray(h0, float)), ctr(np.asarray(h1, float))
    M, Dh = 0.5*(h0+h1), h0-h1
    mu = M[ok].mean(0); _u, _s, Vt = np.linalg.svd(M[ok]-mu, full_matrices=False)
    P, _l = whiten_basis(M, Dh)
    pca = max(mAP((M-mu) @ Vt[:k].T) for k in RANKS if k <= M.shape[1])
    wh = max(mAP(M @ P[:, :k]) for k in RANKS if k <= M.shape[1])
    return pca, wh


LV0 = np.log(np.asarray(A['var_0'], float)+1e-6); LV1 = np.log(np.asarray(A['var_1'], float)+1e-6)
print(f'{len(gk)} genes\n')
print(f'{"signature":28s}{"bestPCA":>10}{"bestWH":>10}{"bestPCA":>12}{"bestWH":>10}')
print(f'{"":28s}{"--- as is ---":>20}{"--- abundance-controlled ---":>22}')
print('-'*72)
rows = []
for nm, a0, a1 in (('MEAN  A_cond', A['auto_cond_0'], A['auto_cond_1']),
                   ('DISPERSION  log var', LV0, LV1),
                   ('SPATIAL  S', H['S0'], H['S1'])):
    p0, w0 = score(nm, a0, a1)
    p1, w1 = score(nm, denoise(a0), denoise(a1))
    print(f'{nm:28s}{p0:>10.4f}{w0:>10.4f}{p1:>12.4f}{w1:>10.4f}')
    rows.append(dict(name=nm, pca=p0, wh=w0, pca_ctrl=p1, wh_ctrl=w1,
                     retained=100*w1/max(w0, 1e-9)))
print(f'\n{"signature":28s}{"% of whitened mAP retained after abundance control":>52}')
print('-'*80)
for r in rows:
    print(f'{r["name"]:28s}{r["retained"]:>52.1f}%')
json.dump(rows, open(f'{VN}/disp_ncontrol.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/disp_ncontrol.json')
