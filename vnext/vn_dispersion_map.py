"""vNext -- does WITHIN-GUIDE VARIANCE carry gene-level information beyond the mean?

Every signature in this project is a MEAN of the per-cell residual: A[g] over the gene's own cells,
S[g] over cells neighbouring a g-donor. Nothing uses dispersion. A perturbation that widens the
phenotype distribution without shifting its centre is invisible to all of it.

The spatial arm does draw on within-guide residual variation, but only the sliver of it that tracks
NEIGHBOUR IDENTITY. So "spatial adds nothing over autonomous" cannot be read as "variance adds
nothing" -- that is a much broader claim, and this is the test of it.

  D[g, f] = log( var_f over gene g's own cells )        OR-referenced, split by plate group

log because the variance estimator is heteroskedastic (SE ~ var * sqrt(2/n)) and the log is the
variance-stabilising transform; n-dependence is reported rather than assumed away.

Scored on exactly the harness used for A and S: raw / best PC / best whitened, then co-embedded
with the autonomous profile and residualised on it.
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
print(f'{len(gk)} genes scored | median cells/gene per half '
      f'{np.median(nv[keep]):.0f}\n')
prp = lambda X: L.blockprep(np.nan_to_num(np.asarray(X, float)) /
                            L.mad_scale(np.nan_to_num(np.asarray(X, float))), 'mag')
mAP = lambda X: float(np.nanmean(L.ap_per_gene(
    L.cos(prp(X[keep]) if len(X) == len(genes) else prp(X)), gts['CORUM_filtered'])[1]))


def whiten_basis(Mf, Df, shrink=SHRINK):
    Wn = np.cov(Df[ok].T)/2.0
    Wn = (1-shrink)*Wn + shrink*np.eye(Wn.shape[0])*np.trace(Wn)/Wn.shape[0]
    Bt = np.cov(Mf[ok].T) - Wn/2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev**-0.5) @ Ev.T
    Bw = 0.5*((Wi@Bt@Wi) + (Wi@Bt@Wi).T)
    lam, Vk = np.linalg.eigh(Bw); o = np.argsort(-lam)
    return Wi @ Vk[:, o], lam[o]


ctr = lambda X: X - X[orm].mean(0, keepdims=True)
EPS = 1e-6
D0 = ctr(np.log(np.asarray(A['var_0'], float) + EPS))
D1 = ctr(np.log(np.asarray(A['var_1'], float) + EPS))


def block(nm, h0, h1):
    h0, h1 = ctr(np.asarray(h0, float)), ctr(np.asarray(h1, float))
    M, Dh = 0.5*(h0+h1), h0-h1
    rel = float(np.corrcoef((h0[ok]-h0[ok].mean(0)).ravel(), (h1[ok]-h1[ok].mean(0)).ravel())[0, 1])
    mu = M[ok].mean(0); _u, _s, Vt = np.linalg.svd(M[ok]-mu, full_matrices=False)
    P, lam = whiten_basis(M, Dh)
    pca = {k: mAP((M-mu) @ Vt[:k].T) for k in RANKS if k <= M.shape[1]}
    wh = {k: mAP(M @ P[:, :k]) for k in RANKS if k <= M.shape[1]}
    kp, kw = max(pca, key=pca.get), max(wh, key=wh.get)
    best = (M @ P[:, :kw]) if wh[kw] >= pca[kp] else ((M-mu) @ Vt[:kp].T)
    return dict(name=nm, rel=rel, lam1=float(lam[0]), raw=mAP(M), pca=pca[kp], kp=kp,
                wh=wh[kw], kw=kw, rep=best, M=M)


B = [block('MEAN      A_cond', A['auto_cond_0'], A['auto_cond_1']),
     block('SPATIAL   S', H['S0'], H['S1']),
     block('DISPERSION  log var', D0, D1)]
print(f'{"block":22s}{"rel":>8}{"lam1":>9}{"raw":>9}{"bestPCA":>9}{"(k)":>6}{"bestWH":>9}{"(k)":>6}')
print('-'*78)
for b in B:
    print(f'{b["name"]:22s}{b["rel"]:>8.3f}{b["lam1"]:>9.2f}{b["raw"]:>9.4f}'
          f'{b["pca"]:>9.4f}{b["kp"]:>6}{b["wh"]:>9.4f}{b["kw"]:>6}')

Am, Dm = B[0]['M'], B[2]['M']
print(f'\nis dispersion just the mean effect again?')
print(f'   corr(log var, mean) across genes x features : '
      f'{np.corrcoef(Dm[ok].ravel(), Am[ok].ravel())[0,1]:+.3f}')
nn = 0.5*(A['nvar_0']+A['nvar_1'])
print(f'   corr(|log var|, 1/sqrt(cells per gene))     : '
      f'{np.corrcoef(np.abs(Dm[ok]).mean(1), 1/np.sqrt(np.maximum(nn[ok],1)))[0,1]:+.3f}'
      f'   <- n-dependence of the variance estimator')

Ae = prp(B[0]['rep'][keep]); a = mAP(Ae)
print(f'\n{"arm added to the MEAN profile":32s}{"A":>9}{"A+X":>9}{"(w)":>7}{"delta":>9}{"X_perp":>9}')
print('-'*76)
rows = []
for b in B[1:]:
    Xe = prp(b['rep'][keep])
    best = max(((w, mAP(L.coembed(Ae, Xe, w))) for w in (0.05, 0.1, 0.2, 0.35, 0.5)),
               key=lambda t: t[1])
    Sp, _r2, _p = L.crossfit_resid(Xe, Ae)
    xp = mAP(prp(Sp))
    print(f'{b["name"]:32s}{a:>9.4f}{best[1]:>9.4f}{best[0]:>7}'
          f'{100*(best[1]-a)/a:>+8.1f}%{xp:>9.4f}')
    rows.append(dict(arm=b['name'], A=a, AX=best[1], w=best[0],
                     delta=100*(best[1]-a)/a, Xperp=xp))
# and both together
Xe2 = prp(B[2]['rep'][keep]); Xe1 = prp(B[1]['rep'][keep])
both = max(((w, mAP(L.coembed(L.coembed(Ae, Xe1, 0.05), Xe2, w)))
            for w in (0.05, 0.1, 0.2, 0.35)), key=lambda t: t[1])
print(f'{"MEAN + SPATIAL + DISPERSION":32s}{a:>9.4f}{both[1]:>9.4f}{both[0]:>7}'
      f'{100*(both[1]-a)/a:>+8.1f}%')
json.dump(dict(blocks=[{k: v for k, v in b.items() if k not in ('rep', 'M')} for b in B],
               add=rows, all_three=both[1]),
          open(f'{VN}/dispersion_map.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/dispersion_map.json')
