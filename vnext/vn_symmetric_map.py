"""vNext -- the additivity test with BOTH arms given identical statistical treatment.

Every previous run gave the spatial arm a variance-aware readout (whitening by its own noise
covariance from the plate-group split-half) and the autonomous arm PC truncation only, because no
autonomous split-half existed. This scores both arms three ways -- raw, best PC, best whitened --
off their own split-halves, and redoes the co-embedding with each arm at its own best.

Reported for the conditioned profile (A_cond, what every previous number used) and the total one
(A_total, no degree partialling).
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
assert (genes == A['genes'].astype(str)).all()
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and ok[i]])
gk = genes[keep]; gts = L.all_gts(gk)
print(f'{len(gk)} genes scored\n')
prp = lambda X: L.blockprep(np.nan_to_num(np.asarray(X, float)) /
                            L.mad_scale(np.nan_to_num(np.asarray(X, float))), 'mag')


def mAP(X, only='CORUM_filtered'):
    Cm = L.cos(prp(X[keep]) if len(X) == len(genes) else prp(X))
    return float(np.nanmean(L.ap_per_gene(Cm, gts[only])[1]))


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
    return dict(name=nm, rel=rel, lam1=float(lam[0]), raw=mAP(M),
                pca=pca[kp], kp=kp, wh=wh[kw], kw=kw, rep=best,
                which='whitened' if wh[kw] >= pca[kp] else 'PCA')


blocks = [block('SPATIAL  S', H['S0'], H['S1']),
          block('AUTO  A_cond', A['auto_cond_0'], A['auto_cond_1']),
          block('AUTO  A_total', A['auto_total_0'], A['auto_total_1'])]
print(f'{"block":18s}{"rel":>8}{"lam1":>9}{"raw":>9}{"bestPCA":>9}{"(k)":>6}'
      f'{"bestWH":>9}{"(k)":>6}{"gain":>9}')
print('-'*83)
for b in blocks:
    print(f'{b["name"]:18s}{b["rel"]:>8.3f}{b["lam1"]:>9.2f}{b["raw"]:>9.4f}'
          f'{b["pca"]:>9.4f}{b["kp"]:>6}{b["wh"]:>9.4f}{b["kw"]:>6}'
          f'{100*(b["wh"]-b["pca"])/b["pca"]:>+8.1f}%')
S = blocks[0]
print(f'\nADDITIVITY with both arms at their own best readout')
print(f'{"autonomous arm":18s}{"A":>9}{"A+S":>9}{"(w)":>7}{"delta":>9}{"S_perp":>9}')
print('-'*62)
rows = []
for b in blocks[1:]:
    Ae = prp(b['rep'][keep]); Se = prp(S['rep'][keep])
    a = mAP(Ae)
    best = max(((w, mAP(L.coembed(Ae, Se, w))) for w in (0.05, 0.1, 0.2, 0.35, 0.5)),
               key=lambda t: t[1])
    Sp, _r2, _p = L.crossfit_resid(Se, Ae)
    sp = mAP(prp(Sp))
    print(f'{b["name"]:18s}{a:>9.4f}{best[1]:>9.4f}{best[0]:>7}'
          f'{100*(best[1]-a)/a:>+8.1f}%{sp:>9.4f}')
    rows.append(dict(arm=b['name'], A=a, AS=best[1], w=best[0],
                     delta=100*(best[1]-a)/a, Sperp=sp))
json.dump(dict(blocks=[{k: v for k, v in b.items() if k != 'rep'} for b in blocks], add=rows),
          open(f'{VN}/symmetric_map.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/symmetric_map.json')
