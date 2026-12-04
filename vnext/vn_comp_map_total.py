"""vNext -- does the composition-corrected spatial signature add to autonomous in mAP?

S_current[g] = S_corrected[g] + C[g],  C[g] = mean autonomous profile of g's neighbours.

C is small (13% of |S|) and anti-aligned with A (cos -0.27), so it barely moved the concordance.
The question here is whether it moves the RETRIEVAL result -- the project's central negative
finding that A+S ~= A. If removing a term that is anti-aligned with A sharpens the spatial
signature, the corrected S should retrieve better and might finally add.

Blocks, all scored identically against the established bars (A best-PC 0.1649, S whitened 0.0539):
  S            as reported
  S - C        composition-corrected
  C            the composition term ALONE -- a control: if C retrieves CORUM on its own, the
               estimator has been carrying a compositional artifact that encodes gene identity

C is subtracted identically from both halves, so the noise covariance W = cov(S0-S1)/2 is
unchanged and only the signal term B moves -- which is what a systematic correction should do.
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

VN = '/mnt/SPATIAL/vnext'
SHRINK, RANKS = 0.10, (5, 10, 20, 40, 80, 150, 202)
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
Zc = np.load(f'{VN}/composition_term.npz', allow_pickle=True)
TT = np.load(f'{VN}/auto_total.npz', allow_pickle=True)
genes = H['genes'].astype(str)
assert (genes == Zc['genes'].astype(str)).all()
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


def mAP(X, only=None):
    Cm = L.cos(prp(X[keep]) if len(X) == len(genes) else prp(X))
    it = gts.items() if only is None else [(only, gts[only])]
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, a)[1])) for gn, a in it}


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
S0, S1, Cg = ctr(H['S0']), ctr(H['S1']), ctr(np.asarray(Zc['Cterm'], float))
BLK = [('S  (as reported)', S0, S1),
       ('S - C  (corrected)', S0 - Cg, S1 - Cg),
       ('C  (composition only)', Cg, Cg)]

A202 = ctr(np.asarray(TT['auto_total'], float)); muA = A202[ok].mean(0)
_u, _s, VtA = np.linalg.svd(A202[ok]-muA, full_matrices=False)
apca = {k: mAP(((A202-muA) @ VtA[:k].T), 'CORUM_filtered')['CORUM_filtered']
        for k in RANKS if k <= 202}
kA = max(apca, key=apca.get); Abest = (A202-muA) @ VtA[:kA].T
print(f'AUTONOMOUS  best PC {apca[kA]:.4f} at rank {kA}\n')

out = []
for nm, a0, a1 in BLK:
    M = 0.5*(a0+a1); D = a0-a1
    rel = float(np.corrcoef((a0[ok]-a0[ok].mean(0)).ravel(),
                            (a1[ok]-a1[ok].mean(0)).ravel())[0, 1]) if not np.allclose(a0, a1) else 1.0
    mu = M[ok].mean(0); _u, _s, Vt = np.linalg.svd(M[ok]-mu, full_matrices=False)
    pca = {k: mAP(((M-mu) @ Vt[:k].T), 'CORUM_filtered')['CORUM_filtered']
           for k in RANKS if k <= M.shape[1]}
    if np.allclose(a0, a1):
        wh, lam1, kb, best = dict(pca), 0.0, max(pca, key=pca.get), None
        rep = (M-mu) @ Vt[:max(pca, key=pca.get)].T
    else:
        P, lam = whiten_basis(M, D); lam1 = float(lam[0])
        wh = {k: mAP((M @ P[:, :k]), 'CORUM_filtered')['CORUM_filtered'] for k in RANKS}
        kb = max(wh, key=wh.get)
        rep = (M @ P[:, :kb]) if max(wh.values()) >= max(pca.values()) else \
              ((M-mu) @ Vt[:max(pca, key=pca.get)].T)
    out.append(dict(name=nm, rel=rel, lam1=lam1, raw=mAP(M, 'CORUM_filtered')['CORUM_filtered'],
                    pca=max(pca.values()), kpca=max(pca, key=pca.get),
                    wh=max(wh.values()), kwh=kb, rep=rep))
print(f'{"block":26s}{"rel":>8}{"lam1":>8}{"raw":>9}{"bestPCA":>9}{"(k)":>6}{"bestWH":>9}{"(k)":>6}')
print('-'*81)
for r in out:
    print(f'{r["name"]:26s}{r["rel"]:>8.3f}{r["lam1"]:>8.2f}{r["raw"]:>9.4f}'
          f'{r["pca"]:>9.4f}{r["kpca"]:>6}{r["wh"]:>9.4f}{r["kwh"]:>6}')

Aemb = prp(Abest[keep])
print(f'\n{"block":26s}{"A":>9}{"A+S":>9}{"(w)":>7}{"delta":>9}{"S_perp":>9}')
print('-'*70)
rows = []
for r in out:
    Semb = prp(r['rep'][keep])
    best = max(((w, mAP(L.coembed(Aemb, Semb, w), 'CORUM_filtered')['CORUM_filtered'])
                for w in (0.05, 0.1, 0.2, 0.35, 0.5)), key=lambda t: t[1])
    Sp, _r2, _p = L.crossfit_resid(Semb, Aemb)
    sperp = mAP(prp(Sp), 'CORUM_filtered')['CORUM_filtered']
    d = 100*(best[1]-apca[kA])/apca[kA]
    print(f'{r["name"]:26s}{apca[kA]:>9.4f}{best[1]:>9.4f}{best[0]:>7}{d:>+8.1f}%{sperp:>9.4f}')
    rows.append(dict(name=r['name'], A=apca[kA], AS=best[1], w=best[0], delta=d, Sperp=sperp,
                     raw=r['raw'], pca=r['pca'], wh=r['wh'], rel=r['rel'], lam1=r['lam1']))
json.dump(dict(A_best=apca[kA], A_rank=int(kA), rows=rows),
          open(f'{VN}/comp_map_total.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/comp_map_total.json')
