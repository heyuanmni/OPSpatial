"""vNext -- PCA vs the learned model, with the comparison made FAIR.

The first comparison handed PCA two advantages that had nothing to do with either method:

1. DIMENSION. PCA contrasts were 40-d, the learned model's 192-d, and the shuffle null scores
   ||contrast||. The network was accumulating noise over 152 dimensions PCA never saw. Both are
   now projected onto the SAME per-fold PCA basis before scoring.
2. METRIC. ||.|| weights every direction equally, but directions differ enormously in how much
   estimator noise they carry. Both are also scored in a noise-whitened metric built per fold
   from the SAME split-half noise covariance -- the project's established best linear readout.

Two further fixes (rho-marginalised SELF, and the full dose-response curve for DENSITY) require
re-extracting from the model and live in vn_cond_sweep.py.

usage: vn_cond_fair.py [npc] [nshuf]
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
FDR, MEDCHI2 = 0.05, 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
t0 = time.time()

MODELS = {'dl_m1n': f'{VN}/cond_out_gpu/M1n_*.npz', 'dl_m1d': f'{VN}/cond_out_m1d/M1d_*.npz'}
DL = {}
for nm, pat in MODELS.items():
    DL[nm] = {}
    for f in glob.glob(pat):
        z = np.load(f, allow_pickle=True)
        if 'd_self' not in z or int(z.get('perm', 0)) != 0:
            continue
        DL[nm][int(z['fold'])] = {k: np.asarray(z[k][:NG], np.float64) for k in ('d_self', 'd_nbr')}
    print(f'{nm}: folds {sorted(DL[nm])}', flush=True)
DL = {k: v for k, v in DL.items() if v}

Xs, OW, RH, PL, TI, EG, AL = [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); RH.append(z['rho']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); rho = np.concatenate(RH)
plate = np.concatenate(PL); tile = np.concatenate(TI).astype(np.int64)
ego = np.concatenate(EG); alt = np.concatenate(AL)
N, NF = X.shape
print(f'{N:,} cells | {len(ego):,} edges [{time.time()-t0:.0f}s]', flush=True)

FOLDS = sorted(set(plate.tolist()))
ESTS = ['pca'] + list(DL)
acc = {m_: {k: [] for k in ('d_self', 'd_nbr')} for m_ in ESTS}
for FO in FOLDS:
    trm = plate != FO
    sub = np.random.default_rng(7).choice(np.where(trm)[0], 1_000_000, replace=False)
    A = X[sub].astype(np.float64); mu = A.mean(0)
    _u, _s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    V = Vt[:NPC].T                                        # shared basis, training plates only
    te = np.where(~trm)[0]
    P = np.empty((len(te), NPC))
    for a in range(0, len(te), 2_000_000):
        P[a:a + 2_000_000] = (X[te[a:a + 2_000_000]].astype(np.float64) - mu) @ V
    ow, tl = own[te], tile[te]
    nt = int(tl.max()) + 1; ct = np.maximum(np.bincount(tl, minlength=nt), 1)
    P -= (np.stack([np.bincount(tl, weights=P[:, c], minlength=nt)
                    for c in range(NPC)], 1) / ct[:, None])[tl]
    cnt = np.maximum(np.bincount(ow, minlength=NG), 1)
    S = np.stack([np.bincount(ow, weights=P[:, c], minlength=NG)
                  for c in range(NPC)], 1) / cnt[:, None]
    acc['pca']['d_self'].append(S - S[orm].mean(0, keepdims=True))
    pos = np.full(N, -1, np.int64); pos[te] = np.arange(len(te))
    kk = (pos[ego] >= 0) & (pos[alt] >= 0)
    e, a2 = pos[ego[kk]], pos[alt[kk]]; dg = ow[a2]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[e, c], minlength=NG)
                  for c in range(NPC)], 1) / dc[:, None]
    acc['pca']['d_nbr'].append(B - B[orm].mean(0, keepdims=True))
    for nm in DL:                                         # FIX 1: same basis for every network
        if FO in DL[nm]:
            for k in ('d_self', 'd_nbr'):
                D = DL[nm][FO][k] @ V
                acc[nm][k].append(D - D[orm].mean(0, keepdims=True))
    print(f'  fold {FO} [{time.time()-t0:.0f}s]', flush=True)

NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
strata = np.digitize(NN, np.quantile(NN[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)


def score(O, D):
    out = {}
    for metric in ('norm', 'whitened'):
        if metric == 'whitened':                          # FIX 2: noise-whitened metric
            W = np.cov(D[m].T) / 2.0
            W = .9 * W + .1 * np.eye(W.shape[0]) * np.trace(W) / W.shape[0]
            ev, Ev = np.linalg.eigh(W)
            Wi = Ev @ np.diag(np.maximum(ev, 1e-12) ** -.5) @ Ev.T
            o = np.linalg.norm(O @ Wi, axis=1)
        else:
            o = np.linalg.norm(O, axis=1)
        A_ = np.zeros((NSH, NG))
        for i in range(NSH):
            p = np.arange(NG)
            for s in np.unique(strata):
                idx = np.where(strata == s)[0]
                p[idx] = idx[rng.permutation(len(idx))]
            A_[i] = o[p]
        z = (o - A_.mean(0)) / A_.std(0).clip(min=1e-12)
        pv = 2 * stats.norm.sf(np.abs(z)); ps = np.sort(pv[m]); M = len(ps)
        sig = ps <= FDR * np.arange(1, M + 1) / M
        thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
        out[metric] = dict(lam=float(np.median(z[orm] ** 2) / MEDCHI2),
                           calls=int(((pv <= thr) & m).sum()),
                           or_calls=int(((pv <= thr) & orm).sum()),
                           top=[str(genes[i]) for i in np.argsort(-z)[:8] if m[i]][:5])
    return out


# METRIC- AND CALIBRATION-FREE COMPARISON. Call counts depend on which norm is used and on how
# conservative each estimator's null happens to be, so they cannot settle "which is better".
# Split-half reliability can: fit on folds 0-3 and 4-7 and correlate. It asks directly how well
# each estimator pins down the SAME per-gene quantity, with no metric and no null involved.
print('\nSPLIT-HALF RELIABILITY of the contrast (metric-free, calibration-free)')
print(f'{"contrast":10s}{"estimator":10s}{"r(half0, half1)":>18}{"r, top-decile |effect|":>26}')
print('-' * 66)
REL = {}
for k in ('d_self', 'd_nbr'):
    for est in ESTS:
        if not acc[est][k]:
            continue
        S = np.stack(acc[est][k]); h = len(S) // 2
        A_, B_ = S[:h].mean(0), S[h:].mean(0)
        mag = np.linalg.norm((A_ + B_) / 2, axis=1)
        strong = m & (mag >= np.quantile(mag[m], .9))
        def rr(sel):
            x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
            return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
        print(f'{k if est == ESTS[0] else "":10s}{est:10s}{rr(m):>18.4f}{rr(strong):>26.4f}')
        REL[f'{k}|{est}'] = dict(all=rr(m), strong=rr(strong))
    print()
json.dump(REL, open(f'{VN}/cond_reliability.json', 'w'), indent=1, default=float)

print(f'\nFAIR COMPARISON -- both on the same {NPC}-PC basis, same null, same FDR')
print(f'{"contrast":10s}{"est":8s}{"metric":11s}{"lambda_OR":>11}{"calls":>8}{"OR calls":>10}')
print('-' * 68)
RES = {}
for k in ('d_self', 'd_nbr'):
    for est in ESTS:
        if not acc[est][k]:
            continue
        S = np.stack(acc[est][k]); h = len(S) // 2
        r = score(S.mean(0), S[:h].mean(0) - S[h:].mean(0))
        for metric in ('norm', 'whitened'):
            v = r[metric]
            lab = k if (metric == 'norm' and est == 'pca') else ''
            print(f'{lab:10s}{est:8s}{metric:11s}{v["lam"]:>11.3f}'
                  f'{v["calls"]:>8}{v["or_calls"]:>10}')
        RES[f'{k}|{est}'] = r
    print()
for k in ('d_self', 'd_nbr'):
    for est in ESTS:
        if f'{k}|{est}' in RES:
            print(f'   {k:10s}{est:9s}{", ".join(RES[f"{k}|{est}"]["whitened"]["top"])}')
json.dump(RES, open(f'{VN}/cond_fair.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_fair.json')
