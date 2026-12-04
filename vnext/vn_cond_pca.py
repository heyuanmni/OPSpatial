"""vNext -- the PCA baseline: can the three contrasts be had with no learning at all?

The deliverable is three per-gene contrast vectors, not a prediction score. So the honest baseline
is not "a simpler network" but "no network": project cells onto the top-k PCs, then take group
means and within-gene regression slopes. Same folds, same OR referencing, same shuffle null, same
FDR -- only the estimator changes.

  SELF(g)    mean PC score over g's own cells                  - mean over OR cells
  SENDER(g)  mean PC score over cells contacting a g-donor     - same for OR donors
             (different-guide edges only; keyed on the DONOR, as the estimator does)
  DENSITY(g) within-gene OLS slope of PC score on rho          - same slope at OR

All three are closed-form. If they match the learned model's calls and gene rankings, the network
is buying convenience and scalability rather than information -- which is a perfectly good reason
to keep it, but should be stated rather than assumed.

usage: vn_cond_pca.py [npc] [nshuf]
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
FDR, MEDCHI2 = 0.05, 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
t0 = time.time()

Xs, OW, RH, PL, TI, EG, AL, ES = [], [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); RH.append(z['rho']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    k = ~z['esame']                                    # different-guide edges only
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); rho = np.concatenate(RH)
plate = np.concatenate(PL); tile = np.concatenate(TI).astype(np.int64)
ego = np.concatenate(EG); alt = np.concatenate(AL)
N, NF = X.shape
print(f'{N:,} cells | {len(ego):,} different-guide edges | {NF} feats [{time.time()-t0:.0f}s]', flush=True)

FOLDS = sorted(set(plate.tolist()))
DEG = 5                                                # rho column: graph degree (all edges)
KEYS = ('d_self', 'd_nbr', 'd_dens')
acc = {k: [] for k in KEYS}
for FO in FOLDS:
    trm = plate != FO
    sub = np.random.default_rng(7).choice(np.where(trm)[0], 1_000_000, replace=False)
    A = X[sub].astype(np.float64); mu = A.mean(0)
    _u, _s, Vt = np.linalg.svd(A - mu, full_matrices=False)
    V = Vt[:NPC].T                                     # PCA basis from TRAINING plates only
    te = np.where(~trm)[0]                             # held-out plate, matching the DL folds
    P = np.empty((len(te), NPC), np.float64)
    for a in range(0, len(te), 2_000_000):
        P[a:a+2_000_000] = (X[te[a:a+2_000_000]].astype(np.float64) - mu) @ V
    ow, rh, tl = own[te], rho[te], tile[te]
    # tile-centre the PC scores so group means are not tile composition
    nt = int(tl.max()) + 1; ct = np.maximum(np.bincount(tl, minlength=nt), 1)
    P -= (np.stack([np.bincount(tl, weights=P[:, c], minlength=nt) for c in range(NPC)], 1) / ct[:, None])[tl]
    cnt = np.maximum(np.bincount(ow, minlength=NG), 1)
    S = np.stack([np.bincount(ow, weights=P[:, c], minlength=NG) for c in range(NPC)], 1) / cnt[:, None]
    acc['d_self'].append(S - S[orm].mean(0, keepdims=True))
    # SENDER: recipient PC score accumulated against the DONOR's gene
    pos = np.full(N, -1, np.int64); pos[te] = np.arange(len(te))
    kk = (pos[ego] >= 0) & (pos[alt] >= 0)
    e, a2 = pos[ego[kk]], pos[alt[kk]]
    dg = ow[a2]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[e, c], minlength=NG) for c in range(NPC)], 1) / dc[:, None]
    acc['d_nbr'].append(B - B[orm].mean(0, keepdims=True))
    # DENSITY: within-gene OLS slope of PC score on rho, tile-centred
    d = rh[:, DEG].astype(np.float64)
    d -= (np.bincount(tl, weights=d, minlength=nt) / ct)[tl]
    sx = np.bincount(ow, weights=d, minlength=NG); sxx = np.bincount(ow, weights=d * d, minlength=NG)
    den = np.maximum(sxx - sx * sx / cnt, 1e-9)
    sl = np.stack([(np.bincount(ow, weights=d * P[:, c], minlength=NG)
                    - sx * np.bincount(ow, weights=P[:, c], minlength=NG) / cnt) / den
                   for c in range(NPC)], 1)
    acc['d_dens'].append(sl - sl[orm].mean(0, keepdims=True))
    print(f'  fold {FO} done [{time.time()-t0:.0f}s]', flush=True)

OBS = {k: np.mean(acc[k], 0) for k in KEYS}
NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
strata = np.digitize(NN, np.quantile(NN[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)
QN = {'d_self': '(iii) SELF   perturbed vs control',
      'd_nbr':  '(i)   SENDER neighbour of g vs of control',
      'd_dens': '(ii)  DENSITY effect modification'}
print(f'\nPCA BASELINE ({NPC} PCs, no learning)   shuffle null, {NSH} draws')
print(f'{"question":42s}{"lambda_OR":>11}{"calls":>8}{"OR calls":>10}')
print('-' * 71)
out = {}
for k in KEYS:
    o = np.linalg.norm(OBS[k], axis=1)
    A_ = np.zeros((NSH, NG))
    for i in range(NSH):
        p = np.arange(NG)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]; p[idx] = idx[rng.permutation(len(idx))]
        A_[i] = o[p]
    z = (o - A_.mean(0)) / A_.std(0).clip(min=1e-12)
    pv = 2 * stats.norm.sf(np.abs(z)); ps = np.sort(pv[m]); M = len(ps)
    sig = ps <= FDR * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    lam = float(np.median(z[orm] ** 2) / MEDCHI2)
    print(f'{QN[k]:42s}{lam:>11.3f}{int(((pv<=thr)&m).sum()):>8}{int(((pv<=thr)&orm).sum()):>10}')
    out[k] = dict(lam=lam, calls=int(((pv <= thr) & m).sum()), or_calls=int(((pv <= thr) & orm).sum()),
                  top=[str(genes[i]) for i in np.argsort(-z)[:8] if m[i]][:6], z=z)
print()
for k in KEYS: print(f'   {QN[k]:42s}{", ".join(out[k]["top"])}')
np.savez(f'{VN}/cond_pca.npz', genes=genes, **{f'z_{k}': out[k]['z'] for k in out},
         **{f'obs_{k}': OBS[k] for k in OBS}, npc=NPC)
json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'z'} for k, v in out.items()},
          open(f'{VN}/cond_pca.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_pca.npz/.json')
