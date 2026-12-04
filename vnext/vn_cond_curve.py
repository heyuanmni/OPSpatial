"""vNext -- the one contrast where the network is NOT dominated by closed form.

For an additive model the closed form is optimal. M1n's mu is linear in the gene terms, so the
MSE-minimising U[g] IS the per-gene mean residual and V[g] IS the donor-keyed mean -- exactly what
PCA computes exactly and SGD only approximates. Measured: r = 0.936 between the two self contrasts,
i.e. the network's estimate is the same quantity plus optimisation noise. No tuning fixes that, and
questions (i) and (iii) should simply use the closed form.

Question (ii) is different. The network learns a NONLINEAR density response -- its single largest
genuine win was M0n vs M0 = -3.07e-02 -- and M2's FiLM makes that response gene-specific. PCA's
within-gene OLS slope is linear by construction and cannot represent a curve at all.

The first evaluation destroyed this advantage: gamma(g) was extracted as a finite difference at
+/- 0.5 SD, collapsing the learned curve to a single local slope, i.e. precisely the linear
quantity PCA computes in closed form. This scores the CURVE instead.

  d_curve(g)  = mu(g, rho) over a 9-point grid, OR-referenced at every rho   (NG, 9, NF)
  LINEAR part = the best straight line through the curve  -> what PCA can also see
  CURVATURE   = the residual after removing that line     -> what PCA structurally cannot see

If the curvature term carries calibrated, reproducible signal, the network is measuring something
no closed-form group statistic can, and that is a real win rather than a tuned one.

usage: vn_cond_curve.py [npc] [nshuf]
"""
import os, sys, glob, re, json
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
FDR, MEDCHI2 = 0.05, 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')

C, cnt = {}, {}
for f in glob.glob(f'{VN}/cond_out_curve/M2_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_curve' not in z:
        continue
    C[int(z['fold'])] = np.asarray(z['d_curve'][:NG], np.float64)
    cnt[int(z['fold'])] = z['cnt'][:NG]
    GRID = np.asarray(z['rho_grid'], np.float64)
FO = sorted(C)
if not FO:
    print('no d_curve yet'); sys.exit(0)
K = C[FO[0]].shape[1]
print(f'{len(FO)} folds | rho grid {K} points: {np.round(GRID, 2)}\n')

CUR = np.mean([C[f] for f in FO], 0)                       # (NG, K, NF)
NN = np.mean([cnt[f] for f in FO], 0)
m = (~orm) & (~ntc) & (NN > 0)

# decompose the curve into the part a straight line can explain and the part it cannot
g = GRID - GRID.mean()
lin = (CUR * g[None, :, None]).sum(1) / (g ** 2).sum()     # (NG, NF) slope
fit = lin[:, None, :] * g[None, :, None] + CUR.mean(1)[:, None, :]
CRV = CUR - fit                                            # curvature: invisible to PCA
print(f'energy split of the dose-response curve')
tot = (CUR[m] ** 2).sum()
print(f'   linear-in-rho   {100*((fit[m]-CUR[m].mean(1)[:,None,:])**2).sum()/tot:5.1f}%   (PCA can see this)')
print(f'   curvature       {100*(CRV[m]**2).sum()/tot:5.1f}%   (PCA cannot)\n')

strata = np.digitize(NN, np.quantile(NN[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)


def score(O, lab):
    o = np.linalg.norm(O.reshape(NG, -1), axis=1)
    A = np.zeros((NSH, NG))
    for i in range(NSH):
        p = np.arange(NG)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            p[idx] = idx[rng.permutation(len(idx))]
        A[i] = o[p]
    z = (o - A.mean(0)) / A.std(0).clip(min=1e-12)
    pv = 2 * stats.norm.sf(np.abs(z)); ps = np.sort(pv[m]); M = len(ps)
    sig = ps <= FDR * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    lam = float(np.median(z[orm] ** 2) / MEDCHI2)
    top = [str(genes[i]) for i in np.argsort(-z)[:8] if m[i]][:5]
    print(f'{lab:34s}{lam:>10.3f}{int(((pv<=thr)&m).sum()):>8}{int(((pv<=thr)&orm).sum()):>10}'
          f'   {", ".join(top)}')
    return dict(lam=lam, calls=int(((pv <= thr) & m).sum()),
                or_calls=int(((pv <= thr) & orm).sum()), top=top, z=z)


print(f'{"contrast":34s}{"lambda_OR":>10}{"calls":>8}{"OR calls":>10}   top genes')
print('-' * 104)
out = {}
out['full_curve'] = score(CUR, 'full dose-response curve (DL)')
out['linear'] = score(lin[:, None, :], 'linear part only (PCA-equivalent)')
out['curvature'] = score(CRV, 'CURVATURE only (DL-exclusive)')
pj = f'{VN}/cond_pca.json'
if os.path.exists(pj):
    p = json.load(open(pj))['d_dens']
    print(f'\n{"PCA within-gene OLS slope":34s}{p["lam"]:>10.3f}{p["calls"]:>8}{p["or_calls"]:>10}'
          f'   {", ".join(p["top"][:5])}')
json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'z'} for k, v in out.items()},
          open(f'{VN}/cond_curve.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/cond_curve.npz', genes=genes, curve=CUR.astype(np.float32),
         curvature=CRV.astype(np.float32), grid=GRID,
         **{f'z_{k}': v['z'] for k, v in out.items()})
print(f'\nwrote {VN}/cond_curve.npz/.json')
