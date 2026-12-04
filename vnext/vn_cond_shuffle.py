"""vNext -- the null that cannot collapse: post-hoc stratified shuffle of FITTED contrasts.

A label-permutation null is invalid for an embedding estimator: measured, the permuted-label
contrasts shrink to 0.190x (d_self) and 0.485x (d_nbr) of their real magnitude, because with no
learnable gene signal weight decay pulls the embeddings to zero. The density term is untouched
(ratio 1.013) precisely because MLP(rho) does not depend on gene labels -- which is what confirms
the mechanism.

This null instead shuffles the FITTED contrast vectors among genes, within strata of cells-per-gene.
It preserves the magnitude distribution exactly (so it cannot collapse), costs no retraining, and
tests the right question: is gene g's contrast specifically associated with gene g, as opposed to
being an arbitrary vector of that size drawn from a gene with comparable support?

Calibration is reported on the OR controls with the caveat, now measured, that they are NOT a null
set -- they reproduce across plate folds at r = 0.97 (d_self) and 0.86 (d_nbr), nearly as strongly
as real genes. Under a shuffle null that is not fatal the way it was for the permutation null,
because the shuffle asks about gene-specific ASSIGNMENT rather than about magnitude.

usage: vn_cond_shuffle.py [arch] [nshuf] [fdr]
"""
import os, sys, glob, re, json
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
NSH = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
FDR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
MEDCHI2 = 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
real, cnt = {}, {}
for f in glob.glob(f'{VN}/cond_out_gpu/{ARCH}_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_self' not in z or int(z.get('perm', 0)) != 0: continue
    real[int(z['fold'])] = {k: z[k] for k in ('d_self', 'd_nbr', 'd_dens')}
    cnt[int(z['fold'])] = z['cnt']
FO = sorted(real)
W = real[FO[0]]['d_self'].shape[0]
orm = np.concatenate([np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes]),
                      np.zeros(max(0, W - len(genes)), bool)])[:W]
ntc = np.concatenate([np.char.startswith(genes, 'nontarget'),
                      np.zeros(max(0, W - len(genes)), bool)])[:W]
NP = W - len(genes)
ntcps = np.zeros(W, bool)
if NP > 0: ntcps[len(genes):] = True
N = np.mean([cnt[f] for f in FO], 0)[:W]
print(f'{ARCH}: {len(FO)} folds, {W} rows ({NP} NTC pseudo-genes)\n')

# M1n has no gene x density interaction by construction, so dmu/drho is identical for every gene
# and d_dens is structurally zero -- reporting a test on it would be reporting floating-point noise.
KEYS = [k for k in ('d_self', 'd_nbr', 'd_dens')
        if np.linalg.norm(np.mean([real[f][k] for f in FO], 0)) > 1e-8 * W]
drop = set(('d_self', 'd_nbr', 'd_dens')) - set(KEYS)
if drop:
    print(f'skipping {sorted(drop)}: structurally zero for {ARCH} '
          f'(no gene x density interaction in this architecture -- use M2 for question ii)\n')

m = (~orm) & (~ntc) & (~ntcps)
strata = np.digitize(N, np.quantile(N[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)
QN = {'d_self': '(iii) SELF   perturbed vs control',
      'd_nbr':  '(i)   SENDER neighbour of g vs of control',
      'd_dens': '(ii)  DENSITY effect modification'}
out = {}
print(f'{"question":42s}{"lambda_OR":>11}{"calls":>8}{"OR calls":>10}{"NTCps calls":>13}')
print('-' * 84)
for k in KEYS:
    O = np.mean([real[f][k] for f in FO], 0)
    o = np.linalg.norm(O, axis=1)
    acc = np.zeros((NSH, W))
    for i in range(NSH):
        p = np.arange(W)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            p[idx] = idx[rng.permutation(len(idx))]
        acc[i] = o[p]
    z = (o - acc.mean(0)) / acc.std(0).clip(min=1e-12)
    pv = 2 * stats.norm.sf(np.abs(z))
    ps = np.sort(pv[m]); M = len(ps); sig = ps <= FDR * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    lam = float(np.median(z[orm] ** 2) / MEDCHI2)
    ca, oc, nc = int(((pv <= thr) & m).sum()), int(((pv <= thr) & orm).sum()), int(((pv <= thr) & ntcps).sum())
    print(f'{QN[k]:42s}{lam:>11.3f}{ca:>8}{oc:>10}{nc:>13}')
    top = [str(genes[i]) for i in np.argsort(-z)[:10] if i < len(genes) and m[i]][:6]
    out[k] = dict(lam=lam, calls=ca, or_calls=oc, ntcps_calls=nc, top=top, z=z)
print()
for k in KEYS: print(f'   {QN[k]:42s}{", ".join(out[k]["top"])}')
json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'z'} for k, v in out.items()},
          open(f'{VN}/cond_shuffle_{ARCH}.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/cond_shuffle_{ARCH}.npz', genes=genes,
         **{f'z_{k}': out[k]['z'] for k in out}, n=N, strata=strata)
print(f'\nwrote {VN}/cond_shuffle_{ARCH}.npz/.json')
