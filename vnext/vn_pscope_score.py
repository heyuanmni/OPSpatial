"""vNext -- score the PERISCOPE conditional fits: calibration, then replication.

PERISCOPE answers a different question from Funk, and only one of the two well.

  CALIBRATION is what it is for. Funk has 28 OR cutting controls, so lambda_OR there is a
  sanity check with a CI wide enough to hide a factor of two. PERISCOPE has 382. This is the
  first time the calibration of the conditional contrasts is actually measured rather than
  gestured at, and it is the place where M1n's rank-64 bottleneck was predicted to fail:
  a shared 64-d subspace entangles the controls with real genes, so the controls stop being
  null. On Funk that showed up as sender lambda 6.34 (M1n) vs 0.72 (M1d) on 28 controls.

  REPLICATION it can only test weakly, and the reason is structural, not statistical: the two
  screens share ZERO feature names. Funk images DAPI/tubulin/gH2AX/phalloidin under its own
  naming; PERISCOPE is full Cell Painting under CellProfiler naming. There is no common basis
  in which to correlate contrast VECTORS. What survives is gene-level: 4,868 of Funk's 5,050
  genes are present, so per-gene effect MAGNITUDE can be ranked in both and compared. A null
  result here is weak evidence -- different channels measure different biology -- but a
  positive result is strong, because nothing in the pipeline couples the two screens.

usage: vn_pscope_score.py [nshuf]
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

PV = '/mnt/PERISCOPE/vnext'; FV = '/mnt/SPATIAL/vnext'
NSH = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
FDR, MEDCHI2 = 0.05, 0.45493642311957305
CONTRASTS = ('d_self', 'd_nbr', 'd_dens')
t0 = time.time()

M = np.load(f'{PV}/cond_cache_mknn4/_meta.npz', allow_pickle=True)
genes = M['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')
print(f'PERISCOPE: {NG:,} genes | {orm.sum()} OR controls | {ntc.sum()} nontargeting', flush=True)

# ---- load fits, averaged over the 9 leave-one-plate-out folds -------------------------------
ARCH = {}
for f in sorted(glob.glob(f'{PV}/cond_out/*.npz')):
    z = np.load(f, allow_pickle=True)
    if int(z.get('perm', 0)) != 0:
        continue
    a = str(z['arch']); fo = int(z['fold'])
    d = ARCH.setdefault(a, {})
    d[fo] = {k: np.asarray(z[k], np.float64) for k in CONTRASTS}
    d[fo]['cnt'] = np.asarray(z['cnt'], np.float64)
    d[fo]['R2'] = float(z['R2'])
for a in ARCH:
    print(f'  {a}: folds {sorted(ARCH[a])}  meanR2 {np.mean([ARCH[a][f]["R2"] for f in ARCH[a]]):+.6f}',
          flush=True)

NN = np.mean([ARCH[a][f]['cnt'] for a in ARCH for f in ARCH[a]], 0)
m = (~orm) & (~ntc) & (NN > 0)
strata = np.digitize(NN, np.quantile(NN[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)
print(f'{int(m.sum()):,} scorable genes | median support {np.median(NN[m]):.0f} cells/gene\n', flush=True)


def score(O, D):
    """O = mean contrast (OR-referenced). D = split-half difference, the noise estimate."""
    out = {}
    for metric in ('norm', 'whitened'):
        if metric == 'whitened':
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
        pv = 2 * stats.norm.sf(np.abs(z)); ps = np.sort(pv[m]); MM = len(ps)
        sig = ps <= FDR * np.arange(1, MM + 1) / MM
        thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
        out[metric] = dict(lam=float(np.median(z[orm] ** 2) / MEDCHI2),
                           calls=int(((pv <= thr) & m).sum()),
                           or_calls=int(((pv <= thr) & orm).sum()),
                           top=[str(genes[i]) for i in np.argsort(-z)[:12] if m[i]][:6],
                           mag=o)
    return out


ACC, RES, REL = {}, {}, {}
for a in sorted(ARCH):
    FO = sorted(ARCH[a]); h = len(FO) // 2
    ACC[a] = {}
    for k in CONTRASTS:
        S = np.stack([ARCH[a][f][k] for f in FO])
        S = S - S[:, orm].mean(1, keepdims=True)          # OR is the reference level
        ACC[a][k] = S
        A_, B_ = S[:h].mean(0), S[h:].mean(0)
        mag = np.linalg.norm((A_ + B_) / 2, axis=1)
        strong = m & (mag >= np.quantile(mag[m], .9))
        def rr(sel):
            x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
            return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
        REL[f'{k}|{a}'] = dict(all=rr(m), strong=rr(strong))
        RES[f'{k}|{a}'] = score(S.mean(0), A_ - B_)
        print(f'  scored {k} {a} [{time.time()-t0:.0f}s]', flush=True)

print(f'\n{"="*86}\nCALIBRATION on {int(orm.sum())} OR cutting controls  (Funk had 28)')
print(f'{"contrast":10s}{"arch":7s}{"metric":11s}{"lambda_OR":>11}{"calls":>8}{"OR calls":>10}   top genes')
print('-' * 100)
for k in CONTRASTS:
    for a in sorted(ARCH):
        for metric in ('norm', 'whitened'):
            v = RES[f'{k}|{a}'][metric]
            lab = k if (metric == 'norm' and a == sorted(ARCH)[0]) else ''
            print(f'{lab:10s}{a:7s}{metric:11s}{v["lam"]:>11.3f}{v["calls"]:>8}{v["or_calls"]:>10}'
                  f'   {", ".join(v["top"][:4])}')
    print()

print(f'{"="*86}\nSPLIT-HALF RELIABILITY (folds 0-3 vs 4-8), metric-free')
print(f'{"contrast":10s}{"arch":7s}{"r(all)":>12}{"r(top decile)":>16}')
print('-' * 46)
for k in CONTRASTS:
    for a in sorted(ARCH):
        r = REL[f'{k}|{a}']
        print(f'{k if a == sorted(ARCH)[0] else "":10s}{a:7s}{r["all"]:>12.4f}{r["strong"]:>16.4f}')

json.dump({'calibration': {kk: {mm: {x: vv[mm][x] for x in ('lam', 'calls', 'or_calls', 'top')}
                                for mm in ('norm', 'whitened')} for kk, vv in RES.items()},
           'reliability': REL,
           'n_or': int(orm.sum()), 'n_scored': int(m.sum())},
          open(f'{PV}/cond_pscope_score.json', 'w'), indent=1, default=float)
np.savez(f'{PV}/cond_pscope_contrasts.npz', genes=genes, orm=orm, ntc=ntc, cnt=NN,
         **{f'{a}_{k}': ACC[a][k].mean(0).astype(np.float32) for a in ACC for k in CONTRASTS},
         **{f'{a}_{k}_mag': RES[f'{k}|{a}']['whitened']['mag'].astype(np.float32)
            for a in ACC for k in CONTRASTS})
print(f'\nwrote {PV}/cond_pscope_score.json + cond_pscope_contrasts.npz [{time.time()-t0:.0f}s]')
