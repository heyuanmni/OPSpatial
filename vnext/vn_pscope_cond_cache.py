"""vNext -- PERISCOPE HeLa conditional cache, for external validation of the Funk result.

PERISCOPE is the right external test for two reasons, and one of them is uncomfortable:

  GOOD: 382 OR cutting controls against Funk's 28. Calibration on 28 genes has a CI so wide that
  lambda is a sanity check rather than a measurement -- the same encoder gave lambda 4.235 on Funk
  and 1.771 on PERISCOPE. This is where calibration is actually powered.

  HARD: PERISCOPE has far less neighbour signal. Measured previously, its top generalized
  eigenvalue is 0.24 against Funk's 6.86 -- ~24x less signal-to-noise -- and the vNext linear
  readout did not transfer (+2.4%/+3.3% size-matched). So a null sender result here is NOT
  evidence against Funk; it is expected even if Funk is entirely right. What PERISCOPE can do is
  (a) test calibration properly, and (b) test whether the RANKING of Funk's top senders replicates,
  which is a far weaker demand than reproducing the effect size.

Layout differs from Funk in ways that matter:
  PX_UM 0.3351 (not 0.2125) | `site` plays the role of `tile` | genes are strings, 20,421 of them
  | 341 raw features | 9 wells | patch = clone, guide = sgRNA, same cand/cdist K=24 graph.

usage: vn_pscope_cond_cache.py [spec] [outdir]
"""
import os, sys, time, glob, re
import numpy as np

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else f'/mnt/PERISCOPE/vnext/cond_cache_{SPEC}'
os.makedirs(OUT, exist_ok=True)
SRC = '/mnt/PERISCOPE/step19rich/prep'
PX_UM = 0.3351
FILES = sorted(glob.glob(f'{SRC}/HeLa__*.npz'))
print(f'{len(FILES)} HeLa wells -> {OUT}', flush=True)

# one gene index shared by every well, so embeddings line up across folds
genes = set()
for f in FILES:
    z = np.load(f, allow_pickle=True); genes |= set(np.unique(z['gene'].astype(str))); del z
GEN = np.array(sorted(genes)); GIDX = {g: i for i, g in enumerate(GEN)}
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in GEN])
print(f'{len(GEN):,} genes | {orm.sum()} OR controls | '
      f'nontargeting present: {"nontargeting" in GIDX}', flush=True)

z0 = np.load(FILES[0], allow_pickle=True)
FN = z0['featnames'].astype(str); del z0
NBRPAT = re.compile(r'(Neighbors|PercentTouching|FirstClosestDistance|SecondClosestDistance|'
                    r'AngleBetweenNeighbors|NumberOfNeighbors)', re.I)
KEEP = np.array([not NBRPAT.search(f) for f in FN])
print(f'{len(FN)} features -> {KEEP.sum()} targets ({(~KEEP).sum()} neighbourhood dropped)',
      flush=True)


def prep(M, code):
    """winsorise, block(site)-demean, standardise -- identical to vn_shared.prep"""
    M = np.asarray(M, np.float64)
    lo = np.nanquantile(M, 1e-3, axis=0); hi = np.nanquantile(M, 1 - 1e-3, axis=0)
    M = np.clip(np.nan_to_num(M), lo, hi)
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    M = M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                       for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    sd = M.std(0); sd[sd <= 0] = 1.0
    return M / sd


def mknn(cand, cd, k):
    """mutual k-NN on the cached K=24 candidate list, symmetrised and de-duplicated"""
    n, K = cand.shape
    rank = np.argsort(np.where(cd >= 0, cd, np.inf), axis=1)
    top = np.take_along_axis(cand, rank[:, :k], 1)
    td = np.take_along_axis(cd, rank[:, :k], 1)
    ego = np.repeat(np.arange(n), k); alt = top.ravel(); d = td.ravel()
    ok = (alt >= 0) & np.isfinite(d) & (d >= 0)
    ego, alt, d = ego[ok], alt[ok], d[ok]
    key = ego.astype(np.int64) * n + alt
    rev = alt.astype(np.int64) * n + ego
    mutual = np.isin(rev, key)                       # both directions present
    ego, alt, d = ego[mutual], alt[mutual], d[mutual]
    return ego, alt, d * PX_UM


t0 = time.time()
for f in FILES:
    w = os.path.basename(f)[:-4]
    o = f'{OUT}/{w}.npz'
    if os.path.exists(o):
        continue
    z = np.load(f, allow_pickle=True)
    site = z['site'].astype(np.int64)
    _, site = np.unique(site, return_inverse=True)     # compact site ids
    gene = np.array([GIDX[g] for g in z['gene'].astype(str)], np.int64)
    guide = z['guide'].astype(np.int64); patch = z['patch'].astype(np.int64)
    M = np.asarray(z['feats'], np.float64)
    xy = np.asarray(z['xy'], np.float64)
    cand, cd = z['cand'], z['cdist']
    n = M.shape[0]
    R = prep(M, site)[:, KEEP]
    del M
    e, a, dum = mknn(cand, cd, 4)
    same = guide[e] == guide[a]
    deg_all = np.bincount(e, minlength=n).astype(np.float32)
    deg_diff = np.bincount(e[~same], minlength=n).astype(np.float32)
    # raw density, rebuilt from the candidate graph (PERISCOPE has no B14 Z equivalent)
    dpx = np.where(cd >= 0, cd, np.inf)
    srt = np.sort(dpx, axis=1)
    nn1 = srt[:, 0] * PX_UM; nn2 = srt[:, 1] * PX_UM
    n30 = np.log1p((dpx * PX_UM <= 30).sum(1)); n60 = np.log1p((dpx * PX_UM <= 60).sum(1))
    bord = np.empty(n)
    for s in np.unique(site):
        msk = site == s; p = xy[msk]
        bord[msk] = np.minimum.reduce([p[:, 0] - p[:, 0].min(), p[:, 0].max() - p[:, 0],
                                       p[:, 1] - p[:, 1].min(), p[:, 1].max() - p[:, 1]])
    rho = np.column_stack([n30, n60, np.minimum(nn1, 150), np.minimum(nn2, 150),
                           (dpx * PX_UM <= 100).sum(1), deg_all, deg_diff,
                           bord * PX_UM]).astype(np.float32)
    np.savez(o, X=R.astype(np.float16), own=gene.astype(np.int32),
             guide=guide.astype(np.int32), gid=guide.astype(np.int32),
             pat=patch.astype(np.int32), tile=site.astype(np.int32), rho=rho,
             ego=e.astype(np.int32), alt=a.astype(np.int32),
             edist=dum.astype(np.float32), esame=same,
             plate=np.int8(FILES.index(f)))
    print(f'   {w}  n={n:,}  E={len(e):,}  deg_all={deg_all.mean():.2f} '
          f'deg_diff={deg_diff.mean():.2f} iso={100*(deg_diff==0).mean():.1f}% '
          f'[{time.time()-t0:.0f}s]', flush=True)
np.savez(f'{OUT}/_meta.npz', genes=GEN, targets=FN[KEEP], keep=KEEP, orm=orm, px_um=PX_UM,
         rho_names=np.array(['log1p_n30', 'log1p_n60', 'nn1_um', 'nn2_um', 'n100',
                             'deg_all', 'deg_diff', 'border_um']))
print(f'\nwrote {OUT} + _meta.npz')
