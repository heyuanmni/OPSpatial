"""vNext -- PERISCOPE transfer arm.  Every choice was frozen on Funk first (see FROZEN.json).

The same recipe, applied to a genome-wide screen in two cell lines:
  X40_total from cell-intrinsic features only, frozen scaling + PCA on training plates
  cross-fitted autonomous residualisation on held-out plates
  clone-adaptive founder weights from the pre-exclusion candidate graph
  exact marginal estimator with whole-patch label permutation inside site blocks

ONE DELIBERATE DEPARTURE, forced by scale and reported as a limitation: the JOINT model is not run
here.  PERISCOPE is genome-wide (20,422 / 20,393 genes), so P = 3 x NGENE is ~61,000 columns and
the dense Gram alone is ~30 GB.  The joint estimator as implemented is O(P^2) in memory and does
not scale to a genome-wide library without an iterative or block-sparse solver.  The marginal
estimator is exact under permutation and is what transfers.

Blocks are `site` (the true plate-well-site key).  `Metadata_Foci_site_location` is only the site
INDEX and repeats across ~5.9 wells per plate; grouping on it invents cross-well neighbours.  The
prep layer already resolved this -- see PARAMETERS.md section 0.

usage:  vn_periscope.py <HeLa|A549> [stage]
"""
import os, sys, re, time, glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K

PREP = '/mnt/PERISCOPE/step19rich/prep'
OUT  = '/mnt/PERISCOPE/vnext'
PX_UM = 0.3351                      # calibrated, p_calib.py
NPC = C.NPC; NB = C.NB
NBR = re.compile(r'Neighbors?_', re.I)
WINSOR = C.WINSOR


def plates(ds):
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{PREP}/{ds}__*.npz'))


def train_plates(ds):
    """First half of the plates, by name, as the frozen training set."""
    p = plates(ds)
    return p[:len(p) // 2]


def feat_split(featnames):
    fn = [str(x) for x in featnames]
    nb = [k for k, f in enumerate(fn) if NBR.search(f)]
    it = [k for k, f in enumerate(fn) if not NBR.search(f)]
    return np.array(it), np.array(nb), fn


def demean(x, code, nc):
    s = np.bincount(code, weights=x, minlength=nc)
    c = np.maximum(np.bincount(code, minlength=nc), 1)
    return x - (s / c)[code]


def stage_basis(ds):
    """Frozen winsor limits, per-feature scale and PCA loadings, from TRAINING plates only."""
    os.makedirs(OUT, exist_ok=True)
    tp = train_plates(ds)
    C.log(f'[pscope {ds}] basis from {len(tp)} training plates: {tp}')
    lo = hi = None; S = None; s1 = None; N = 0; it = nb = None; fn = None
    t0 = time.time()
    # pass A: pooled quantiles on a subsample
    sub = []
    for p in tp:
        z = np.load(f'{PREP}/{p}.npz', allow_pickle=True)
        F = z['feats']
        if it is None:
            it, nb, fn = feat_split(z['featnames'])
        idx = np.linspace(0, len(F) - 1, min(40000, len(F))).astype(int)
        sub.append(np.asarray(F[idx], np.float64))
    X = np.vstack(sub); del sub
    X = np.where(np.isfinite(X), X, np.nan)
    lo = np.nanquantile(X, WINSOR, axis=0); hi = np.nanquantile(X, 1 - WINSOR, axis=0)
    med = np.nanmedian(X, axis=0); del X
    C.log(f'[pscope {ds}] winsor limits from {len(tp)} plates [{time.time()-t0:.0f}s]')

    nf = len(fn)
    S = np.zeros((nf, nf)); s1 = np.zeros(nf)
    for p in tp:
        z = np.load(f'{PREP}/{p}.npz', allow_pickle=True)
        V = np.asarray(z['feats'], np.float64)
        site = z['site'].astype(np.int64)
        us, sc = np.unique(site, return_inverse=True); nc = len(us)
        for k in range(nf):
            v = V[:, k]
            if not np.isfinite(v).all():
                v = np.where(np.isfinite(v), v, med[k])
            np.clip(v, lo[k], hi[k], out=v)
            V[:, k] = demean(v, sc, nc)          # site-demean = the technical block correction
        S += V.T @ V; s1 += V.sum(0); N += len(V)
        C.log(f'   {p} n={len(V):,} [{time.time()-t0:.0f}s]')
    var = np.maximum(np.diag(S) / max(N - 1, 1), 1e-300)
    sd = np.sqrt(var); sd[~np.isfinite(sd) | (sd <= 1e-6)] = 1.0
    dead = np.diag(S) / max(N - 1, 1) < 1e-12
    itk = np.array([k for k in it if not dead[k]])
    D = np.diag(1.0 / sd[itk])
    Corr = D @ S[np.ix_(itk, itk)] @ D / max(N - 1, 1)
    Corr = 0.5 * (Corr + Corr.T)
    ev, EV = np.linalg.eigh(Corr); o = np.argsort(ev)[::-1]
    W40 = EV[:, o[:NPC]]
    np.savez(f'{OUT}/basis_{ds}.npz', lo=lo, hi=hi, med=med, sd=sd, W40=W40,
             idx_intrinsic=itk, idx_nbr=nb, featnames=np.array(fn),
             var_explained=ev[o[:NPC]] / max(ev.sum(), 1e-300),
             train_plates=np.array(tp), n_train=np.int64(N))
    C.log(f'[pscope {ds}] {len(itk)} intrinsic feats, {NPC} PCs explain '
          f'{(ev[o[:NPC]]/max(ev.sum(),1e-300)).sum():.4f} [{time.time()-t0:.0f}s]')


def channels(ds, p, B):
    """X40_total plus 4 geometry channels, for one plate."""
    z = np.load(f'{PREP}/{p}.npz', allow_pickle=True)
    V = np.asarray(z['feats'], np.float64)
    site = z['site'].astype(np.int64)
    us, sc = np.unique(site, return_inverse=True); nc = len(us)
    lo, hi, med, sd = B['lo'], B['hi'], B['med'], B['sd']
    for k in range(V.shape[1]):
        v = V[:, k]
        if not np.isfinite(v).all():
            v = np.where(np.isfinite(v), v, med[k])
        np.clip(v, lo[k], hi[k], out=v)
        V[:, k] = demean(v, sc, nc)
    Z = V / sd
    X = Z[:, B['idx_intrinsic']] @ B['W40']
    # geometry outcomes: first/second closest distance, number of neighbours, percent touching
    fn = [str(x) for x in B['featnames']]
    want = ['Cells_Neighbors_FirstClosestDistance_Adjacent',
            'Cells_Neighbors_SecondClosestDistance_Adjacent',
            'Cells_Neighbors_PercentTouching_Adjacent',
            'Cells_Neighbors_NumberOfNeighbors_Adjacent']
    gi = [fn.index(w) for w in want if w in fn]
    Geo = Z[:, gi]
    Y = np.hstack([X, Geo])
    return Y, z, sc


def run(ds, nperm=100):
    os.makedirs(OUT, exist_ok=True)
    B = np.load(f'{OUT}/basis_{ds}.npz', allow_pickle=True)
    ps = plates(ds); tp = set(train_plates(ds))
    t0 = time.time()

    genes = sorted({g for p in ps for g in
                    np.unique(np.load(f'{PREP}/{p}.npz', allow_pickle=True)['gene'].astype(str))})
    gidx = {g: i for i, g in enumerate(genes)}
    NG = len(genes)
    C.log(f'[pscope {ds}] {len(ps)} plates, {NG} genes')

    NCH = B['W40'].shape[1] + 4
    # ---- pass 1: per-guide sums by fold, for the cross-fitted autonomous mean ----------
    fold_of = {p: (0 if p in tp else 1) for p in ps}
    gs = {0: {}, 1: {}}
    acc = {f: [np.zeros((0, NCH)), None] for f in (0, 1)}
    sums = {f: None for f in (0, 1)}; cnts = {f: None for f in (0, 1)}
    maxg = 0
    for p in ps:
        Y, z, sc = channels(ds, p, B)
        gu = z['guide'].astype(np.int64)
        maxg = max(maxg, int(gu.max()) + 1)
    for f in (0, 1):
        sums[f] = np.zeros((maxg, NCH)); cnts[f] = np.zeros(maxg)
    for p in ps:
        Y, z, sc = channels(ds, p, B)
        gu = z['guide'].astype(np.int64); f = fold_of[p]
        for c in range(NCH):
            sums[f][:, c] += np.bincount(gu, weights=Y[:, c], minlength=maxg)
        cnts[f] += np.bincount(gu, minlength=maxg)
        C.log(f'   [acc] {p} n={len(Y):,} fold {f} [{time.time()-t0:.0f}s]')

    # ---- pass 2: residualise out of fold, accumulate per-patch statistics ---------------
    U_all = []; W_all = []; LAB = []; BLK = []
    poff = 0
    for p in ps:
        Y, z, sc = channels(ds, p, B)
        gu = z['guide'].astype(np.int64); f = fold_of[p]
        o = 1 - f
        mu = sums[o] / np.maximum(cnts[o], 1)[:, None]
        glob = sums[o].sum(0) / max(cnts[o].sum(), 1)
        w = (cnts[o] / (cnts[o] + 50.0))[:, None]
        mhat = w * mu + (1 - w) * glob[None, :]
        R = Y - mhat[gu]
        site = z['site'].astype(np.int64)
        us, sci = np.unique(site, return_inverse=True); nc = len(us)
        cnt = np.maximum(np.bincount(sci, minlength=nc), 1).astype(float)
        Rc = R - (np.stack([np.bincount(sci, weights=R[:, c], minlength=nc)
                            for c in range(NCH)], 1) / cnt[:, None])[sci]

        cand, cdist = z['cand'], z['cdist']
        pat = z['patch'].astype(np.int64); npatch = int(z['npatch'])
        n, Kc = cand.shape
        ego = np.repeat(np.arange(n, dtype=np.int64), Kc)
        alt = cand.ravel().astype(np.int64)
        d = cdist.ravel().astype(np.float64) * PX_UM
        m = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d <= C.RMAX_UM)
        ego, alt, d = ego[m], alt[m], d[m]
        band = C.banded(d); k = band >= 0
        ego, alt, band = ego[k], alt[k], band[k].astype(np.int64)
        gu_e, gu_a = gu[ego], gu[alt]
        q = (gu_e != gu_a).astype(np.float64)        # hard_clone, the frozen primary
        kk = q > 0
        ego, alt, band = ego[kk], alt[kk], band[kk]
        U = np.zeros((npatch, NB, NCH), np.float32); Wt = np.zeros((npatch, NB))
        K.edge_accumulate(ego, pat[alt], band, np.ones(len(ego)), np.ascontiguousarray(Rc), U, NB)
        for b in range(NB):
            mm = band == b
            Wt[:, b] += np.bincount(pat[alt][mm], minlength=npatch)
        lab = np.zeros(npatch, np.int64); blk = np.zeros(npatch, np.int64)
        gstr = z['gene'].astype(str)
        lab[pat] = [gidx[g] for g in gstr]
        blk[pat] = site
        U_all.append(U); W_all.append(Wt); LAB.append(lab); BLK.append(blk + poff)
        poff += int(site.max()) + 1
        C.log(f'   [suff] {p} patches={npatch:,} [{time.time()-t0:.0f}s]')

    U = np.concatenate(U_all); Wt = np.concatenate(W_all)
    lab = np.concatenate(LAB); blk = np.concatenate(BLK)
    del U_all, W_all
    NU = len(lab)
    U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH)); del U
    C.log(f'[pscope {ds}] {NU:,} patches, statistic {U2.shape} [{time.time()-t0:.0f}s]')

    def stat(L):
        Sg = np.zeros((NG, NB * NCH)); nn = np.zeros((NG, NB))
        K.patch_to_gene(L, U2, Sg)
        for b in range(NB):
            K.patch_to_gene_count(L, Wt[:, b], nn[:, b])
        return (Sg.reshape(NG, NB, NCH) / np.maximum(nn, 1)[:, :, None]).reshape(NG, -1), nn

    obs, nb_ = stat(lab)
    base = np.argsort(blk, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(nperm):
        key = blk * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        lp = np.empty_like(lab); lp[base] = lab[o]
        e, _ = stat(lp); acc += e; acc2 += e * e
        if (i + 1) % 20 == 0:
            C.log(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]')
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    np.savez(f'{OUT}/perm_{ds}_marginal_block.npz', E=obs, Z=(obs - mu) / sd, mu=mu, sd=sd,
             n_band=nb_, nperm=np.int64(nperm), estimator=np.str_('marginal'),
             null=np.str_('block'), mode=np.str_('hard_clone'), approximate=np.bool_(False),
             genes=np.array(genes))
    C.log(f'[pscope {ds}] wrote {OUT}/perm_{ds}_marginal_block.npz [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    ds = sys.argv[1]
    st = sys.argv[2] if len(sys.argv) > 2 else 'all'
    if st in ('basis', 'all'):
        stage_basis(ds)
    if st in ('run', 'all'):
        run(ds, int(sys.argv[3]) if len(sys.argv) > 3 else 100)
