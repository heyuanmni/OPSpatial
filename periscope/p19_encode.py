"""PERISCOPE arm - pairs, phenotype PCA, encoder, clone-label permutation null.

Same encoder as Funk (s19_encode.py), same 204-component layout, same clonality handling:
estimator keeps every non-same-guide pair, the patch label is used ONLY for permutation.

What is re-fit per dataset, and only this: the phenotype PCA.  PERISCOPE is 5-channel Cell Painting,
Funk is 4-channel, so the feature spaces do not correspond.  The ENCODER is panel-agnostic because
its inputs are geometry; the phenotype enters only as the payload being measured on neighbours.

Bands are the same PHYSICAL distances as Funk (0-15.94 / 15.94-23.90 / 23.90-31.87 um), converted
at the calibrated 0.3351 um/px.

usage: p19_encode.py <nperm> [cellline]        default 100 HeLa
"""
import os, sys, glob, time
import numpy as np

PREP = os.environ.get('P_PREP', '/mnt/PERISCOPE/step19/prep')
OUT = os.environ.get('P_OUT', '/mnt/PERISCOPE/step19')
PX_UM = 0.3351
BANDS_UM = [(0.0, 15.94), (15.94, 23.90), (23.90, 31.87)]
NB = 3
NPC = 40
DENS_COL = 2            # index into NBR block below: FirstClosestDistance (sparser = larger)
SELF_IDX = [2, 0, 1]    # FirstClosestDistance, NumberOfNeighbors, PercentTouching


def phenotype_pca(files, npc=NPC, sample=400_000, seed=19, drop_neighbor=True):
    """Robust-z the panel, then PCA.  Fit on a subsample pooled across plates.

    drop_neighbor excludes the Cells_Neighbors_* columns from the PHENOTYPE payload.  They are
    already used as the density covariate (block C) and as the self-organisation measures (block D),
    so leaving them in the payload makes those blocks partly circular -- the encoder would be
    measuring neighbourhood density against itself."""
    rng = np.random.default_rng(seed); acc = []
    per = max(1, sample // len(files))
    names = np.load(files[0], allow_pickle=True)['featnames'].astype(str)
    import re as _re
    # Drop raw centroid coordinates: they are position, not phenotype, and would let the encoder
    # read a cell's location straight out of the payload it is supposed to be measuring.
    iscoord = np.array([bool(_re.search(r'AreaShape_Center_[XY]$', n)) for n in names])
    isnbr = np.array([n.endswith(('_Adjacent', '_2', '_10')) for n in names])
    pay = ~iscoord & (~isnbr if drop_neighbor else np.ones(len(names), bool))
    for f in files:
        z = np.load(f, allow_pickle=True)
        X = z['feats'][:, pay]
        i = rng.choice(len(X), min(per, len(X)), replace=False)
        acc.append(X[i])
    X = np.concatenate(acc).astype(np.float64)
    ok = np.isfinite(X).all(0)
    med = np.median(X[:, ok], 0)
    mad = 1.4826 * np.median(np.abs(X[:, ok] - med), 0)
    mad[mad <= 0] = 1.0
    Z = (X[:, ok] - med) / mad
    Z[~np.isfinite(Z)] = 0.0          # impute to the median; see the note in main()
    Z = np.clip(Z, -20, 20)
    C = np.cov(Z, rowvar=False)
    ev, V = np.linalg.eigh(C)
    o = np.argsort(ev)[::-1]
    k = min(npc, ok.sum())
    W = V[:, o[:k]]
    print(f'  panel {X.shape[1]} features, {ok.sum()} usable -> {k} PCs, '
          f'var explained {ev[o[:k]].sum()/ev.sum():.3f}', flush=True)
    return dict(ok=ok, med=med, mad=mad, W=W, k=k, pay=pay)


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    line = sys.argv[2] if len(sys.argv) > 2 else 'HeLa'
    files = sorted(glob.glob(f'{PREP}/{line}__*.npz'))
    print(f'{line}: {len(files)} plates', flush=True)
    P = phenotype_pca(files)
    k = P['k']

    # --- global gene / patch index across plates ---
    genes = set(); npatch_tot = 0
    for f in files:
        z = np.load(f, allow_pickle=True)
        genes.update(np.unique(z['gene']).tolist()); npatch_tot += int(z['npatch'])
    GEN = np.array(sorted(genes)); gidx = {g: i for i, g in enumerate(GEN)}
    NG = len(GEN)
    print(f'  genes {NG:,}  patches {npatch_tot:,}', flush=True)

    cnt = np.zeros((NB, npatch_tot), np.float32)
    ssum = np.zeros((NB, k, npatch_tot), np.float32)
    ssq = np.zeros((k, npatch_tot), np.float32)
    on = np.zeros(npatch_tot, np.float64); od = np.zeros(npatch_tot, np.float64)
    odd = np.zeros(npatch_tot, np.float64)
    ox = np.zeros((k, npatch_tot), np.float32); oxd = np.zeros((k, npatch_tot), np.float32)
    osel = np.zeros((len(SELF_IDX), npatch_tot), np.float64)
    pgene = np.zeros(npatch_tot, np.int32); pblock = np.zeros(npatch_tot, np.int64)

    off = 0; boff = 0; t0 = time.time()
    for fi, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        cand, cdist, patch, guide = z['cand'], z['cdist'], z['patch'], z['guide']
        gene = z['gene']; site = z['site']; nb = z['feats'][:, -5:]
        npz_ = int(z['npatch'])
        # Impute non-finite entries to the column median (i.e. 0 after robust-z) BEFORE projecting.
        # P['ok'] is decided on a subsample in which all 318 payload columns are finite, but over a
        # full plate only 260 are: 58 columns carry a non-finite value in ~0.0001% of cells.  Without
        # this, those cells project to NaN, the NaN propagates through every bincount into the sums,
        # and mu/sd come back only 64% finite -- a third of the components silently become NaN, get
        # zeroed, and lambda collapses to ~0.01.  Block D was unaffected because it is the one block
        # that does not use the phenotype payload, which is how the bug was spotted.
        X = z['feats'][:, P['pay']].astype(np.float64)[:, P['ok']]
        X = (X - P['med']) / P['mad']
        X[~np.isfinite(X)] = 0.0
        X = np.clip(X, -20, 20) @ P['W']
        N, K = cand.shape
        ego = np.repeat(np.arange(N, dtype=np.int64), K)
        alt = cand.ravel().astype(np.int64)
        d = cdist.ravel().astype(np.float64) * PX_UM
        m = (alt >= 0) & np.isfinite(d) & (d <= BANDS_UM[-1][1])
        ego, alt, d = ego[m], alt[m], d[m]
        m = guide[ego] != guide[alt]                      # same-GUIDE exclusion
        ego, alt, d = ego[m], alt[m], d[m]
        band = np.full(len(d), -1, np.int8)
        for b, (lo, hi) in enumerate(BANDS_UM):
            band[(d >= lo) & (d < hi)] = b
        kp = band >= 0
        ego, alt, band = ego[kp], alt[kp], band[kp].astype(np.int64)
        ap = patch[alt] + off
        key = (ap - off) * NB + band
        cnt[:, off:off + npz_] += np.bincount(key, minlength=npz_ * NB).reshape(npz_, NB).T
        Xe = X[ego]; c0 = band == 0
        for j in range(k):
            ssum[:, j, off:off + npz_] += np.bincount(
                key, weights=Xe[:, j], minlength=npz_ * NB).reshape(npz_, NB).T.astype(np.float32)
            ssq[j, off:off + npz_] += np.bincount(
                patch[alt][c0], weights=Xe[c0, j] ** 2, minlength=npz_).astype(np.float32)
        dv = nb[:, DENS_COL].astype(np.float64) * PX_UM
        on[off:off + npz_] += np.bincount(patch, minlength=npz_)
        od[off:off + npz_] += np.bincount(patch, weights=dv, minlength=npz_)
        odd[off:off + npz_] += np.bincount(patch, weights=dv * dv, minlength=npz_)
        for j in range(k):
            ox[j, off:off + npz_] += np.bincount(patch, weights=X[:, j], minlength=npz_).astype(np.float32)
            oxd[j, off:off + npz_] += np.bincount(patch, weights=X[:, j] * dv, minlength=npz_).astype(np.float32)
        for jj, ci in enumerate(SELF_IDX):
            osel[jj, off:off + npz_] += np.bincount(patch, weights=nb[:, ci].astype(np.float64),
                                                    minlength=npz_)
        gi = np.array([gidx[g] for g in gene])
        pg = np.zeros(npz_, np.int32); pg[patch] = gi
        pb = np.zeros(npz_, np.int64); pb[patch] = site + boff
        pgene[off:off + npz_] = pg; pblock[off:off + npz_] = pb
        off += npz_; boff += int(site.max()) + 1
        print(f'   [{fi+1}/{len(files)}] {os.path.basename(f)[:-4]} [{time.time()-t0:.0f}s]', flush=True)

    S = dict(cnt=cnt, ssum=ssum, ssq=ssq, on=on, od=od, odd=odd, ox=ox, oxd=oxd, osel=osel)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/../pipeline')
    import s19_encode as E
    E.NPC = k; E.NB = NB; E.SELF_COLS = SELF_IDX

    t0 = time.time()
    Eo, n = E.encode(S, pgene.astype(np.int64), NG)
    print(f'  encode pass {time.time()-t0:.1f}s -> {Eo.shape}', flush=True)
    base = np.argsort(pblock, kind='stable')
    acc = np.zeros_like(Eo); acc2 = np.zeros_like(Eo)
    rng = np.random.default_rng(19100)
    for i in range(nperm):
        key = pblock * (1 << 22) + (rng.random(len(pgene)) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        gp = np.empty_like(pgene); gp[base] = pgene[o]
        Ep, _ = E.encode(S, gp.astype(np.int64), NG)
        acc += Ep; acc2 += Ep * Ep
        if (i + 1) % 10 == 0:
            print(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]', flush=True)
    mu = acc / nperm
    sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    np.savez(f'{OUT}/encoding_{line}.npz', E=Eo, Z=(Eo - mu) / sd, mu=mu, sd=sd,
             n_band=n, genes=GEN, nperm=nperm, npc=k)
    print(f'wrote {OUT}/encoding_{line}.npz', flush=True)


if __name__ == '__main__':
    main()
