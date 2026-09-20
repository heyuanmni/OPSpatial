"""Step 19 part 2 - the per-perturbation SPATIAL ENCODER.

Input : a cell x feature table and a cell coordinate table (+ guide/gene assignment).
Output: one spatial feature vector per perturbation, every component z-scored against a
        clonality-aware permutation null, so the encoding is natively testable.

Blocks, per gene, in the 40-PC phenotype space:

  A  neighbour mean, 3 distance bands      3 x 40   the neighbour effect AND its range
  B  neighbour SD at contact                   40   heterogeneity: does g make its neighbourhood
                                                    more variable, not merely shifted
  C  density moderation slope                  40   how g's OWN cells' phenotype depends on local
                                                    context (the receiver term)
  D  self-organisation                          4   where g's cells sit: spacing, degree,
                                                    percent-touching, patch size
                                               ---
                                               204

CLONALITY (the design point):  the estimator uses EVERY non-same-guide pair -- no dedup, no merged
measurements, local dose preserved.  The patch label is used ONLY to decide what gets swapped in the
permutation null (whole clusters, not cells), which is what makes the null reflect the true
effective sample size.  Cluster-robust, not cluster-collapsed.

POST-MITOTIC:  no special case.  With no clonal outgrowth, connected components of same-guide cells
within contact range are singletons, so patch-permutation degrades to cell-permutation automatically
and the effective sample size rises to ~n cells.  The measured clonality fold is reported either way.

All sufficient statistics are accumulated PER PATCH, so a permutation draw is a re-aggregation of
patches into genes rather than a second pass over 138M pairs.
"""
import os, sys, time
import numpy as np

P19 = '/mnt/SPATIAL/step19/pairs'
B14 = '/mnt/SPATIAL/step14/base'
PC14 = '/mnt/SPATIAL/step14/pc'
IDXP = '/mnt/SPATIAL/step12/unit/idx__wellp.npz'
OUT = '/mnt/SPATIAL/step19'
NPC = 40
NB = 3
DENS_COL = 3          # base Z[:,3] = 1st-neighbour distance (larger = sparser); Step 1 showed this
                      # is the density covariate that matters (r=0.70 with cell_area), not degree
SELF_COLS = [3, 7, 5] # 1st-neighbour distance, capped degree, percent-touching


def accumulate(wells, UG, OFF, WELLS):
    NU = len(UG)
    cnt = np.zeros((NU, NB), np.float64)
    ssum = np.zeros((NU, NB, NPC), np.float32)
    ssq = np.zeros((NU, NPC), np.float32)            # contact band only
    on = np.zeros(NU, np.float64)                    # own-cell count per patch
    od = np.zeros(NU, np.float64); odd = np.zeros(NU, np.float64)
    ox = np.zeros((NU, NPC), np.float32); oxd = np.zeros((NU, NPC), np.float32)
    osel = np.zeros((NU, len(SELF_COLS)), np.float64)
    t0 = time.time()
    for k, w in enumerate(wells):
        i = WELLS.index(w); lo, hi = int(OFF[i]), int(OFF[i + 1]); nu = hi - lo
        p = np.load(f'{P19}/{w}.npz')
        ego = p['ego']; band = p['band'].astype(np.int64)
        ap = (p['apatch'] - lo).astype(np.int64)
        X = np.load(f'{PC14}/{w}.npz')['X40']
        b = np.load(f'{B14}/{w}.npz'); Z = b['Z']; pat = b['pat'].astype(np.int64)
        key = ap * NB + band
        ml = nu * NB
        cnt[lo:hi] += np.bincount(key, minlength=ml).reshape(nu, NB)
        Xe = X[ego]
        c0 = band == 0
        for f in range(NPC):
            ssum[lo:hi, :, f] += np.bincount(key, weights=Xe[:, f], minlength=ml).reshape(nu, NB).astype(np.float32)
            ssq[lo:hi, f] += np.bincount(ap[c0], weights=Xe[c0, f] ** 2, minlength=nu).astype(np.float32)
        # own-cell blocks, accumulated per patch
        dv = Z[:, DENS_COL].astype(np.float64)
        on[lo:hi] += np.bincount(pat, minlength=nu)
        od[lo:hi] += np.bincount(pat, weights=dv, minlength=nu)
        odd[lo:hi] += np.bincount(pat, weights=dv * dv, minlength=nu)
        for f in range(NPC):
            ox[lo:hi, f] += np.bincount(pat, weights=X[:, f].astype(np.float64), minlength=nu).astype(np.float32)
            oxd[lo:hi, f] += np.bincount(pat, weights=X[:, f].astype(np.float64) * dv, minlength=nu).astype(np.float32)
        for j, c in enumerate(SELF_COLS):
            osel[lo:hi, j] += np.bincount(pat, weights=Z[:, c].astype(np.float64), minlength=nu)
        print(f'   [{k+1:2d}/{len(wells)}] {w} [{time.time()-t0:.0f}s]', flush=True)
    return dict(cnt=cnt, ssum=ssum, ssq=ssq, on=on, od=od, odd=odd, ox=ox, oxd=oxd, osel=osel)


def load_transposed(cache):
    """Load the per-patch statistics with the PATCH axis LAST, and therefore contiguous.

    Accumulation naturally produces (NU, NB, NPC), but every aggregation slices [:, b, f], which
    strides 480 bytes and touches a fresh cache line per element -- bincount then runs at a small
    fraction of memory bandwidth and the permutation loop becomes the bottleneck.  Storing
    (NB, NPC, NU) makes each slice a contiguous 11.4M-element run: 70s -> 11.5s per pass.

    Transposed ONE ARRAY AT A TIME, straight out of the lazy npz.  Materialising the whole 11.8 GB
    cache and then transposing all of it peaks at ~23 GB and was OOM-killed; this way each source
    array is freed as soon as its transposed copy exists, so the peak is one array-pair (~11 GB).
    """
    z = np.load(cache)
    S = {k: z[k] for k in ('on', 'od', 'odd')}
    S['ssum'] = np.ascontiguousarray(z['ssum'].transpose(1, 2, 0))     # (NB, NPC, NU)
    S['ssq'] = np.ascontiguousarray(z['ssq'].T)                        # (NPC, NU)
    S['ox'] = np.ascontiguousarray(z['ox'].T)
    S['oxd'] = np.ascontiguousarray(z['oxd'].T)
    S['cnt'] = np.ascontiguousarray(z['cnt'].T)                        # (NB, NU)
    S['osel'] = np.ascontiguousarray(z['osel'].T)                      # (nsel, NU)
    return S


def encode(S, lab, NG):
    """Aggregate patch-level sufficient statistics into the per-gene spatial vector.
    Expects the transposed layout from transpose_cache."""
    def bc(v, w=None):
        return np.bincount(lab, weights=w, minlength=NG)
    n = np.stack([bc(None, S['cnt'][b]) for b in range(NB)], 1)             # (NG,NB)
    A = np.empty((NG, NB, NPC)); Bv = np.empty((NG, NPC)); C = np.empty((NG, NPC))
    on = bc(None, S['on']); od = bc(None, S['od']); odd = bc(None, S['odd'])
    onm = np.maximum(on, 1)
    vard = np.maximum(odd - od * od / onm, 1e-9)
    nm = np.maximum(n, 1)
    for f in range(NPC):
        for b in range(NB):
            A[:, b, f] = np.where(n[:, b] > 0, bc(None, S['ssum'][b, f]) / nm[:, b], 0.)
        sq = bc(None, S['ssq'][f])
        m0 = A[:, 0, f]
        Bv[:, f] = np.sqrt(np.maximum(sq / nm[:, 0] - m0 ** 2, 0.))
        sx = bc(None, S['ox'][f]); sxd = bc(None, S['oxd'][f])
        C[:, f] = (sxd - sx * od / onm) / vard                              # OLS slope on density
    # Block D is PATCH-weighted, not cell-weighted: the mean over patches of each patch's own mean.
    # Cell-weighting put the estimator's unit (the cell) out of step with the permutation's unit
    # (the patch), so a single large clonal patch dominated the observed value while the null
    # resampled whole patches -- lambda_OR reached 3.2-20.7 and `nontargeting` hit z = 74.
    # Patch size is additionally log1p'd, because raw patch size is heavy-tailed enough that a
    # 100-draw Gaussian z is not a valid summary of it.
    has = S['on'] > 0
    npatch = np.maximum(bc(None, has.astype(np.float64)), 1)
    onp = np.maximum(S['on'], 1)
    D = np.stack([bc(None, np.where(has, S['osel'][j] / onp, 0.)) / npatch
                  for j in range(len(SELF_COLS))]
                 + [bc(None, np.where(has, np.log1p(S['on']), 0.)) / npatch], 1)
    return np.concatenate([A.reshape(NG, -1), Bv, C, D], 1), n


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    idx = np.load(IDXP, allow_pickle=True)
    UG = idx['UG'].astype(np.int32); BLOCK = idx['BLOCK']; OFF = idx['off']
    WELLS = [str(x) for x in idx['wells']]
    NG = int(UG.max()) + 1
    print(f'patches {len(UG):,}  genes {NG}  wells {len(WELLS)}  nperm {nperm}', flush=True)

    cache = f'{OUT}/suff19.npz'
    if not os.path.exists(cache):
        S = accumulate(WELLS, UG, OFF, WELLS)
        np.savez(cache, **S); print('accumulated', flush=True)
        del S
    t0 = time.time(); S = load_transposed(cache)
    print(f'loaded, patch axis contiguous [{time.time()-t0:.0f}s]', flush=True)

    # NO explicit reference subtraction.  The clone-label permutation IS the reference: permuting
    # patch -> gene labels within block contrasts each gene against a random set of patches drawn
    # from its own blocks, i.e. against the AVERAGE PATCH -- which carries a cutting guide and a
    # real knockout.  The implicit baseline is therefore a cutting population, which is why the OR
    # cutting controls calibrate against it at lambda ~ 1.04, exactly as they should.
    #
    # `nontargeting` SHOULD then read as significant (|z| ~ 9 in block A): NTC guides do not cut, so
    # they genuinely differ from that baseline.  That is a POSITIVE CONTROL, not baseline drift.
    # An earlier version subtracted the NTC row.  That forced NTC to zero by construction -- throwing
    # away real signal -- and re-imposed a NON-cutting baseline on a cutting screen, reintroducing
    # exactly the DSB contamination the OR-referencing analysis in Step 18 was about.  Reverted.
    t0 = time.time()
    E, n = encode(S, UG.astype(np.int64), NG)
    print(f'one encode pass: {time.time()-t0:.1f}s  (permutation-referenced)', flush=True)
    print(f'encoding {E.shape}', flush=True)
    np.save(f'{OUT}/E_obs.npy', E); np.save(f'{OUT}/n_band.npy', n)

    base = np.argsort(BLOCK, kind='stable')
    acc = np.zeros_like(E); acc2 = np.zeros_like(E)
    rng = np.random.default_rng(19000); t0 = time.time()
    for i in range(nperm):
        key = BLOCK.astype(np.int64) * (1 << 22) + (rng.random(len(UG)) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        UGp = np.empty_like(UG); UGp[base] = UG[o]
        Ep, _ = encode(S, UGp.astype(np.int64), NG)
        acc += Ep; acc2 += Ep * Ep
        if (i + 1) % 10 == 0:
            print(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]', flush=True)
    mu = acc / nperm
    sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    Z = (E - mu) / sd
    np.savez(f'{OUT}/encoding.npz', E=E, Z=Z, mu=mu, sd=sd, n_band=n, nperm=nperm)
    print(f'wrote {OUT}/encoding.npz  Z {Z.shape}', flush=True)


if __name__ == '__main__':
    main()
