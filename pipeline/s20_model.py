"""Step 20 - one model instead of four stitched estimators, plus the mediation decomposition.

THE MODEL.  For ego cell i with own gene g(i), neighbours j, and clone patch p(i):

    y_i      = alpha_g(i)  +  sum_j K(d_ij) beta_g(j)  +  gamma_g(i) c_i  +  eps_i
    log var(eps_i)         =  psi  +  sum_j K(d_ij) delta_g(j)

alpha is estimated first (the per-sgRNA global mean, GM.npy) and SUBTRACTED, so every neighbour
statistic below is a SCORE on the residual -- i.e. beta is estimated CONDITIONAL on the ego's own
cell-autonomous effect.  That is the thing four separate estimators could not do.
(Measured: alpha carries only 1.15% of cell-level variance, so this buys correctness, not power.)

THE MEDIATION DECOMPOSITION, which is the new part.  The phenotype in `Xr` is already residualised
on the ego's own geometry -- cubic radial position plus cell_first/second_neighbor_distance,
cell_number_neighbors_1, cell_percent_touching_1 and their squares, all tile-demeaned (s12_feat.py).
So beta measured on the phenotype is ALREADY the direct effect, with the mechanical path removed.

What was never measured is the mechanical path itself.  So the ego's GEOMETRY is carried here as
four additional outcome channels:

    beta_pheno  = tau_direct      does g change its neighbours' phenotype, geometry held fixed
    beta_geom   = the mechanical  does g change its neighbours' SPACING, DEGREE, TOUCHING at all

A gene with large beta_geom and small beta_pheno is crowding.  A gene with beta_pheno surviving and
beta_geom ~ 0 cannot be explained mechanically and is a signalling candidate.  This is the
classification the whole project has been unable to make.

Clonality is unchanged and remains the design: every non-same-guide pair enters the estimator, and
the patch label decides only what gets swapped in the permutation null.
"""
import os, sys, time
import numpy as np

P19 = '/mnt/SPATIAL/step19/pairs'
B14 = '/mnt/SPATIAL/step14/base'
PC14 = '/mnt/SPATIAL/step14/pc'
IDXP = '/mnt/SPATIAL/step12/unit/idx__wellp.npz'
OUT = '/mnt/SPATIAL/step20'
NPC, NB = 40, 3
GEO = [3, 4, 5, 7]          # base Z: 1st-nn dist, 2nd-nn dist, percent touching, capped degree
GEON = ['geo_first_nn_dist', 'geo_second_nn_dist', 'geo_pct_touching', 'geo_degree']
NCH = NPC + len(GEO)        # 44 outcome channels
DENS = 3                    # moderation covariate = 1st-neighbour distance


def demean(x, tile):
    nt = int(tile.max()) + 1
    s = np.bincount(tile, weights=x, minlength=nt)
    c = np.maximum(np.bincount(tile, minlength=nt), 1)
    return x - (s / c)[tile]


def channels(w, GM40):
    """Ego outcome matrix (n, 44): 40 alpha-subtracted phenotype PCs + 4 geometry channels."""
    b = np.load(f'{B14}/{w}.npz')
    Z = b['Z'].astype(np.float64); gid = b['gid']; tile = b['tile'].astype(np.int64)
    X = np.load(f'{PC14}/{w}.npz')['X40'].astype(np.float64)
    n = min(len(X), len(Z))
    Y = np.empty((n, NCH))
    Y[:, :NPC] = X[:n] - GM40[gid[:n]]                      # alpha subtracted
    for k, c in enumerate(GEO):                             # geometry: tile-demean, standardise
        v = demean(Z[:n, c], tile[:n])
        s = v.std() or 1.0
        Y[:, NPC + k] = v / s
    return Y, n


def accumulate(wells, OFF, WELLS, GM40, NU):
    """Per-patch sufficient statistics, patch axis LAST so every later slice is contiguous."""
    cnt = np.zeros((NB, NU), np.float32)
    ssum = np.zeros((NB, NCH, NU), np.float32)
    ssq = np.zeros((NCH, NU), np.float32)          # contact band only -> dispersion
    on = np.zeros(NU); od = np.zeros(NU); odd = np.zeros(NU)
    ox = np.zeros((NCH, NU), np.float32); oxd = np.zeros((NCH, NU), np.float32)
    t0 = time.time()
    for k, w in enumerate(wells):
        i = WELLS.index(w); lo, hi = int(OFF[i]), int(OFF[i + 1]); nu = hi - lo
        p = np.load(f'{P19}/{w}.npz')
        ego = p['ego']; band = p['band'].astype(np.int64); ap = (p['apatch'] - lo).astype(np.int64)
        Y, n = channels(w, GM40)
        m = ego < n
        ego, band, ap = ego[m], band[m], ap[m]
        Ye = Y[ego]
        key = ap * NB + band; ml = nu * NB
        cnt[:, lo:hi] += np.bincount(key, minlength=ml).reshape(nu, NB).T.astype(np.float32)
        c0 = band == 0
        for f in range(NCH):
            ssum[:, f, lo:hi] += np.bincount(key, weights=Ye[:, f], minlength=ml
                                             ).reshape(nu, NB).T.astype(np.float32)
            ssq[f, lo:hi] += np.bincount(ap[c0], weights=Ye[c0, f] ** 2,
                                         minlength=nu).astype(np.float32)
        b = np.load(f'{B14}/{w}.npz'); pat = b['pat'].astype(np.int64)[:n]
        dv = b['Z'][:n, DENS].astype(np.float64)
        on[lo:hi] += np.bincount(pat, minlength=nu)
        od[lo:hi] += np.bincount(pat, weights=dv, minlength=nu)
        odd[lo:hi] += np.bincount(pat, weights=dv * dv, minlength=nu)
        for f in range(NCH):
            ox[f, lo:hi] += np.bincount(pat, weights=Y[:, f], minlength=nu).astype(np.float32)
            oxd[f, lo:hi] += np.bincount(pat, weights=Y[:, f] * dv, minlength=nu).astype(np.float32)
        print(f'   [{k+1:2d}/{len(wells)}] {w} [{time.time()-t0:.0f}s]', flush=True)
    return dict(cnt=cnt, ssum=ssum, ssq=ssq, on=on, od=od, odd=odd, ox=ox, oxd=oxd)


def encode(S, lab, NG):
    """Parameters of the one model, aggregated patch -> gene.
       beta (NB x NCH), delta (NCH), gamma (NCH)."""
    bc = lambda wgt: np.bincount(lab, weights=wgt, minlength=NG)
    n = np.stack([bc(S['cnt'][b]) for b in range(NB)], 1)
    nm = np.maximum(n, 1)
    on = bc(S['on']); od = bc(S['od']); odd = bc(S['odd'])
    onm = np.maximum(on, 1)
    vard = np.maximum(odd - od * od / onm, 1e-9)
    beta = np.empty((NG, NB, NCH)); delta = np.empty((NG, NCH)); gamma = np.empty((NG, NCH))
    for f in range(NCH):
        for b in range(NB):
            beta[:, b, f] = np.where(n[:, b] > 0, bc(S['ssum'][b, f]) / nm[:, b], 0.)
        # dispersion: mean squared residual at contact, with the fitted mean removed
        m0 = beta[:, 0, f]
        delta[:, f] = bc(S['ssq'][f]) / nm[:, 0] - m0 ** 2
        gamma[:, f] = (bc(S['oxd'][f]) - bc(S['ox'][f]) * od / onm) / vard
    return np.concatenate([beta.reshape(NG, -1), delta, gamma], 1), n


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    idx = np.load(IDXP, allow_pickle=True)
    UG = idx['UG'].astype(np.int32); BLOCK = idx['BLOCK']; OFF = idx['off']
    WELLS = [str(x) for x in idx['wells']]
    NU = len(UG); NG = int(UG.max()) + 1
    W40 = np.load('/mnt/SPATIAL/step14/b40.npz')['W40']
    GM40 = np.load('/mnt/SPATIAL/step12/GM.npy') @ W40
    print(f'patches {NU:,} genes {NG} channels {NCH} (40 phenotype + 4 geometry) nperm {nperm}',
          flush=True)
    cache = f'{OUT}/suff20.npz'
    if os.path.exists(cache):
        z = np.load(cache); S = {k: z[k] for k in z.files}
        print('resumed', flush=True)
    else:
        S = accumulate(WELLS, OFF, WELLS, GM40, NU)
        np.savez(cache, **S); print('accumulated', flush=True)
    t0 = time.time()
    E, n = encode(S, UG.astype(np.int64), NG)
    print(f'encode {time.time()-t0:.1f}s -> {E.shape}', flush=True)
    base = np.argsort(BLOCK, kind='stable')
    acc = np.zeros_like(E); acc2 = np.zeros_like(E)
    rng = np.random.default_rng(20000)
    for i in range(nperm):
        key = BLOCK.astype(np.int64) * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        UGp = np.empty_like(UG); UGp[base] = UG[o]
        Ep, _ = encode(S, UGp.astype(np.int64), NG)
        acc += Ep; acc2 += Ep * Ep
        if (i + 1) % 10 == 0:
            print(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]', flush=True)
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    np.savez(f'{OUT}/model20.npz', E=E, Z=(E - mu) / sd, mu=mu, sd=sd, n_band=n,
             nperm=nperm, NCH=NCH, NPC=NPC, NB=NB, geon=np.array(GEON))
    print('wrote', f'{OUT}/model20.npz', flush=True)


if __name__ == '__main__':
    main()
