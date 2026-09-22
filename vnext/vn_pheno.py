"""vNext [1a] -- X40_total: the geometry-UNCONDITIONED phenotype representation.

WHY THIS EXISTS.  The shipped 40-PC phenotype (`step14/pc/*.npz:X40`) is built by `s12_feat.py`,
which regresses every feature on FOUR endpoint-geometry covariates (`cell_first/second_neighbor_
distance`, `cell_number_neighbors_1`, `cell_percent_touching_1`) and their squares.  Those are
post-treatment quantities: a perturbation that changes how cells pack changes them.  Conditioning
the outcome on them turns the neighbour effect into a CONDITIONAL contrast, not a total effect,
and `docs/FRAMEWORK.md`'s claim that "beta has always been tau_direct" is therefore a
mediator-conditioning artefact rather than an identification result.

X40_total fixes that, and ONLY that:

  1. cell-intrinsic features only -- the 10 coordinate-derived neighbourhood columns are dropped
     from the PCA entirely and kept aside as GEOMETRY OUTCOMES (vn_common.NBR_FEATS);
  2. winsorise at frozen limits;
  3. NO regression of phenotype on endpoint geometry or local density;
  4. technical correction only: per-tile offsets + the cubic acquisition-position (radial) basis;
  5. every frozen transform -- winsor limits, radial coefficients, per-feature scale, PCA loadings
     -- is estimated on the DESIGNATED TRAINING PLATES and frozen before it touches a held-out
     plate.  PCs are never re-fit per fold.
  6. the geometry-CONDITIONED features are projected through the SAME loadings (`X40_cond_proj`),
     so total-vs-conditioned is a like-for-like contrast on identical axes.

The original pipeline is not touched; `step14/pc/X40` remains byte-identical.

Stages (run in order):
    limits   subsampled read of training wells      -> frozen winsor limits
    basis    one full read of training wells        -> radial coefficients, scale, W40_total
    apply    one full read of all 46 wells          -> per-well X40_total / X40_cond_proj / geometry

usage:  vn_pheno.py {limits|basis|apply|all} [nproc]
"""
import os, sys, json, time
import numpy as np
import pyarrow.parquet as pq
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

BASIS = f'{C.VN}/pheno_basis.npz'
LIMS  = f'{C.VN}/pheno_limits.npz'
NPC   = C.NPC
NRG_SUB = 40                       # row groups sampled per well for the winsor-limit pass
DEAD_SD = 1e-6                     # training-sd floor below which a feature is declared dead

# `nucleus_euler_number` is exactly constant in this dataset (the project's own
# step12/feature_census.csv marks it dead, sd_raw = 0).  Left in, its frozen scale is 1e-150 and it
# contributes a spurious zero-eigenvalue direction to the PCA.  It is dropped explicitly rather
# than relied on to round to zero.  (The census also marks the four COND_COVS dead, but only
# because the BASELINE residualises them on themselves; here they are never residualised and are
# excluded from the PCA anyway, so they stay as geometry outcomes.)


def _meta_cols():
    return ['tile', 'cell_i', 'cell_j']


def radial_basis(ci, cj):
    """Cubic in radial position within the tile -- the acquisition-position artifact."""
    r = np.sqrt((ci - C.CTR) ** 2 + (cj - C.CTR) ** 2) / 1000.
    return np.column_stack([r, r * r, r * r * r])


def demean(x, tc, nt):
    s = np.bincount(tc, weights=x, minlength=nt)
    c = np.maximum(np.bincount(tc, minlength=nt), 1)
    return x - (s / c)[tc]


def _read(well, cols, row_groups=None):
    f = pq.ParquetFile(f'{C.BYTILE}/{well}.parquet')
    t = f.read_row_groups(row_groups, columns=cols) if row_groups is not None \
        else f.read(columns=cols)
    return t


# ------------------------------------------------------------------ stage 1: winsor limits
def _limits_one(well):
    F = C.feats_all()
    pf = pq.ParquetFile(f'{C.BYTILE}/{well}.parquet')
    ng = pf.num_row_groups
    rg = sorted(set(np.linspace(0, ng - 1, min(NRG_SUB, ng)).astype(int).tolist()))
    t = _read(well, F, rg)
    X = np.column_stack([t.column(f).to_numpy().astype(np.float64) for f in F])
    return X


def stage_limits(nproc):
    """Frozen winsorisation limits, pooled over TRAINING wells only."""
    tw = [w for w in C.wells() if C.is_train_well(w)]
    C.log(f'[limits] {len(tw)} training wells, <= {NRG_SUB} row groups each')
    t0 = time.time(); parts = []
    with Pool(nproc) as p:
        for k, X in enumerate(p.imap(_limits_one, tw)):
            parts.append(X)
            C.log(f'   [{k+1:2d}/{len(tw)}] {X.shape[0]:7d} rows [{time.time()-t0:.0f}s]')
    X = np.vstack(parts); del parts
    X = np.where(np.isfinite(X), X, np.nan)
    lo = np.nanquantile(X, C.WINSOR, axis=0)
    hi = np.nanquantile(X, 1 - C.WINSOR, axis=0)
    med = np.nanmedian(X, axis=0)
    np.savez(LIMS, lo=lo, hi=hi, med=med, feats=np.array(C.feats_all()),
             n_rows=np.int64(X.shape[0]), train_wells=np.array(tw))
    C.log(f'[limits] pooled {X.shape[0]:,} rows -> {LIMS}  [{time.time()-t0:.0f}s]')


# ------------------------------------------------------------------ stage 2: frozen basis
def _prep_well(well, L):
    """Winsorise at frozen limits, tile-demean, return (Vd, Cd, tile_count).

    Vd  (n,148) tile-demeaned winsorised raw features
    Cd  (n,3)   tile-demeaned cubic radial basis
    """
    F = C.feats_all()
    t = _read(well, F + _meta_cols())
    n = t.num_rows
    tile = t.column('tile').to_numpy()
    ut, tc = np.unique(tile, return_inverse=True); tc = tc.astype(np.int32); nt = len(ut)
    ci = t.column('cell_i').to_numpy().astype(np.float64)
    cj = t.column('cell_j').to_numpy().astype(np.float64)
    Cb = radial_basis(ci, cj)
    Cd = np.column_stack([demean(Cb[:, k], tc, nt) for k in range(Cb.shape[1])])
    lo, hi, med = L['lo'], L['hi'], L['med']
    Vd = np.empty((n, len(F)), np.float64)
    for k, f in enumerate(F):
        v = t.column(f).to_numpy().astype(np.float64)
        if not np.isfinite(v).all():
            v = np.where(np.isfinite(v), v, med[k])
        np.clip(v, lo[k], hi[k], out=v)
        Vd[:, k] = demean(v, tc, nt)
    return Vd, Cd, n


def _basis_one(args):
    well, = args
    L = np.load(LIMS)
    Vd, Cd, n = _prep_well(well, L)
    # Sufficient statistics for the FROZEN radial fit and, via the identity below, for the
    # covariance of the corrected features -- so one pass suffices for radial + scale + PCA.
    G = Cd.T @ Cd                    # (3,3)
    B = Cd.T @ Vd                    # (3,148)
    S = Vd.T @ Vd                    # (148,148)
    s1 = Vd.sum(0)                   # (148,)
    return G, B, S, s1, n


def stage_basis(nproc):
    tw = [w for w in C.wells() if C.is_train_well(w)]
    C.log(f'[basis] full read of {len(tw)} training wells')
    nf = len(C.feats_all())
    G = np.zeros((3, 3)); B = np.zeros((3, nf)); S = np.zeros((nf, nf)); s1 = np.zeros(nf); N = 0
    t0 = time.time()
    with Pool(nproc) as p:
        for k, (g, b, s, m, n) in enumerate(p.imap_unordered(_basis_one, [(w,) for w in tw])):
            G += g; B += b; S += s; s1 += m; N += n
            C.log(f'   [{k+1:2d}/{len(tw)}] n={n:7d} [{time.time()-t0:.0f}s]')

    # frozen radial coefficients (ridge-stabilised exactly as the baseline does)
    beta = np.linalg.solve(G + 1e-6 * np.eye(3), B)                   # (3,148)
    # covariance of corrected = S - 2 beta'B + beta'G beta   (tile-demeaned, so mean ~ 0)
    Scorr = S - beta.T @ B - B.T @ beta + beta.T @ G @ beta
    Scorr = 0.5 * (Scorr + Scorr.T)
    var = np.maximum(np.diag(Scorr) / max(N - 1, 1), 1e-300)
    sd = np.sqrt(var)
    sd[~np.isfinite(sd) | (sd <= 0)] = 1.0

    # PCA on the CELL-INTRINSIC block only, correlation scale, training plates only.
    # Dead (degenerate-variance) features are removed from the PCA input entirely.
    fi_names, fi, nb_names, nb = C.feats_split()
    dead = sd[fi] < DEAD_SD
    if dead.any():
        C.log(f'[basis] dropping {int(dead.sum())} dead intrinsic feature(s): '
              + ', '.join(np.array(fi_names)[dead]))
        fi = fi[~dead]; fi_names = list(np.array(fi_names)[~dead])
    D = np.diag(1.0 / sd[fi])
    Corr = D @ Scorr[np.ix_(fi, fi)] @ D / max(N - 1, 1)
    Corr = 0.5 * (Corr + Corr.T)
    ev, EV = np.linalg.eigh(Corr)
    o = np.argsort(ev)[::-1]
    ev = ev[o]; EV = EV[:, o]
    W40 = EV[:, :NPC]                                                 # (138,40)
    vexp = ev[:NPC] / max(ev.sum(), 1e-300)

    np.savez(BASIS, beta=beta, sd=sd, W40=W40, eig=ev[:NPC], var_explained=vexp,
             feat_intrinsic=np.array(fi_names), idx_intrinsic=fi,
             feat_nbr=np.array(nb_names), idx_nbr=nb, n_intrinsic=np.int64(len(fi)),
             n_train_cells=np.int64(N), train_wells=np.array(tw),
             feats=np.array(C.feats_all()))
    C.log(f'[basis] N={N:,}  cum var explained by {NPC} PCs = {vexp.sum():.4f}')
    C.log(f'[basis] wrote {BASIS}  [{time.time()-t0:.0f}s]')


# ------------------------------------------------------------------ stage 3: apply
def _apply_one(args):
    well, = args
    out = f'{C.VN_PC}/{well}.npz'
    if os.path.exists(out):
        return well, -1, 0.0
    t0 = time.time()
    L = np.load(LIMS); Bs = np.load(BASIS, allow_pickle=True)
    beta, sd, W40 = Bs['beta'], Bs['sd'], Bs['W40']
    fi, nb = Bs['idx_intrinsic'], Bs['idx_nbr']
    F = C.feats_all()

    Vd, Cd, n = _prep_well(well, L)
    # ---- TOTAL arm: technical correction only (tile offset already applied, + radial) --------
    Vt = Vd - Cd @ beta
    Zt = Vt / sd                                                 # frozen per-feature scale
    X40T = (Zt[:, fi] @ W40).astype(np.float32)

    # ---- CONDITIONED arm: additionally residualise on endpoint geometry, per-well design ----
    # Matches the s12_feat.py recipe (COND_COVS + their squares, tile-demeaned) so the ONLY
    # difference from the total arm is the geometry conditioning; same scale, same loadings.
    cov_idx = [F.index(c) for c in C.COND_COVS]
    Q = [Vd[:, k] for k in cov_idx] + [Vd[:, k] ** 2 for k in cov_idx]
    Q = np.column_stack(Q)
    Q = Q - Q.mean(0)
    Gq = Q.T @ Q + 1e-6 * np.eye(Q.shape[1])
    Vc = Vt - Q @ np.linalg.solve(Gq, Q.T @ Vt)
    Zc = Vc / sd
    X40C = (Zc[:, fi] @ W40).astype(np.float32)

    # ---- GEOMETRY OUTCOMES: the 10 excluded neighbourhood features, corrected + scaled -------
    GEOF = Zt[:, nb].astype(np.float32)

    # ---- align to the kept-cell space used by step14/base and step14/pc ----------------------
    b = np.load(f'{C.B14}/{well}.npz')
    cellidx = b['cellidx'].astype(np.int64)
    if cellidx.max() >= n:
        raise ValueError(f'{well}: cellidx max {cellidx.max()} >= bytile rows {n}')
    np.savez(out, X40T=X40T[cellidx], X40C=X40C[cellidx], GEOF=GEOF[cellidx],
             cellidx=cellidx.astype(np.int32), n_all=np.int64(n))
    return well, int(len(cellidx)), time.time() - t0


def stage_apply(nproc):
    os.makedirs(C.VN_PC, exist_ok=True)
    ws = C.wells()
    C.log(f'[apply] {len(ws)} wells -> {C.VN_PC}')
    t0 = time.time()
    with Pool(nproc) as p:
        for k, (w, nk, s) in enumerate(p.imap_unordered(_apply_one, [(w,) for w in ws])):
            tag = 'cached' if nk < 0 else f'{nk:7d} kept {s:.0f}s'
            C.log(f'   [{k+1:2d}/{len(ws)}] {w} {tag} [{time.time()-t0:.0f}s]')
    C.log(f'[apply] done [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    os.makedirs(C.VN, exist_ok=True); os.makedirs(C.VN_LOG, exist_ok=True)
    if stage in ('limits', 'all'): stage_limits(nproc)
    if stage in ('basis', 'all'):  stage_basis(nproc)
    if stage in ('apply', 'all'):  stage_apply(nproc)
