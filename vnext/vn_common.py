"""OPSpatial vNext -- shared paths, fold machinery, admission rules and IO contracts.

Nothing in this module reads a phenotype or a neighbour label.  It exists so that every vNext
stage agrees on (a) where artefacts live, (b) what an independent experimental unit is, and
(c) which genes are testable -- and so that a residual file can never be loaded without the fold
metadata that proves it was produced out-of-fold.

THE UNIT HIERARCHY, verified on disk rather than assumed:

    cell  <  clone patch  <  tile (BLOCK)  <  well  <  plate

`s12_patch.py` merges tile-units into clone patches inside ONE well, and `idx__wellp.npz['off']`
partitions the global patch array by well, so a patch can never straddle a well and therefore can
never straddle a plate.  `BLOCK` ids are likewise well-disjoint (checked in tests).  That is what
makes leave-one-plate-out cross-fitting safe: no clone patch is ever split across folds.
"""
import os, re, json
import numpy as np

# ---------------------------------------------------------------- paths (Funk / SPATIAL)
SPATIAL   = '/mnt/SPATIAL'
B14       = f'{SPATIAL}/step14/base'          # cand, cdist, Z, gid, pat, tile, cellidx
PC14      = f'{SPATIAL}/step14/pc'            # X40  (geometry-CONDITIONED phenotype, baseline)
FEAT12    = f'{SPATIAL}/step12/feat'          # Xr, guide, gene, X_um, Y_um, is4n, is_mitotic, keep
PATCH12   = f'{SPATIAL}/step12/patch'
IDXP      = f'{SPATIAL}/step12/unit/idx__wellp.npz'
BYTILE    = f'{SPATIAL}/bytile'               # raw per-cell parquet (input to the pheno rebuild)
GM_NPY    = f'{SPATIAL}/step12/GM.npy'        # in-sample per-guide global mean (the vNext baseline arm)
B40_NPZ   = f'{SPATIAL}/step14/b40.npz'       # W40 (148,40)
FEATS_RAW = f'{SPATIAL}/step12/feats_raw.json'
GENES_NPY = f'{SPATIAL}/step3/genes.npy'
GUIDES_NPY= f'{SPATIAL}/step3/guides.npy'
STEP16    = f'{SPATIAL}/step16'
GT        = '/mnt/QPROF/groundtruth'
QPROF     = '/home/unix/hni/QPROF'

VN        = f'{SPATIAL}/vnext'
VN_PC     = f'{VN}/pc_total'                  # X40T : geometry-UNCONDITIONED phenotype
VN_RESID  = f'{VN}/resid'
VN_Q      = f'{VN}/q'
VN_EXP    = f'{VN}/exposure'
VN_JOINT  = f'{VN}/joint'
VN_PERM   = f'{VN}/perm'
VN_SIG    = f'{VN}/sig'
VN_EVAL   = f'{VN}/eval'
VN_SIM    = f'{VN}/sim'
VN_LOG    = f'{VN}/log'

# ---------------------------------------------------------------- frozen design constants
PX_UM      = 0.2125                                            # Funk phenotype pixel size
BANDS_UM   = [(0.0, 15.94), (15.94, 23.90), (23.90, 31.87)]    # contact / near / far -- unchanged
RMAX_UM    = BANDS_UM[-1][1]
NB         = len(BANDS_UM)
NPC        = 40
GEO_COLS   = [3, 4, 5, 7]        # base Z: 1st-nn dist, 2nd-nn dist, pct touching, capped degree
GEO_NAMES  = ['geo_first_nn_dist', 'geo_second_nn_dist', 'geo_pct_touching', 'geo_degree']
NCH        = NPC + len(GEO_COLS)                               # 44 outcome channels
DENS_COL   = 3
MIN_CONTACT_PAIRS = 50           # gene admission rule, identical to the baseline
MEDCHI2    = 0.45493642311957305
ORPAT      = re.compile(r'^OR\d+[A-Z]\d*$')
NTC_NAME   = 'nontargeting'

# vNext seeds.  Deliberately disjoint from the baseline (19000 / 20000 / 20100 / 19 / 20260915)
# so that no vNext run can ever be mistaken for, or overwrite, a baseline artefact.
SEED_FOLD      = 21000   # nothing random about plate folds, kept for guide-shrinkage tie-breaks
SEED_PERM      = 21100   # block permutation
SEED_PERM_STRAT= 21200   # fitness-stratified permutation
SEED_QNULL     = 21300   # label permutation used to estimate expected same-guide edge counts
SEED_SIM       = 21400
SEED_SHORTCUT  = 21500
SEED_EVALFOLD  = 21600

_CACHE = {}


# ---------------------------------------------------------------- index / unit hierarchy
def idx():
    """The global patch index.  UG patch->gene, UGD patch->guide, BLOCK patch->tile, off/wells."""
    if 'idx' not in _CACHE:
        z = np.load(IDXP, allow_pickle=True)
        _CACHE['idx'] = dict(UG=z['UG'].astype(np.int32), UGD=z['UGD'].astype(np.int32),
                             BLOCK=z['BLOCK'].astype(np.int64), SPLIT=z['SPLIT'].astype(np.int8),
                             off=z['off'].astype(np.int64),
                             wells=[str(w) for w in z['wells']])
    return _CACHE['idx']


def wells():
    return idx()['wells']


def plate_of(well):
    """'20200202_6W-LaC024A__A1' -> '20200202_6W-LaC024A'.  The largest independent unit here."""
    return well.split('__')[0]


def plates():
    return sorted({plate_of(w) for w in wells()})


def well_slice(well):
    """(lo, hi) into the global patch arrays for this well."""
    I = idx(); i = I['wells'].index(well)
    return int(I['off'][i]), int(I['off'][i + 1])


def genes():
    if 'genes' not in _CACHE:
        _CACHE['genes'] = np.load(GENES_NPY, allow_pickle=True).astype(str)
    return _CACHE['genes']


def guides():
    if 'guides' not in _CACHE:
        _CACHE['guides'] = np.load(GUIDES_NPY, allow_pickle=True).astype(str)
    return _CACHE['guides']


def or_control_mask():
    """Olfactory-receptor cutting controls: they cut but hit nothing expressed."""
    return np.array([bool(ORPAT.match(g)) for g in genes()])


def ntc_index():
    g = list(genes())
    return g.index(NTC_NAME) if NTC_NAME in g else -1


# ---------------------------------------------------------------- folds
def plate_folds(nfold=None):
    """Leave-one-plate-out by default.  Returns {plate: fold_id}.

    Splitting by plate (never by cell, never by patch) is the whole point: a clone patch lives in
    exactly one well and therefore exactly one plate, so no fold boundary can cut a clone.
    """
    P = plates()
    nfold = len(P) if nfold is None else int(nfold)
    return {p: (i % nfold) for i, p in enumerate(P)}, nfold


def patch_fold(nfold=None):
    """fold id for every one of the ~11.47M global patches, via its well's plate."""
    pf, nfold = plate_folds(nfold)
    I = idx()
    out = np.empty(len(I['UG']), np.int8)
    for i, w in enumerate(I['wells']):
        out[int(I['off'][i]):int(I['off'][i + 1])] = pf[plate_of(w)]
    return out, nfold


# ---------------------------------------------------------------- admission
def admit(n_contact, drop_or=True, drop_ntc=True):
    """Gene admission, identical rule to the baseline: >= 50 contact-band pairs.

    `n_contact` is the per-gene contact-band pair count.  Returns (admitted, real) where `real`
    additionally drops the OR cutting controls and nontargeting -- `real` is the set the
    multiplicity correction is computed over, `admitted & OR` is the calibration yardstick.
    """
    a = np.asarray(n_contact) >= MIN_CONTACT_PAIRS
    nti = ntc_index()
    if drop_ntc and nti >= 0:
        a = a.copy(); a[nti] = False
    real = a.copy()
    if drop_or:
        real = real & ~or_control_mask()
    return a, real


def genomic_lambda(z):
    """Genomic-control lambda.  Target 1.0 on the OR cutting controls."""
    z = np.asarray(z, float); z = z[np.isfinite(z)]
    return float(np.median(z ** 2) / MEDCHI2) if z.size else float('nan')


# ---------------------------------------------------------------- residual IO contract
RESID_REQUIRED = ('R', 'fold', 'nfold', 'mode', 'cellidx', 'crossfit')


def save_resid(well, R, fold, nfold, mode, cellidx, crossfit, **extra):
    """Write out-of-fold residuals WITH their fold metadata.

    `crossfit=False` is allowed (the in-sample arm is a required comparison) but it is recorded in
    the file, so a downstream stage can never silently treat an in-sample residual as cross-fitted.
    """
    os.makedirs(VN_RESID, exist_ok=True)
    np.savez(f'{VN_RESID}/{well}.npz', R=R.astype(np.float32), fold=np.asarray(fold, np.int8),
             nfold=np.int64(nfold), mode=np.str_(mode), cellidx=np.asarray(cellidx, np.int32),
             crossfit=np.bool_(crossfit), **extra)


def load_resid(well, require_crossfit=True, root=None):
    z = np.load(f'{root or VN_RESID}/{well}.npz', allow_pickle=False)
    missing = [k for k in RESID_REQUIRED if k not in z.files]
    if missing:
        raise ValueError(f'{well}: residual file lacks fold metadata {missing}; refusing to load. '
                         'Re-run vn_resid.py -- an in-sample residual must never reach the '
                         'spatial model unnoticed.')
    if require_crossfit and not bool(z['crossfit']):
        raise ValueError(f'{well}: residual was fitted IN SAMPLE (mode={str(z["mode"])}). '
                         'Pass require_crossfit=False only for the explicit comparison arm.')
    return z


# ---------------------------------------------------------------- misc
def banded(d_um):
    """Band index per distance in microns; -1 outside every band."""
    b = np.full(len(d_um), -1, np.int8)
    for k, (a, z) in enumerate(BANDS_UM):
        b[(d_um >= a) & (d_um < z)] = k
    return b


def log(msg, fh=None):
    print(msg, flush=True)
    if fh:
        fh.write(msg + '\n'); fh.flush()


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    def d(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1, default=d)
    return path

# ---------------------------------------------------------------- phenotype feature split
# The 10 coordinate-derived neighbourhood columns.  These are EXCLUDED from the X40_total PCA and
# retained separately as geometry outcomes.  The original X40 pipeline regresses the phenotype ON
# four of them (s12_feat.COVS), which is what makes it a geometry-CONDITIONED representation.
NBR_FEATS = [
    'nucleus_number_neighbors_1', 'nucleus_percent_touching_1',
    'nucleus_first_neighbor_distance', 'nucleus_second_neighbor_distance',
    'nucleus_angle_between_neighbors',
    'cell_number_neighbors_1', 'cell_percent_touching_1',
    'cell_first_neighbor_distance', 'cell_second_neighbor_distance',
    'cell_angle_between_neighbors',
]
# The four the baseline residualises on (s12_feat.py:18) -- a strict subset of NBR_FEATS.
COND_COVS = ['cell_first_neighbor_distance', 'cell_second_neighbor_distance',
             'cell_number_neighbors_1', 'cell_percent_touching_1']
WINSOR = 1e-3
CTR    = 1480.          # tile centre in px; acquisition-position (radial) artifact basis


def feats_all():
    """The 148 raw feature names, in the frozen order used by GM.npy / W40 / basis.npz."""
    if 'feats' not in _CACHE:
        _CACHE['feats'] = json.load(open(FEATS_RAW))
    return _CACHE['feats']


def feats_split():
    """(intrinsic_names, intrinsic_idx, nbr_names, nbr_idx) over the 148 raw features."""
    F = feats_all(); nb = set(NBR_FEATS)
    ii = [k for k, f in enumerate(F) if f not in nb]
    ni = [k for k, f in enumerate(F) if f in nb]
    return [F[k] for k in ii], np.array(ii), [F[k] for k in ni], np.array(ni)


def train_plates():
    """Designated training plates for every frozen transform (scaling, radial basis, PCA).

    These are exactly `idx__wellp.npz['SPLIT'] == 0` -- the 'select' plates the original project
    designated and then never used.  Freezing on them means no held-out plate influences any
    transform applied to it.
    """
    return [p for p in plates() if p.endswith(('LaC024A', 'LaC024B', 'LaC024C', 'LaC024D'))]


def is_train_well(well):
    return plate_of(well) in set(train_plates())
