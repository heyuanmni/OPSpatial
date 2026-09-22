"""vNext -- perturbation-level signatures A_g, S_g, O_g and the autonomous-orthogonal S_perp_g.

The question the whole downstream evaluation exists to answer is NOT "does spatial information
help retrieve CORUM complexes" -- the baseline already showed it does on Funk and hurts on
PERISCOPE.  It is the sharper one: does the spatial signature carry functional information that
the AUTONOMOUS signature does not already contain?

    A_g       autonomous phenotype signature (the existing Cell Painting profile)
    S_g       vNext spatial signature: tau over distance bands x phenotype channels
    O_g       clone organisation / fitness / geometry -- kept SEPARATE, never folded into S
    S_perp_g  S_g with everything linearly predictable from (A_g, coverage, fitness, clone size,
              clonality enrichment) removed

S_perp is the honest arm.  If A+S beats A but A+S_perp does not, the spatial block was measuring
the autonomous axes better, not adding new ones.  The residualisation is fitted on TRAINING GENES
ONLY inside each evaluation fold and applied to held-out genes -- fitting it on all genes would
leak the very structure the test is about.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, C_STEP16 := '/mnt/SPATIAL/step16')
import vn_common as C

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; NPC = C.NPC


def load_perm(path):
    z = np.load(path, allow_pickle=True)
    return np.nan_to_num(z['Z']), z['n_band']


def split_channels(Z):
    """(NG, NB*NCH) -> phenotype part (NB*NPC) and geometry part (NB*4), band-major."""
    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    ge = np.array([b * NCH + f for b in range(NB) for f in range(NPC, NCH)])
    return Z[:, ph], Z[:, ge]


def build_A():
    """Autonomous signature: the existing CP profile, in the 5050-gene SPATIAL index."""
    import s16_lib as L
    cp = L.cp_cache()
    qg = cp['genes'].astype(str)
    CP = np.nan_to_num(cp['median_Z'].astype(np.float64))
    r = L.spatial_row_index(qg)
    A = np.zeros((NG, CP.shape[1]))
    ok = r >= 0
    A[r[ok]] = CP[ok]
    has = np.zeros(NG, bool); has[r[ok]] = True
    return A, has


def build_O(Zgeom, n_band):
    """Organisation / fitness / geometry signature.  Deliberately kept out of S."""
    I = C.idx()
    UG = I['UG'].astype(np.int64)
    npatch = np.bincount(UG, minlength=NG).astype(float)
    # patch sizes need the per-well cell counts; approximate with donor pair counts + patch counts
    cells = n_band[:, 0].astype(float)
    feats = [np.log1p(npatch), np.log1p(cells), np.log1p(n_band.sum(1)),
             cells / np.maximum(npatch, 1)]
    return np.column_stack(feats + [Zgeom])


def conditioning_set(A, Zgeom, n_band):
    """What S_perp is made orthogonal to: autonomous profile + coverage/fitness/clonality."""
    I = C.idx()
    UG = I['UG'].astype(np.int64)
    npatch = np.bincount(UG, minlength=NG).astype(float)
    cells = n_band[:, 0].astype(float)
    extra = np.column_stack([
        np.log1p(npatch),                                   # clone count
        np.log1p(cells),                                    # coverage / fitness proxy
        np.log1p(n_band.sum(1)),                            # total exposure
        cells / np.maximum(npatch, 1),                      # mean clone size
        np.log1p(n_band[:, 0]) - np.log1p(np.maximum(n_band[:, 2], 1)),   # clonality enrichment
    ])
    return np.column_stack([A, extra])


def residualise_on_train(Y, Xc, train_mask, ridge=1e-3):
    """Fit Y ~ Xc on TRAINING genes only, subtract the prediction everywhere.

    Returns the residual for all genes; held-out rows never influenced the fit.
    """
    Y = np.asarray(Y, float); Xc = np.asarray(Xc, float)
    D = np.column_stack([np.ones(len(Xc)), Xc])
    tr = train_mask
    G = D[tr].T @ D[tr]
    G[np.diag_indices_from(G)] += ridge * max(np.trace(G) / max(len(G), 1), 1e-12)
    B = np.linalg.solve(G, D[tr].T @ Y[tr])
    return Y - D @ B


def prep(X):
    """Identical preprocessing for every arm: MAD-scale columns, then row-normalise."""
    import s16_lib as L
    X = np.nan_to_num(np.asarray(X, float))
    if X.shape[1] == 0:
        return X
    return L.blockprep(X / L.mad_scale(X), 'rn')
