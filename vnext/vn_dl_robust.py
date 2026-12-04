"""vNext -- robust aggregation: the other way a non-linear per-cell map can help.

The quadratic arm asks whether the neighbour effect lives in higher MOMENTS.  This asks a
different question: whether the plain mean is simply a bad estimator of the first moment.

CellProfiler residuals are heavy-tailed, and the gene statistic is an unweighted mean over a few
thousand edges, so a handful of extreme cells can dominate a gene's signature.  A monotone squash
applied per cell before aggregation is still a "mean of f(R)", but it is a far better-conditioned
one -- this is the classical robust-location argument, not a new hypothesis about biology.

All transforms act in the SAME fixed 20 autonomous PCs as vn_dl_quad.py, so `lin20` here is
numerically the identical control and the arms are directly comparable.

  lin20   P                          plain mean (the published estimator, in this basis)
  nscore  within-tile normal scores  fully rank-based, immune to any monotone outlier
  winsor  clip at +-2 SD             bounded influence, keeps scale
  tanh    tanh(P/1.5)                smooth bounded influence
  srt     sign(P)*sqrt(|P|)          variance-stabilising, milder than the above

usage: vn_dl_robust.py [nperm]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
from scipy.special import ndtri
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_fitness import patch_cells

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 0
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)
V = np.asarray(np.load('/mnt/SPATIAL/vnext/dl_cache2/_basis.npz', allow_pickle=True)['V'], np.float64)
NP_ = V.shape[1]
BLOCKS = ['lin20', 'nscore', 'winsor', 'tanh', 'srt']
D = NP_ * len(BLOCKS)
C.log(f'robust readout D={D}: {len(BLOCKS)} transforms x {NP_} PCs')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def normal_scores(P, code):
    """Within-tile rank -> normal quantile, per column."""
    out = np.empty_like(P)
    order = np.argsort(code, kind='stable')
    cs = code[order]
    bnd = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    bnd = np.r_[bnd, len(cs)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        idx = order[a:b]; m = b - a
        if m < 8:
            out[idx] = 0.0
            continue
        blk = P[idx]
        r = np.argsort(np.argsort(blk, axis=0), axis=0) + 1.0
        out[idx] = ndtri(r / (m + 1.0))
    return out


U = np.zeros((NU, 1, D), np.float32); W = np.zeros(NU)
Aown = np.zeros((NU, D)); Nown = np.zeros(NU)
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, alt, band, _ = Q.edges(w)
    n = R.shape[0]
    deg = np.bincount(ego[band == 0], minlength=n).astype(float)
    R = partial1(R, deg, tile)
    P = R @ V; del R
    sd = np.maximum(P.std(0, keepdims=True), 1e-9)
    Pz = P / sd
    X = np.hstack([P,
                   normal_scores(P, tile),
                   np.clip(Pz, -2, 2) * sd,
                   np.tanh(Pz / 1.5) * sd,
                   np.sign(P) * np.sqrt(np.abs(P))])
    del P, Pz
    X = partial1(prep(X, tile), deg, tile)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    gp_own = (pat + lo).astype(np.int64)
    Aown += np.stack([np.bincount(gp_own, weights=X[:, c], minlength=NU) for c in range(D)], 1)
    Nown += np.bincount(gp_own, minlength=NU)
    K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(X), U, 1)
    W += np.bincount(gp, minlength=NU)
    del X
    C.log(f'   robust {w} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, D).astype(np.float64)); del U
pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])


def stat(lab):
    S = np.zeros((NG, D)); nn_ = np.zeros(NG)
    K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, nn_)
    return S / np.maximum(nn_, 1)[:, None], nn_


obs, nobs = stat(UG)
Ag = Aown / np.maximum(Nown, 1)[:, None]
S2 = np.zeros((NG, D)); ng = np.zeros(NG)
K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2); K.patch_to_gene_count(UG, Nown, ng)
np.savez('/mnt/SPATIAL/vnext/robust_sig.npz', genes=genes, obs=obs, n=nobs,
         auto=S2 / np.maximum(ng, 1)[:, None], blocks=np.array(BLOCKS), npc=NP_)
C.log(f'wrote robust_sig.npz (D={D})')
