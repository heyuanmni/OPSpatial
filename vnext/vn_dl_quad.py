"""vNext -- is there ANY neighbour information a non-linear readout can see that a linear one cannot?

The gene-level spatial signature is a MEAN over edges: S_g = mean of R_i over cells touching g.
For any LINEAR map f, S^f = S @ W -- a rotation, which cosine retrieval is nearly invariant to.
So a learned encoder can only win by being non-linear, and the cheapest decisive test of whether
non-linearity buys anything is to put the non-linearity in by hand and run the SAME estimator.

Concretely: project each cell's residual onto the fixed 20 autonomous PCs (the basis the supervised
encoders predict into), then append second-order terms.  A mean over squares is a VARIANCE, and a
mean over cross-products is a COVARIANCE, so this arm sees exactly the thing the linear estimator
is blind to -- a donor that pushes a subpopulation of its neighbours into a distinct state without
moving the population mean.

  lin20   P                     the linear control, identical basis
  quad    P, P^2                adds per-axis variance response
  quadx   P, P^2, P_i*P_j       adds covariance response across the top axes
  absP    P, |P|                adds a robust scale response

No training, no labels, no GPU.  If none of these beats lin20, non-linearity in the readout is not
where the missing information is, and that bounds what any encoder can achieve.

usage: vn_dl_quad.py [ncross] [nperm]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_fitness import patch_cells

NX = int(sys.argv[1]) if len(sys.argv) > 1 else 8
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 0
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)
B = np.load('/mnt/SPATIAL/vnext/dl_cache2/_basis.npz', allow_pickle=True)
V = np.asarray(B['V'], np.float64)                   # 202 x 20, fixed
NP_ = V.shape[1]
iu = np.triu_indices(NX, 1)
NAMES = ([f'P{i}' for i in range(NP_)] + [f'P{i}^2' for i in range(NP_)] +
         [f'P{i}P{j}' for i, j in zip(*iu)] + [f'|P{i}|' for i in range(NP_)])
D = len(NAMES)
SL = dict(lin20=slice(0, NP_), quad=slice(0, 2 * NP_),
          quadx=slice(0, 2 * NP_ + len(iu[0])), absP=None)
C.log(f'readout D={D}: {NP_} linear + {NP_} squares + {len(iu[0])} cross + {NP_} abs')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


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
    X = np.hstack([P, P * P, P[:, iu[0]] * P[:, iu[1]], np.abs(P)])
    del P
    # the non-linear columns need the same tile-centring and degree-partialling as the linear ones,
    # otherwise their gene means would carry raw tile and density structure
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
    C.log(f'   quad {w} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, D).astype(np.float64)); del U
pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')


def stat(lab):
    S = np.zeros((NG, D)); nn_ = np.zeros(NG)
    K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, nn_)
    return S / np.maximum(nn_, 1)[:, None], nn_


obs, nobs = stat(UG)
Z = np.zeros_like(obs)
if NPERM > 0:
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 2027)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
        e_, _ = stat(lp); acc += e_; acc2 += e_ * e_
        if (i + 1) % 50 == 0:
            C.log(f'   perm {i+1}/{NPERM}')
    mu_ = acc / NPERM; sd_ = np.sqrt(np.maximum(acc2 / NPERM - mu_ * mu_, 1e-300))
    Z = (obs - mu_) / sd_
Ag = Aown / np.maximum(Nown, 1)[:, None]
S2 = np.zeros((NG, D)); ng = np.zeros(NG)
K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2); K.patch_to_gene_count(UG, Nown, ng)
np.savez('/mnt/SPATIAL/vnext/quad_sig.npz', genes=genes, obs=obs, Z=Z, n=nobs,
         auto=S2 / np.maximum(ng, 1)[:, None], names=np.array(NAMES), npc=NP_, nx=NX,
         n_cross=len(iu[0]))
C.log(f'wrote quad_sig.npz (D={D})')
