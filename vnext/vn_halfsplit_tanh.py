"""vNext -- split-half signatures for the ROBUST readout, to test whether bounded influence and
noise whitening compose.

Original header follows.

vNext -- split-half gene signatures, so the readout can be whitened by its own noise.

PCA ranks directions by TOTAL variance of the gene signature.  Retrieval does not care about
variance, it cares about signal-to-noise: a direction is useful when genes differ along it by more
than the estimator's own error.  Those are different objectives, and the gap between them is
exactly what PC truncation leaves on the table.

To exploit that, the estimator's noise covariance has to be measured.  This pass runs the identical
estimator but accumulates each gene's signature TWICE, once from plate group 0 (LaC024A-D) and once
from group 1 -- the dataset's own split.  Then for gene g:

    noise covariance   W = cov(S0 - S1) / 2        (independent halves, so the difference is pure error)
    signal covariance  B = cov((S0 + S1)/2) - W/2

and the optimal linear readout is the leading generalized eigenvectors of (B, W), i.e. PCA after
whitening by W.  That is the best any linear map can do, so it is the honest bar for a learned one.

usage: vn_halfsplit.py [--feats raw202|quad|robust]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_fitness import patch_cells

GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
plates = C.plates()
C.log(f'half-split on {NF} features, groups {dict(zip(plates, GROUP))}')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


V = np.asarray(np.load('/mnt/SPATIAL/vnext/dl_cache2/_basis.npz', allow_pickle=True)['V'], np.float64)
NPC = V.shape[1]
U = [np.zeros((NU, 1, NPC), np.float32) for _ in range(2)]
W = [np.zeros(NU) for _ in range(2)]
t0 = time.time()
for w in C.wells():
    grp = int(GROUP[plates.index(C.plate_of(w))])
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=R.shape[0]).astype(float)
    R = partial1(R, deg, tile)
    P = R @ V; del R
    sd_ = np.maximum(P.std(0, keepdims=True), 1e-9)
    R = partial1(prep(np.tanh(P / (1.5 * sd_)) * sd_, tile), deg, tile)   # tanh: best single transform
    del P
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(R), U[grp], 1)
    W[grp] += np.bincount(gp, minlength=NU)
    del R
    C.log(f'   half[{grp}] {w} [{time.time()-t0:.0f}s]')

S = []
for h in range(2):
    U2 = np.ascontiguousarray(U[h].reshape(NU, NPC).astype(np.float64))
    Sg = np.zeros((NG, NPC)); n = np.zeros(NG)
    K.patch_to_gene(UG, U2, Sg); K.patch_to_gene_count(UG, W[h], n)
    S.append(Sg / np.maximum(n, 1)[:, None])
    del U2
n0 = np.zeros(NG); n1 = np.zeros(NG)
K.patch_to_gene_count(UG, W[0], n0); K.patch_to_gene_count(UG, W[1], n1)
np.savez('/mnt/SPATIAL/vnext/halfsplit_tanh.npz', genes=genes, feats=np.array(FE),
         S0=S[0], S1=S[1], n0=n0, n1=n1)
C.log(f'wrote halfsplit_tanh.npz  edges/gene: group0 med {np.median(n0):.0f}, group1 med {np.median(n1):.0f}')
