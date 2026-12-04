"""vNext -- does the deposit contain neighbour signal we are discarding?

The estimator uses 58 of the 202 numeric phenotype features: channel-resolved intensity moments
plus AreaShape.  Dropped: 24 cross-channel colocalisation (K_*), 30 min/median moments, 42
positional, 34 other shape, 2 foci.  Colocalisation in particular is information no intensity
moment expresses.

Runs the identical estimator (contact band, different-guide, degree partialled, tile-centred,
clone-size-stratified null, OR-referenced) on ALL 202, then asks how much of the 202-feature
neighbour signal is ORTHOGONAL to the 58-feature subspace.

usage: vn_fullfeat.py [nperm]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_fitness import patch_cells
from vn_channel_hits import build_feats

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
SUB = build_feats()                      # the 58 currently used
sub_idx = np.array([FE.index(f) for f in SUB])
NF = len(FE)
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)
C.log(f'{NF} features ({len(SUB)} currently used)')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


U = np.zeros((NU, 1, NF), np.float32); W = np.zeros(NU)
Aown = np.zeros((NU, NF)); Nown = np.zeros(NU)
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    R = prep(M, tile)
    ego, alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=M.shape[0]).astype(float)
    R = partial1(R, deg, tile)
    gp_own = (pat + lo).astype(np.int64)
    Aown += np.stack([np.bincount(gp_own, weights=R[:, c], minlength=NU) for c in range(NF)], 1)
    Nown += np.bincount(gp_own, minlength=NU)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(R), U, 1)
    W += np.bincount(gp, minlength=NU)
    C.log(f'   fullfeat {w} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, NF).astype(np.float64)); del U
pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')
def stat(lab):
    S = np.zeros((NG, NF)); n = np.zeros(NG)
    K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, n)
    return S / np.maximum(n, 1)[:, None], n
obs, nobs = stat(UG)
rng = np.random.default_rng(C.SEED_PERM_STRAT + 999)
acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
for i in range(NPERM):
    key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
    e_, _ = stat(lp); acc += e_; acc2 += e_ * e_
    if (i + 1) % 50 == 0: C.log(f'   perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
Z = (obs - mu) / sd
Ag = Aown / np.maximum(Nown, 1)[:, None]
S2 = np.zeros((NG, NF)); ng = np.zeros(NG)
K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2); K.patch_to_gene_count(UG, Nown, ng)
np.savez('/mnt/SPATIAL/vnext/fullfeat.npz', genes=genes, feats=np.array(FE), obs=obs, Z=Z,
         n=nobs, auto=S2 / np.maximum(ng, 1)[:, None], sub_idx=sub_idx)
C.log('wrote fullfeat.npz')
