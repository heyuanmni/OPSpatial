"""vNext -- FULL-dataset, EDGE-LEVEL cache for the per-cell and joint-neighbourhood arms.

Two changes from the subsampled cache:

1. Every cell is kept (33.7M, fp16) rather than 80k per well, so the "more data" hypothesis is
   actually tested rather than assumed away.
2. Rows are EDGES, not recipients.  One edge = one (recipient i, donor j) contact pair, target =
   the 20-PC autonomous profile of gene(j).  This makes the gene-disjoint split trivial and exact:
   an edge belongs to the fold of its donor gene, so fold k trains on edges whose donor gene is
   outside k and is scored on edges whose donor gene is inside it.  No per-row bitmask needed.

For the JOINT arm the model may look at the recipient's whole contact neighbourhood, which creates
a leak the per-cell arm cannot have: j's clone-mates sit next to j and therefore next to i, and
their own autonomous phenotype reveals gene(j) directly, with no neighbour effect involved.  So the
full band-0 adjacency is stored along with each cell's gene, and at gather time every context cell
sharing the donor's GENE is masked out.  Without that mask the joint arm would score well for a
completely cell-autonomous reason.

Stored per well:
  X        (n,202) fp16   tile-centred, degree-partialled residual -- identical to the estimator's
  ego,alt  (E,)    int32  ALL band-0 contact edges (context graph)
  diff     (E,)    bool   subset that is different-guide (the training edges)
  own_gene (n,)    int32  gene of each cell, for the donor-gene context mask
  tile,deg,gid,plate

usage: vn_full_cache.py [outdir]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
from vn_shared import prep

OUT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/SPATIAL/vnext/full_cache'
os.makedirs(OUT, exist_ok=True)
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes())
I = C.idx(); UG = I['UG'].astype(np.int64)
B = np.load('/mnt/SPATIAL/vnext/dl_cache2/_basis.npz', allow_pickle=True)
assert list(B['feats'].astype(str)) == FE, 'feature order drift vs the target basis'
print(f'{len(FE)} features | writing to {OUT}', flush=True)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


rng = np.random.default_rng(4242)
t0 = time.time(); ncell = nedge = 0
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
    k0 = band == 0
    e_all, a_all = ego[k0].astype(np.int32), alt[k0].astype(np.int32)
    diff = (gid[e_all.astype(np.int64)] != gid[a_all.astype(np.int64)])
    own = UG[pat + lo].astype(np.int32)
    # permuted donor assignment, within tile, over the different-guide edges only
    dperm = own[a_all].copy()
    ai = np.where(diff)[0]
    for tt in np.unique(tile[e_all[ai].astype(np.int64)]):
        s = ai[tile[e_all[ai].astype(np.int64)] == tt]
        if len(s) > 1:
            dperm[s] = own[a_all[s]][rng.permutation(len(s))]
    np.savez(f'{OUT}/{w}.npz', X=R.astype(np.float16), ego=e_all, alt=a_all, diff=diff,
             own_gene=own, dperm=dperm.astype(np.int32), tile=tile.astype(np.int32),
             deg=deg.astype(np.float16), gid=gid.astype(np.int32),
             plate=np.int8(C.plates().index(C.plate_of(w))))
    ncell += n; nedge += int(diff.sum())
    del R
    C.log(f'   full {w} cells={n} edges={int(diff.sum())} [{time.time()-t0:.0f}s]')
print(f'\ntotal {ncell:,} cells, {nedge:,} different-guide contact edges', flush=True)
