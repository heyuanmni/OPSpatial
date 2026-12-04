"""vNext -- cache for the SENDER and RECEIVER model arms, under a chosen graph.

Two arms, deliberately not transposes of each other:

  SEND   input  = the recipient cell's own 202-feature residual
         target = the 20-PC autonomous profile of the DONOR it is touching
         asks: is gene g legible in the cells around it?  (sender strength)

  RECV   input  = the cell's EXPOSURE, i.e. the mean donor profile over its contact edges
         target = the cell's own 202-feature residual
         asks: does what a cell is exposed to predict how it responds?  (receiver strength)

The literal transpose of SEND (predict the recipient's gene from the donor's features) would be
degenerate: the graph is symmetrised, so every edge (i,j) has a partner (j,i) and the transpose is
SEND on reversed edges. RECV therefore conditions on exposure rather than on the partner's features.

Gene-disjoint folds differ by arm and that matters: SEND splits on the DONOR gene, RECV on the
RECIPIENT's own gene, because that is the gene whose effect each arm estimates.

Artefact: /mnt/SPATIAL/vnext/sr_cache_<spec>/{well}.npz
usage: vn_sr_cache.py <spec> [outroot]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G
from vn_shared import prep

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
OUT = (sys.argv[2] if len(sys.argv) > 2 else '/mnt/SPATIAL/vnext') + f'/sr_cache_{SPEC}'
os.makedirs(OUT, exist_ok=True)
NPC = 20
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
APC = np.load('/mnt/SPATIAL/vnext/dl_cache2/_apc80.npz', allow_pickle=True)['APC'][:, :NPC]
I = C.idx(); UG = I['UG'].astype(np.int64)
rng = np.random.default_rng(99)
print(f'graph={SPEC} | {len(FE)} features | exposure dim {NPC}', flush=True)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    Gm = Dc.T @ Dc; Gm[np.diag_indices_from(Gm)] += 1e-9 * max(np.trace(Gm) / Gm.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(Gm, Dc.T @ Rc)


t0 = time.time(); tot_e = tot_c = 0
for w in C.wells():
    o = f'{OUT}/{w}.npz'
    if os.path.exists(o):
        continue
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M0 = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own = UG[pat + lo].astype(np.int32)
    e, a, d, n = G.build(w, SPEC)
    deg = np.bincount(e, minlength=n).astype(float)     # pre-exclusion: label-invariant nuisance
    R = partial1(prep(M0, tile), deg, tile); del M0, t
    k = gid[e] != gid[a]
    e2, dg = e[k], own[a[k]].astype(np.int64)
    # exposure: mean donor profile over a cell's different-guide contacts
    cnt = np.bincount(e2, minlength=n).astype(np.float64)
    expo = np.zeros((n, NPC))
    for c in range(NPC):
        expo[:, c] = np.bincount(e2, weights=APC[dg, c], minlength=n)
    expo /= np.maximum(cnt, 1)[:, None]
    # permuted donor labels within tile, for the control arms
    dperm = dg.copy()
    for tt in np.unique(tile[e2]):
        s = np.where(tile[e2] == tt)[0]
        if len(s) > 1:
            dperm[s] = dg[s][rng.permutation(len(s))]
    np.savez(o, X=R.astype(np.float16), expo=expo.astype(np.float16),
             ndon=cnt.astype(np.float32), own=own, ego=e2.astype(np.int32),
             dgene=dg.astype(np.int32), dperm=dperm.astype(np.int32),
             plate=np.int8(C.plates().index(C.plate_of(w))))
    tot_e += len(e2); tot_c += n
    print(f'   {w} cells={n:,} edges={len(e2):,} exposed={(cnt>0).mean()*100:.1f}% '
          f'[{time.time()-t0:.0f}s]', flush=True)
print(f'\ntotal {tot_c:,} cells, {tot_e:,} edges -> {OUT}')
