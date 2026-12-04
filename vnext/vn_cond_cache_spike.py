"""vNext -- per-cell cache for the conditional model p(x_i | g_i, N_i, rho_i).

Differs from every existing cache in three ways, each forced by a measurement:

1. **NO `partial1`.** Every other cache projects the contact-degree direction out of all 202
   features. That is right when degree is a nuisance and wrong here: density is a CONDITIONING
   VARIABLE (question ii), and degree is a mediator of the perturbation, not a confounder of it.
   `prep(M, tile)` only.

2. **Raw density is carried separately.** The 10 neighbourhood features inside `X` are globally
   z-scored in `bytile` before tile-demeaning, so they are not usable as density covariates, and
   they are dropped from the TARGET (192 of 202) so the model is not asked to predict density from
   density. Raw density survives only in `{B14}` `Z`: cols 1-2 log1p(#cells within 75/150px),
   3-4 1st/2nd-NN distance px, 7 capped degree within 150px. Plus tile-border distance, which no
   existing code handles -- cells near a tile edge have systematically deflated density because
   `vn_graphs` never links across tiles.

3. **mknn4, not band-0.** Measured on the band-0 different-guide graph: mean degree 0.76 and
   **46.8% of cells isolated**. mknn4 gives degree 2.08 and 12.6% isolated at higher split-half
   reliability (0.184 vs 0.040 for r32).

Edges are stored as a flat list with a `same_guide` flag so the trainer can take either edge policy
without a rebuild.

usage: vn_cond_cache.py [spec] [outdir]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G
from vn_shared import prep

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else f'/mnt/SPATIAL/vnext/cond_cache_{SPEC}'
# RAW-TABLE SPIKE. Planting after prep() tests the estimator given a clean effect. Planting into
# the raw CellProfiler table tests the whole pipeline, including tile-centring -- which matters
# because clone-mates are spatially contiguous, so a gene's donors cluster within tiles and so does
# the neighbourhood effect they induce, and prep() subtracts the within-tile mean. The ratio of
# post-prep to raw-planted power is exactly what preprocessing costs.
SPIKE = os.environ.get('SPIKE', '')
RAWSD = os.environ.get('RAWSD', '')
os.makedirs(OUT, exist_ok=True)

META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
# drop the 10 neighbourhood features from the TARGET (FROZEN.json excluded_neighbourhood_features)
import re
NBRPAT = re.compile(r'(number_neighbors|percent_touching|first_neighbor_distance|'
                    r'second_neighbor_distance|angle_between_neighbors)')
KEEP = np.array([not NBRPAT.search(f) for f in FE])
TGT = [f for f, k in zip(FE, KEEP) if k]
COORD = ['cell_i', 'cell_j']
I = C.idx(); UG = I['UG'].astype(np.int64); UGD = I['UGD'].astype(np.int64)
print(f'{len(FE)} numeric features -> {len(TGT)} targets ({(~KEEP).sum()} neighbourhood dropped)',
      flush=True)
print(f'graph {SPEC} -> {OUT}\n', flush=True)

t0 = time.time()
for w in C.wells():
    o = f'{OUT}/{w}.npz'
    if os.path.exists(o):
        continue
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE + COORD)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    XY = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in COORD])[ci]
    del t
    tile = b['tile'].astype(np.int64); pat = b['pat'].astype(np.int64)
    gid = b['gid'].astype(np.int32); Zb = np.asarray(b['Z'], np.float64)
    lo, _ = C.well_slice(w)
    if SPIKE:
        _S = np.load(SPIKE); _D = _S['delta'].astype(np.float64)      # (NG, |KEEP|), post-prep units
        _sd = np.load(RAWSD)['sd'] if RAWSD else np.ones(int(KEEP.sum()))
        _e, _a, _d, _n = G.build(w, SPEC)
        _gid = b['gid'].astype(np.int64)
        _k = _gid[_e] != _gid[_a]
        _ee, _aa = _e[_k], _a[_k]
        _own = UG[pat + lo]
        _c = np.maximum(np.bincount(_ee, minlength=_n), 1).astype(np.float64)
        _dg = _own[_aa]
        _col = np.where(KEEP)[0]
        for _j, _cj in enumerate(_col):
            M[:, _cj] += (np.bincount(_ee, weights=_D[_dg, _j], minlength=_n) / _c) * _sd[_j]
    R = prep(M, tile)[:, KEEP]          # prep only -- NO partial1
    del M
    e, a, d_um, n = G.build(w, SPEC)
    same = (gid[e] == gid[a])
    degree_all = np.bincount(e, minlength=n).astype(np.float32)
    degree_diff = np.bincount(e[~same], minlength=n).astype(np.float32)
    # tile-border distance: cells near an edge have deflated density because graphs are tile-local
    bord = np.empty(n)
    for tt in np.unique(tile):
        m = tile == tt
        p = XY[m]
        bord[m] = np.minimum.reduce([p[:, 0]-p[:, 0].min(), p[:, 0].max()-p[:, 0],
                                     p[:, 1]-p[:, 1].min(), p[:, 1].max()-p[:, 1]])
    # rho: raw density only. Zb cols 1,2 = log1p counts @75/150px; 3,4 = 1st/2nd NN dist px;
    # 7 = capped degree @150px.  Plus graph degree and border distance.
    rho = np.column_stack([Zb[:, 1], Zb[:, 2], Zb[:, 3], Zb[:, 4], Zb[:, 7],
                           degree_all, degree_diff, bord * C.PX_UM]).astype(np.float32)
    np.savez(o, X=R.astype(np.float16), own=UG[pat + lo].astype(np.int32),
             guide=UGD[pat + lo].astype(np.int32), gid=gid,
             pat=(pat + lo).astype(np.int32), tile=tile.astype(np.int32),
             rho=rho, ego=e.astype(np.int32), alt=a.astype(np.int32),
             edist=d_um.astype(np.float32), esame=same,
             plate=np.int8(C.plates().index(C.plate_of(w))))
    C.log(f'   cond {w}  n={n}  E={len(e)}  deg_all={degree_all.mean():.2f} '
          f'deg_diff={degree_diff.mean():.2f} iso={100*(degree_diff==0).mean():.1f}% '
          f'[{time.time()-t0:.0f}s]')
np.savez(f'{OUT}/_meta.npz', targets=np.array(TGT), feats_all=np.array(FE), keep=KEEP,
         rho_names=np.array(['log1p_n75', 'log1p_n150', 'nn1_px', 'nn2_px', 'deg150',
                             'deg_graph_all', 'deg_graph_diff', 'border_um']), spec=SPEC)
print(f'\nwrote {OUT} ({len(C.wells())} wells) + _meta.npz')
