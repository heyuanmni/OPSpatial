"""vNext -- candidate graph constructions, behind one interface.

Every neighbour-effect result is conditional on which cells count as neighbours, and that choice
was never tested. The default "contact band" is a CENTROID distance of 0-15.94 um, which on
20-30 um HeLa cells yields mean degree 1.60 with 15.9% of cells isolated -- it selects unusually
close pairs rather than touching ones.

    build(well, spec) -> ego, alt, dist_um, ncell

TIER 1 reads the cached K=24 candidate graph (step14/base), which is distance-sorted and hard
capped at C.RMAX_UM = 31.87 um. Any Tier-1 graph inherits that cap.

  r<X>        radius <= X um                      r16 (current default), r24, r32
  knn<k>      k nearest regardless of distance    knn3 knn4 knn6 knn8
  mknn<k>     mutual k-NN (both directions)       mknn4 mknn6
  adapt<a>    d_ij <= a * max(d3_i, d3_j)         adapt1.0 adapt1.3 adapt1.6

`adapt` replaces the planned size-normalised `touch-alpha`: that needed raw cell_area, but bytile
stores area z-scored (min -3.66), so physical radii are not recoverable. Scaling by each cell's own
3rd-nearest-neighbour distance achieves the same intent -- a threshold that adapts to local cell
size and density rather than assuming one global scale -- using only quantities we have.

TIER 2 rebuilds from raw coordinates (cell_i, cell_j in bytile, verified raw: they reproduce the
stored cdist to 0.004 px). Coordinates are TILE-LOCAL, so graphs are built per tile; cells in
different tiles are never neighbours, matching the candidate graph.

  delaunay<P> Delaunay triangulation, edges > P um pruned   delaunay24 delaunay32 delaunay48
  gabriel<P>  Gabriel subgraph of the Delaunay              gabriel32

Delaunay is SpatialProp's construction (they prune at 200 um). Gabriel is the stricter subgraph:
an edge survives only if no third cell lies inside the circle having that edge as diameter.

usage: vn_graphs.py [spec]      # self-test on one well
"""
import os, sys, re
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

SPECS = (['r16', 'r24', 'r32'] + [f'knn{k}' for k in (3, 4, 6, 8)] +
         [f'mknn{k}' for k in (4, 6)] + [f'adapt{a}' for a in ('1.0', '1.3', '1.6')] +
         [f'delaunay{p}' for p in (24, 32, 48)] + ['gabriel32'])


def _cand(well):
    b = np.load(f'{C.B14}/{well}.npz')
    cand = b['cand']; d = b['cdist'].astype(np.float64) * C.PX_UM
    ok = (cand >= 0) & np.isfinite(d) & (d >= 0)
    return cand, d, ok, cand.shape[0], b


def _sym(ego, alt, dist, n):
    """Symmetrise and de-duplicate: an undirected edge appears once in each direction."""
    e = np.concatenate([ego, alt]); a = np.concatenate([alt, ego])
    dd = np.concatenate([dist, dist])
    key = e.astype(np.int64) * n + a
    _, i = np.unique(key, return_index=True)
    return e[i], a[i], dd[i]


def _tier1(well, spec):
    cand, d, ok, n, b = _cand(well)
    K = cand.shape[1]
    rows = np.repeat(np.arange(n, dtype=np.int64), K)
    cols = cand.ravel().astype(np.int64)
    dv = d.ravel(); ov = ok.ravel()
    if spec.startswith('r'):
        cut = float(spec[1:])
        m = ov & (dv <= cut + 1e-9)
    elif spec.startswith('mknn'):
        k = int(spec[4:])
        rank = np.tile(np.arange(K), n)
        m = ov & (rank < k)
        e, a = rows[m], cols[m]
        s = set(zip(e.tolist(), a.tolist()))
        keep = np.fromiter(((a[i], e[i]) in s for i in range(len(e))), bool, len(e))
        e, a, dd = e[keep], a[keep], dv[m][keep]
        return _sym(e, a, dd, n) + (n,)
    elif spec.startswith('knn'):
        k = int(spec[3:])
        rank = np.tile(np.arange(K), n)
        m = ov & (rank < k)
    elif spec.startswith('adapt'):
        al = float(spec[5:])
        d3 = np.where(ok[:, 2], d[:, 2], np.where(ok[:, 1], d[:, 1], C.RMAX_UM))
        thr = al * np.maximum(d3[rows], d3[cols.clip(0)])
        m = ov & (dv <= thr)
    else:
        raise ValueError(spec)
    return _sym(rows[m], cols[m], dv[m], n) + (n,)


def _tier2(well, spec):
    import pyarrow.parquet as pq
    from scipy.spatial import Delaunay, cKDTree
    prune = float(re.sub(r'[a-z]', '', spec))
    gabriel = spec.startswith('gabriel')
    b = np.load(f'{C.B14}/{well}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{well}.parquet').read(columns=['cell_i', 'cell_j'])
    xy = np.column_stack([t.column('cell_i').to_numpy().astype(np.float64),
                          t.column('cell_j').to_numpy().astype(np.float64)])[ci] * C.PX_UM
    tile = b['tile'].astype(np.int64)
    n = len(ci)
    E, A, D = [], [], []
    for tt in np.unique(tile):
        idx = np.where(tile == tt)[0]
        if len(idx) < 4:
            continue
        P = xy[idx]
        try:
            tri = Delaunay(P)
        except Exception:
            continue
        s = tri.simplices
        pr = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
        pr = np.unique(np.sort(pr, 1), axis=0)
        dd = np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1)
        k = dd <= prune
        pr, dd = pr[k], dd[k]
        if gabriel and len(pr):
            mid = 0.5 * (P[pr[:, 0]] + P[pr[:, 1]]); rad = dd / 2
            tree = cKDTree(P)
            keep = np.ones(len(pr), bool)
            for i, (mc, r) in enumerate(zip(mid, rad)):
                nb = tree.query_ball_point(mc, r * (1 - 1e-9))
                if len(set(nb) - {int(pr[i, 0]), int(pr[i, 1])}):
                    keep[i] = False
            pr, dd = pr[keep], dd[keep]
        E.append(idx[pr[:, 0]]); A.append(idx[pr[:, 1]]); D.append(dd)
    if not E:
        return np.array([], np.int64), np.array([], np.int64), np.array([]), n
    return _sym(np.concatenate(E), np.concatenate(A), np.concatenate(D), n) + (n,)


def build(well, spec):
    """(ego, alt, dist_um, ncell) for one well under one construction."""
    return _tier2(well, spec) if spec.startswith(('delaunay', 'gabriel')) else _tier1(well, spec)


if __name__ == '__main__':
    w = C.wells()[0]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    print(f'self-test on {w}\n{"spec":<12}{"edges":>12}{"mean deg":>10}{"isolated":>10}'
          f'{"med d um":>10}{"max d um":>10}')
    print('-' * 64)
    for s in ([only] if only else SPECS):
        e, a, d, n = build(w, s)
        deg = np.bincount(e, minlength=n)
        print(f'{s:<12}{len(e):>12,}{deg.mean():>10.2f}{100*(deg==0).mean():>9.1f}%'
              f'{np.median(d) if len(d) else 0:>10.1f}{d.max() if len(d) else 0:>10.1f}')
