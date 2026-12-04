"""vNext -- does ANY coarse-graining scale separate real director-field defects from shuffled ones?

vn_topology.py smoothed over one Delaunay ring and found 0.95x the defects of a shuffled field. That
is a statement about one scale. True topological defects are features of the COARSE-GRAINED field:
as smoothing grows, a field with long-range nematic order should lose defects (pairs annihilate)
faster than a shuffled one, so the real/shuffle ratio should fall. A ratio that stays near 1 at
every scale means there is no long-range order for defects to be defects of.

Also measures the nematic correlation C(r) = <cos 2(theta_i - theta_j)> against distance among
elongated nuclei, which gives the correlation length directly.

usage: vn_topology_scale.py
"""
import numpy as np, pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.spatial import Delaunay, cKDTree
import vn_topology as T

SP = '/mnt/SPATIAL'
WELLS = ['20200202_6W-LaC024A__A1', '20200202_6W-LaC024C__B1', '20200206_6W-LaC025A__A2']
ITERS = [1, 2, 3, 5, 8, 12]
rng = np.random.default_rng(3)


def field(xy, th, wg, iters):
    n = len(xy); tri = Delaunay(xy); ptr, ind = tri.vertex_neighbor_vertices
    A = sp.csr_matrix((np.ones(len(ind)), ind, ptr), shape=(n, n)) + sp.identity(n)
    A = A.tocsr()
    Qx, Qy, W = wg * np.cos(2 * th), wg * np.sin(2 * th), wg.copy()
    for _ in range(iters):
        Qx, Qy, W = A @ Qx, A @ Qy, A @ W
    return tri, np.arctan2(Qy, Qx) * 0.5, np.hypot(Qx, Qy) / np.maximum(W, 1e-9)


def defects(xy, tri, thbar):
    alpha = np.pi / 2 - thbar
    Tt = tri.simplices; P = xy[Tt]
    ar = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    Tt = np.where((ar < 0)[:, None], Tt[:, [0, 2, 1]], Tt); P = xy[Tt]
    nn = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    el = np.max(np.stack([np.hypot(*(P[:, a] - P[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))]), 0)
    a0, a1, a2 = alpha[Tt[:, 0]], alpha[Tt[:, 1]], alpha[Tt[:, 2]]
    ch = (T.wrap(a1 - a0) + T.wrap(a2 - a1) + T.wrap(a0 - a2)) / (2 * np.pi)
    dm = (el <= 3 * nn) & (np.abs(ch) > .25)
    if not dm.any(): return 0
    cen = P[dm].mean(1); lab = np.arange(len(cen)); cc = np.sign(ch[dm]) * .5
    for i, j in cKDTree(cen).query_pairs(1.6 * nn):
        lab[lab == lab[j]] = lab[i]
    return int(sum(abs(cc[lab == u].sum()) >= .25 for u in np.unique(lab)))


rows = {m: [0, 0, 0] for m in ITERS}; Cr = {}; edges = np.array([0, 14, 20, 28, 40, 60, 90, 140])
for w in WELLS:
    b = np.load(f'{SP}/step14/base/{w}.npz'); ci = b['cellidx']; tile = b['tile']
    t = pq.ParquetFile(f'{SP}/bytile/{w}.parquet').read(
        columns=['nucleus_orientation', 'nucleus_eccentricity', 'cell_i', 'cell_j',
                 'bounds_0', 'bounds_1', 'bounds_2', 'bounds_3']).to_pandas()
    z = t.nucleus_orientation.to_numpy(); e = t.nucleus_eccentricity.to_numpy()
    asp = np.log(((t.bounds_2 - t.bounds_0 + 1).clip(lower=1) / (t.bounds_3 - t.bounds_1 + 1).clip(lower=1)).to_numpy())
    s, z0, _, _ = T.calibrate(z, asp, e)
    th_all = (s * (z - z0))[ci]; wg_all = (np.argsort(np.argsort(e[ci])) / (len(ci) - 1.0))
    xy_all = np.column_stack([t.cell_j.to_numpy()[ci], t.cell_i.to_numpy()[ci]]) * T.PX
    for tl in np.unique(tile)[::2]:                       # half the tiles: enough, and faster
        k = np.where(tile == tl)[0]
        if len(k) < 80: continue
        xy, th, wg = xy_all[k], th_all[k], wg_all[k]
        p = rng.permutation(len(k))
        for m in ITERS:
            tri, tb, S = field(xy, th, wg, m); _, tbs, _ = field(xy, th[p], wg[p], m)
            rows[m][0] += defects(xy, tri, tb); rows[m][1] += defects(xy, tri, tbs); rows[m][2] += len(k)
        # nematic correlation among elongated nuclei
        el = np.where(wg > 0.6)[0]
        pr = cKDTree(xy[el]).query_pairs(140.0, output_type='ndarray')
        d = np.hypot(*(xy[el][pr[:, 0]] - xy[el][pr[:, 1]]).T)
        c = np.cos(2 * (th[el][pr[:, 0]] - th[el][pr[:, 1]]))
        bi = np.digitize(d, edges) - 1
        for q in range(len(edges) - 1):
            Cr.setdefault(q, []).append(c[bi == q])
    print(f'  done {w[-18:]}', flush=True)

print(f'\n{"="*86}\nDEFECTS vs COARSE-GRAINING SCALE  (pooled over {len(WELLS)} wells, half the tiles)')
print(f'{"smoothing rings":>16}{"~scale (um)":>13}{"real /1k cells":>16}{"shuffled /1k":>14}{"real / shuffle":>16}')
for m in ITERS:
    r, s_, n = rows[m]
    print(f'{m:>16}{m * 14:>13}{1000 * r / n:>16.2f}{1000 * s_ / n:>14.2f}{r / max(s_, 1):>16.3f}')
print(f'\n{"="*86}\nNEMATIC CORRELATION C(r) = <cos 2(theta_i - theta_j)>, elongated nuclei')
print(f'{"distance (um)":>16}{"C(r)":>10}{"pairs":>12}')
for q in range(len(edges) - 1):
    v = np.concatenate(Cr[q]); print(f'{f"{edges[q]}-{edges[q+1]}":>16}{v.mean():>+10.4f}{len(v):>12,}')
