"""vNext -- nuclear nematic order and topological defects, and whether they can be recovered here.

Epithelial monolayers show nematic order in cell/nuclear elongation, with +1/2 (comet) and -1/2
(trefoil) topological defects where the director field winds; in published work cell extrusion and
death concentrate at +1/2 defects (Saw et al., Nature 2017). The question is whether HeLa nuclei in
this screen carry recoverable nematic structure and defects, and whether anything about them
depends on genotype.

THE DATA PROBLEM. Raw nuclear orientation is not stored. The per-cell table holds a standardised
version (range -1.35..1.49, sd 0.80) whose extremes also drift from well to well, so the usual trick
of calling the extremes +-pi/2 is unreliable. What IS recoverable: for an elongated nucleus the
bounding-box aspect ratio is a cosine in the true angle, log(h/w) ~ a cos(2 theta), so fitting that
curve per well gives the scale and zero of the angle map from the data itself.

WHAT IS AND IS NOT VALIDATED. The bounding box constrains theta only up to sign (cosine is even),
so the SIGN of the angle, which decides whether a defect is +1/2 or -1/2, is checked separately by
asking which sign makes nuclear orientation line up with the bond direction to neighbours. A wrong
sign would swap the two defect types, so this is reported, not assumed.

METHOD. Per tile: Delaunay triangulation of nuclear centroids; director = elongation-weighted
nematic tensor averaged over the cell and its Delaunay neighbours (raw per-cell orientation is too
noisy to wind: it produces defects everywhere); defect charge = winding of the smoothed director
around each triangle; adjacent defect triangles merged. NULL: shuffle (theta, elongation) among
cells within the tile and rerun the identical pipeline, which keeps the marginal distribution and
destroys only the spatial arrangement. Real order should give FEWER defects than the shuffle.

usage: vn_topology.py [nwells]
"""
import sys, os, time, glob
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import Delaunay, cKDTree
from scipy.optimize import least_squares
from concurrent.futures import ProcessPoolExecutor

SP = '/mnt/SPATIAL'; PX = 0.2125
OUT = f'{SP}/vnext/topo'; os.makedirs(OUT, exist_ok=True)


def calibrate(z, asp, e):
    sel = e >= np.quantile(e, 0.7)
    zz, aa = z[sel], asp[sel]
    ed = np.linspace(np.quantile(zz, .004), np.quantile(zz, .996), 41); c = .5 * (ed[1:] + ed[:-1])
    med = np.array([np.median(aa[(zz >= ed[i]) & (zz < ed[i + 1])]) for i in range(40)])
    f = lambda p: p[2] * np.cos(2 * p[0] * (c - p[1])) + p[3] - med
    r = least_squares(f, [1.10, 0.07, 0.28, 0.0], loss='soft_l1')
    return r.x[0], r.x[1], r.x[2], float(np.sqrt(np.mean(r.fun ** 2)))


def wrap(d):
    return (d + np.pi / 2) % np.pi - np.pi / 2


def tile_defects(xy, theta, wgt, rng=None, shuffle=False):
    """returns (defect xy, charge, per-cell smoothed order S) for one tile"""
    n = len(xy)
    if shuffle:
        p = rng.permutation(n); theta, wgt = theta[p], wgt[p]
    tri = Delaunay(xy)
    ptr, ind = tri.vertex_neighbor_vertices
    nn = np.median(cKDTree(xy).query(xy, k=2)[0][:, 1])
    qx, qy = wgt * np.cos(2 * theta), wgt * np.sin(2 * theta)
    Qx, Qy, W = qx.copy(), qy.copy(), wgt.copy()
    for i in range(n):
        nb = ind[ptr[i]:ptr[i + 1]]
        Qx[i] += qx[nb].sum(); Qy[i] += qy[nb].sum(); W[i] += wgt[nb].sum()
    S = np.hypot(Qx, Qy) / np.maximum(W, 1e-9)
    th = 0.5 * np.arctan2(Qy, Qx)
    alpha = np.pi / 2 - th                     # director angle in the (x=col, y=row) frame
    T = tri.simplices
    P = xy[T]
    area2 = (P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 1, 1] - P[:, 0, 1])
    flip = area2 < 0
    T = np.where(flip[:, None], T[:, [0, 2, 1]], T)          # counter-clockwise in the frame
    P = xy[T]
    el = np.max(np.stack([np.hypot(*(P[:, a] - P[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))]), 0)
    good = el <= 3.0 * nn
    a0, a1, a2 = alpha[T[:, 0]], alpha[T[:, 1]], alpha[T[:, 2]]
    ch = (wrap(a1 - a0) + wrap(a2 - a1) + wrap(a0 - a2)) / (2 * np.pi)
    dm = good & (np.abs(ch) > 0.25)
    if not dm.any():
        return np.zeros((0, 2)), np.zeros(0), S
    cen = P[dm].mean(1); cc = np.sign(ch[dm]) * 0.5
    lab = np.arange(len(cen))
    tr = cKDTree(cen)
    for i, j in tr.query_pairs(1.6 * nn):          # merge defect triangles that touch
        a, b = lab[i], lab[j]; lab[lab == b] = a
    keep = []; pos = []; chg = []
    for u in np.unique(lab):
        m = lab == u; c = cc[m].sum()
        if abs(c) >= 0.25:
            pos.append(cen[m].mean(0)); chg.append(c)
    return (np.array(pos).reshape(-1, 2), np.array(chg), S)


def process(w):
    t0 = time.time(); rng = np.random.default_rng(1)
    b = np.load(f'{SP}/step14/base/{w}.npz'); ci = b['cellidx']; tile = b['tile']
    t = pq.ParquetFile(f'{SP}/bytile/{w}.parquet').read(
        columns=['nucleus_orientation', 'nucleus_eccentricity', 'cell_i', 'cell_j',
                 'bounds_0', 'bounds_1', 'bounds_2', 'bounds_3']).to_pandas()
    z = t.nucleus_orientation.to_numpy(); e = t.nucleus_eccentricity.to_numpy()
    asp = np.log(((t.bounds_2 - t.bounds_0 + 1).clip(lower=1) / (t.bounds_3 - t.bounds_1 + 1).clip(lower=1)).to_numpy())
    s, z0, a, rms = calibrate(z, asp, e)
    z, e = z[ci], e[ci]
    theta = s * (z - z0)
    xy_all = np.column_stack([t.cell_j.to_numpy()[ci], t.cell_i.to_numpy()[ci]]) * PX     # x=col, y=row, um
    wgt_all = (np.argsort(np.argsort(e)) / (len(e) - 1.0))                                     # elongation rank in [0,1]
    res = dict(well=w, s=s, z0=z0, a=a, rms=rms, n=len(ci))
    d_plus = np.full(len(ci), np.nan); d_minus = np.full(len(ci), np.nan); Sbar = np.zeros(len(ci))
    nreal = {+1: 0, -1: 0}; nshuf = {+1: 0, -1: 0}; ncell = 0
    A_pos = []; A_neg = []; al_real = []; al_shuf = []
    for tl in np.unique(tile):
        k = np.where(tile == tl)[0]
        if len(k) < 80: continue
        xy, th, wg = xy_all[k], theta[k], wgt_all[k]
        ncell += len(k)
        dp, ch, S = tile_defects(xy, th, wg)
        Sbar[k] = S
        for c in (+1, -1): nreal[c] += int((np.sign(ch) == c).sum())
        for kind, sgn in ((+1, +1), (-1, -1)):
            m = np.sign(ch) == kind
            if m.any():
                dd = cKDTree(dp[m]).query(xy)[0]
                (d_plus if kind == 1 else d_minus)[k] = dd
        _, chs, _ = tile_defects(xy, th, wg, rng, shuffle=True)
        for c in (+1, -1): nshuf[c] += int((np.sign(chs) == c).sum())
        # alignment validations on elongated nuclei
        tri = Delaunay(xy); ptr, ind = tri.vertex_neighbor_vertices
        el = wg > 0.6
        ii = np.repeat(np.arange(len(xy)), np.diff(ptr)); jj = ind
        sel = el[ii] & el[jj] & (np.hypot(*(xy[ii] - xy[jj]).T) < 30)
        ii, jj = ii[sel], jj[sel]
        if len(ii) > 20:
            bond = np.arctan2(xy[jj, 1] - xy[ii, 1], xy[jj, 0] - xy[ii, 0])
            A_pos.append(np.mean(np.cos(2 * th[ii] + 2 * bond))); A_neg.append(np.mean(np.cos(2 * th[ii] - 2 * bond)))
            al_real.append(np.mean(np.cos(2 * (th[ii] - th[jj]))))
            pp = rng.permutation(len(xy)); al_shuf.append(np.mean(np.cos(2 * (th[pp][ii] - th[pp][jj]))))
    res.update(ncell=ncell, plus=nreal[1], minus=nreal[-1], plus_shuf=nshuf[1], minus_shuf=nshuf[-1],
               align_real=float(np.mean(al_real)), align_shuf=float(np.mean(al_shuf)),
               bond_pos=float(np.mean(A_pos)), bond_neg=float(np.mean(A_neg)), sec=time.time() - t0)
    np.savez(f'{OUT}/{w}.npz', d_plus=d_plus.astype(np.float32), d_minus=d_minus.astype(np.float32),
             Sbar=Sbar.astype(np.float32), theta=theta.astype(np.float32), xy=xy_all.astype(np.float32))
    return res


if __name__ == '__main__':
    ws = sorted(os.path.basename(f)[:-8] for f in glob.glob(f'{SP}/bytile/*.parquet'))
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ws = ws[::max(1, len(ws) // nw)][:nw] if nw < len(ws) else ws
    print(f'{len(ws)} wells', flush=True)
    with ProcessPoolExecutor(min(len(ws), 12)) as ex:
        R = list(ex.map(process, ws))
    print(f'\n{"well":27s}{"scale s":>8}{"z0":>7}{"fit rms":>8} | {"+1/2":>6}{"-1/2":>6} per 1k cells | {"shuffle":>14} | '
          f'{"align":>6}{"shuf":>6} | {"bond +/-":>14}')
    print('-' * 118)
    for r in R:
        k = 1000.0 / r['ncell']
        print(f'{r["well"][-18:]:27s}{r["s"]:>8.3f}{r["z0"]:>7.3f}{r["rms"]:>8.3f} | {r["plus"]*k:>6.2f}{r["minus"]*k:>6.2f}'
              f'{"":>15}| {r["plus_shuf"]*k:>6.2f}{r["minus_shuf"]*k:>6.2f}{"":>2}|'
              f'{r["align_real"]:>7.3f}{r["align_shuf"]:>6.3f} | {r["bond_pos"]:>+7.3f}{r["bond_neg"]:>+7.3f}')
    tot = lambda k: sum(r[k] for r in R); nc = tot('ncell')
    print(f'\nPOOLED: defects per 1000 cells  real +1/2 {1000*tot("plus")/nc:.2f}  -1/2 {1000*tot("minus")/nc:.2f}'
          f'   |  shuffled +1/2 {1000*tot("plus_shuf")/nc:.2f}  -1/2 {1000*tot("minus_shuf")/nc:.2f}')
    print(f'        real/shuffle defect ratio: {(tot("plus")+tot("minus"))/(tot("plus_shuf")+tot("minus_shuf")):.2f}'
          f'   (< 1 means the director field is smoother than chance)')
    print(f'        +1/2 : -1/2 = {tot("plus")/max(tot("minus"),1):.2f} real, {tot("plus_shuf")/max(tot("minus_shuf"),1):.2f} shuffled'
          f'   (topological neutrality predicts ~1)')
