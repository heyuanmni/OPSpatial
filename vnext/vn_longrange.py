"""vNext -- IS THE EFFECT ACTUALLY CONTACT-MEDIATED, OR A REGIONAL FIELD EFFECT?

The estimator only ever computed 0-16, 16-24, 24-32 um.  All three sit inside one local patch, so
decay across them cannot distinguish cell-to-cell transmission from cells simply sharing local
conditions (sub-tile density, media, illumination).  Tile-block centring removes tile-level
structure but nothing finer.

This measures the same statistic out to 200 um WITHIN a tile (tiles are ~575 um across), using the
identical residual: winsorised, tile-demeaned, standardised, band-0 degree partialled out,
different-guide donors only, OR-referenced at the end.

  If the effect decays to ~0 by 64-128 um  -> genuinely local, contact/juxtacrine framing survives.
  If it is flat out to 200 um              -> a regional field effect, and "neighbour" is the wrong
                                              word for the whole project.

usage: vn_longrange.py [nwells]
"""
import os, sys, time, collections
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
from vn_shared import prep
from vn_channel_hits import build_feats

NW = int(sys.argv[1]) if len(sys.argv) > 1 else 4
FE = build_feats()
chan = np.array([('dapi' if 'dapi' in f else 'tubulin' if 'tubulin' in f
                  else 'phalloidin' if 'phalloidin' in f else 'shape') for f in FE])
BINS = [(0, 16), (16, 32), (32, 64), (64, 128), (128, 200)]
CHS = ['dapi', 'tubulin', 'phalloidin']
M = np.stack([(chan == c) / (chan == c).sum() for c in CHS])


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


genes = np.array(C.genes()); NG = len(genes)
acc = np.zeros((NG, len(BINS), len(CHS))); cnt = np.zeros((NG, len(BINS)))
t0 = time.time()
for w in C.wells()[:NW]:
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE + ['cell_i', 'cell_j'])
    X = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    ii = t.column('cell_i').to_numpy()[ci] * C.PX_UM
    jj = t.column('cell_j').to_numpy()[ci] * C.PX_UM
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64)
    lo, hi = C.well_slice(w); pat = b['pat'].astype(np.int64)
    gene_of = C.idx()['UG'].astype(np.int64)[pat + lo]
    R = prep(X, tile)
    ego, alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=len(R)).astype(float)
    R = partial1(R, deg, tile)
    Rc = R @ M.T                                   # (n, 3) channel means
    for tt in np.unique(tile):
        m = np.where(tile == tt)[0]
        if len(m) < 50: continue
        P = np.column_stack([ii[m], jj[m]]).astype(np.float32)
        D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(-1))
        g_ = gene_of[m]; gd_ = gid[m]; r_ = Rc[m]
        diff = gd_[:, None] != gd_[None, :]
        for bi, (a_, z_) in enumerate(BINS):
            mask = diff & (D >= a_) & (D < z_)
            if not mask.any(): continue
            rec, don = np.nonzero(mask)          # recipient rec, donor don
            np.add.at(acc[:, bi, :], g_[don], r_[rec])
            np.add.at(cnt[:, bi], g_[don], 1)
    C.log(f'   longrange {w} [{time.time()-t0:.0f}s]')

E = acc / np.maximum(cnt, 1)[:, :, None]
import re
ORP = re.compile(r'^OR\d+[A-Z]\d*$')
orm = np.array([bool(ORP.match(g)) for g in genes])
E = E - E[orm].mean(0, keepdims=True)
np.savez('/mnt/SPATIAL/vnext/longrange.npz', genes=genes, E=E, n=cnt,
         bins=np.array(BINS), channels=np.array(CHS))
print(f'\nmedian pairs per gene per band: ' +
      '  '.join(f'{a}-{z}um {np.median(cnt[:, i]):.0f}' for i, (a, z) in enumerate(BINS)))
MOD = {'proteasome': r'^PSM[ABCD]\d+$', 'ribosome': r'^RP[LS]\d+[AX]?$',
       'DNM2': r'^DNM2$', 'PAK2': r'^PAK2$', 'CUL3|RBX1': r'^(CUL3|RBX1)$'}
print(f'\n{"module":<14}{"channel":<12}' + ''.join(f'{a}-{z}um'.rjust(11) for a, z in BINS))
print('-' * 80)
for nm, pat in MOD.items():
    sel = np.array([bool(re.match(pat, g)) for g in genes])
    for ci_, c in enumerate(CHS):
        v = E[sel][:, :, ci_].mean(0)
        rel = v / v[0] if abs(v[0]) > 1e-9 else v * np.nan
        print(f'{nm:<14}{c:<12}' + ''.join(f'{x:>11.3f}' for x in v) +
              '   rel ' + ' '.join(f'{x:.2f}' for x in rel))
print('\nwrote longrange.npz')
