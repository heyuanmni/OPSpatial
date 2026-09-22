"""vNext [3a] -- the sparse exposure matrix E, its block centring, and the degree nuisance.

    E_igb = sum_{j != i}  q_ij * K_b(d_ij) * 1[gene(j) = g]

Column layout is (gene, band) flattened as g*NB + b, so P = NGENE * NB = 15,150 columns.

NEVER MATERIALISED DENSE.  A dense cell x gene x band tensor would be 30.6M x 15,150 x 3.  E is
held per well as CSR with ~7 nonzeros per row (~2e8 nonzeros total, ~1.9 GB).

BLOCK CENTRING WITHOUT DENSIFYING.  The estimator wants exposure measured against what the cell
should have expected inside its randomization block (tile) -- otherwise a tile that happens to be
enriched for gene g AND carries a technical artefact confounds tau_g.  Centring E within block
would destroy sparsity: every cell would acquire a nonzero for every gene present in its tile
(~570 columns instead of ~7).  It is therefore applied IMPLICITLY, via the identity

    sum_i (E_i - m_t(i)) (E_i - m_t(i))^T  =  E^T E  -  sum_t n_t m_t m_t^T  =  E^T E - M^T M
    sum_i (E_i - m_t(i))^T (R_i - rbar_t)  =  E^T R  -  M^T Rbar

with m_t the within-block column mean of E and M the SPARSE matrix whose rows are sqrt(n_t) m_t
(58,822 tiles x ~570 nonzeros).  Both corrections cost the same order as E^T E itself.  This is
exactly Frisch-Waugh partialling of block fixed effects, done on sparse structure.

The band-wise total weighted degree deg_ib = sum_j q_ij K_b(d_ij) is carried separately and enters
the model UNPENALIZED, so gene composition is never confused with sheer local density.

usage:  vn_exposure.py [hard_clone|known_lineage|adaptive] [nproc]
"""
import os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q

NG = len(C.genes())
P  = NG * C.NB                      # 15,150 exposure columns


def tile_offsets():
    """Global tile id per well: cells carry a well-local tile index in step14/base."""
    off = {}; cur = 0
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz')
        off[w] = cur
        cur += int(b['tile'].max()) + 1
    return off, cur


def build_well(well, mode, qtab, toff):
    """CSR exposure for one well, plus degree and global tile id per cell."""
    ego, alt, band, b = Q.edges(well)
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    ncell = len(gid)
    lo, hi = C.well_slice(well)
    UG = C.idx()['UG'][lo:hi].astype(np.int64)
    psize = np.bincount(pat, minlength=hi - lo).astype(np.int64)

    assert not (ego == alt).any(), f'{well}: self-edge present in candidate graph'

    q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band,
                  psize[pat[alt]], qtab)
    keep = q > 0
    ego, alt, band, q = ego[keep], alt[keep], band[keep], q[keep]

    donor_gene = UG[pat[alt]]                         # alter patch -> gene
    col = donor_gene * C.NB + band

    # collapse duplicate (cell, gene, band) entries -- a recipient touched by several cells of the
    # same donor gene in the same band carries the SUMMED weight (local dose preserved as data)
    key = ego * P + col
    o = np.argsort(key, kind='stable')
    key, qs = key[o], q[o]
    new = np.empty(len(key), bool); new[0] = True; new[1:] = key[1:] != key[:-1]
    idx = np.flatnonzero(new)
    ukey = key[idx]
    data = np.add.reduceat(qs, idx)
    rows = (ukey // P).astype(np.int64)
    cols = (ukey %  P).astype(np.int32)

    indptr = np.zeros(ncell + 1, np.int64)
    np.cumsum(np.bincount(rows, minlength=ncell), out=indptr[1:])

    deg = np.zeros((ncell, C.NB), np.float64)
    for bb in range(C.NB):
        m = band == bb
        deg[:, bb] = np.bincount(ego[m], weights=q[m], minlength=ncell)

    gtile = (b['tile'].astype(np.int64) + toff[well]).astype(np.int32)
    return indptr, cols, data.astype(np.float32), deg.astype(np.float32), gtile, ncell


def _one(args):
    well, mode, toff = args
    out = f'{C.VN_EXP}_{mode}/{well}.npz'
    if os.path.exists(out):
        return well, -1, -1
    qtab = Q.load_q()[0] if mode == 'adaptive' else None
    indptr, cols, data, deg, gtile, ncell = build_well(well, mode, qtab, toff)
    np.savez(out, indptr=indptr, indices=cols, data=data, deg=deg, tile=gtile,
             ncell=np.int64(ncell), P=np.int64(P), mode=np.str_(mode))
    return well, ncell, len(data)


def main():
    mode  = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    assert mode in ('hard_clone', 'known_lineage', 'adaptive')
    out = f'{C.VN_EXP}_{mode}'
    os.makedirs(out, exist_ok=True)
    toff, ntile = tile_offsets()
    C.log(f'[exposure] mode={mode}  P={P} columns  {ntile:,} global tiles -> {out}')
    t0 = time.time(); tot_nnz = 0; tot_cell = 0
    with Pool(nproc) as p:
        for i, (w, n, nnz) in enumerate(p.imap_unordered(
                _one, [(w, mode, toff) for w in C.wells()])):
            if n > 0: tot_cell += n; tot_nnz += nnz
            C.log(f'   [{i+1:2d}/46] {w} '
                  f'{"cached" if n<0 else f"{n:7d} cells {nnz:9d} nnz"} [{time.time()-t0:.0f}s]')
    C.jdump(dict(mode=mode, P=int(P), ntile=int(ntile), cells=int(tot_cell), nnz=int(tot_nnz),
                 nnz_per_cell=float(tot_nnz / max(tot_cell, 1))), f'{out}/_meta.json')
    C.log(f'[exposure] {tot_cell:,} cells  {tot_nnz:,} nonzeros '
          f'({tot_nnz/max(tot_cell,1):.2f}/cell) [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
