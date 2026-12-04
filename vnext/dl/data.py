"""Assemble the frozen-encoder recipient-neighbour dataset for the downstream DL model.

Per well, for every kept recipient cell i (>=1 cross-guide contact neighbour) we store:
  R_i (44)                 cross-fitted residual embedding (the outcome; autonomous removed)
  meta: gene_i, patch_i, tile_i, plate/fold, clone_size_i, degree_i
  edges (CSR): for each i, its cross-guide contact/near/far neighbours -> donor gene id, band, dist
The primary encoder is frozen: R is taken as-is, never re-fit here.
usage: dl/data.py [nwells]   (default: all)
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vn_common as C
import vn_q as Q
from vn_fitness import patch_cells
OUT = f'{C.VN}/dl'; os.makedirs(OUT, exist_ok=True)

def build_well(w, UG_by_patch, pc_by_patch, plate_idx):
    r = C.load_resid(w, require_crossfit=False, root=C.VN_RESID)
    R = r['R'].astype(np.float32); fold = r['fold'].astype(np.int16); ncell = R.shape[0]
    b = np.load(f'{C.B14}/{w}.npz')
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64); tile = b['tile'].astype(np.int32)
    lo, hi = C.well_slice(w)
    gpat = (pat + lo).astype(np.int64)                       # global patch id
    gene_i = UG_by_patch[gpat].astype(np.int32)              # recipient gene (via its patch)
    clone_i = pc_by_patch[gpat].astype(np.int32)
    ego, alt, band, _ = Q.edges(w)
    keep = gid[ego] != gid[alt]                              # cross-guide only (clonality mask, HARD)
    ego, alt, band = ego[keep], alt[keep], band[keep].astype(np.int8)
    donor_gene = UG_by_patch[(pat[alt] + lo)].astype(np.int32)
    order = np.argsort(ego, kind='stable')
    ego, alt, band, donor_gene = ego[order], alt[order], band[order], donor_gene[order]
    deg = np.bincount(ego, minlength=ncell).astype(np.int32)
    ptr = np.zeros(ncell + 1, np.int64); ptr[1:] = np.cumsum(deg)
    kept = deg >= 1
    np.savez(f'{OUT}/{w}.npz', R=R, fold=fold, gene_i=gene_i, patch_i=gpat.astype(np.int64),
             tile_i=tile, clone_i=clone_i, degree_i=deg, kept=kept,
             ptr=ptr, nb_gene=donor_gene, nb_band=band,
             plate=np.int16(plate_idx))
    return ncell, int(kept.sum()), len(ego)

def main():
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else len(C.wells())
    I = C.idx(); UG = I['UG'].astype(np.int64)              # per-patch gene index
    pc = patch_cells()
    plates=sorted(set(C.plate_of(w) for w in C.wells())); p2i={p:i for i,p in enumerate(plates)}
    wells = C.wells()[:nw]; t0 = time.time(); tot=0
    for k, w in enumerate(wells):
        nc, nk, ne = build_well(w, UG, pc, p2i[C.plate_of(w)]); tot += nk
        C.log(f'  [{k+1}/{len(wells)}] {w}: {nc} cells, {nk} recipients, {ne} edges [{time.time()-t0:.0f}s]')
    C.log(f'[dl-data] {tot} recipient cells over {len(wells)} wells -> {OUT}')

if __name__ == '__main__':
    main()
