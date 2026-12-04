"""vNext -- isolate the same-GENE-different-guide bleedover route.

The estimator excludes same-GUIDE edges but keeps same-GENE different-guide edges by design, so a
recipient carrying guide 2 of gene g beside a donor carrying guide 1 contributes its own gene-g
autonomous phenotype to g's neighbour statistic.  That route needs no miscalling at all.

This recomputes the contact-band neighbour statistic over the same 58 channel-resolved features with
same-GENE exclusion instead, so the drop in the autonomous/spatial mirror slope measures that route
directly.  No permutation null is needed -- the mirror slope is a regression across genes.

Artefact: /mnt/SPATIAL/vnext/samegene_effect.npz
usage: vn_samegene.py
"""
import os, sys, time
import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_channel_hits import build_feats

FE = build_feats()
NF = len(FE)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(M):
        return M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                              for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def main():
    t0 = time.time()
    I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
    genes = np.array(C.genes()); NG = len(genes)
    Ug = np.zeros((NU, 1, NF), np.float32)   # same-GUIDE exclusion (baseline)
    Un = np.zeros((NU, 1, NF), np.float32)   # same-GENE exclusion
    Wg = np.zeros(NU); Wn = np.zeros(NU)
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
        M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
        tile = b['tile'].astype(np.int64); n = M.shape[0]
        R = prep(M, tile)
        ego, alt, band, bb = Q.edges(w)
        gid = bb['gid'].astype(np.int64); pat = bb['pat'].astype(np.int64)
        lo, hi = C.well_slice(w)
        deg = np.bincount(ego[band == 0], minlength=n).astype(np.float64)
        R = partial1(R, deg, tile)
        gene_of_cell = UG[pat + lo]                       # gene label per cell, via its patch
        c0 = band == 0
        e, a = ego[c0], alt[c0]
        gp = (pat[a] + lo).astype(np.int64)
        kg = gid[e] != gid[a]                             # same-guide excluded (baseline)
        kn = gene_of_cell[e] != gene_of_cell[a]           # same-gene excluded (stricter)
        for mask, U, W in ((kg, Ug, Wg), (kn, Un, Wn)):
            K.edge_accumulate(e[mask], gp[mask], np.zeros(int(mask.sum()), np.int64),
                              np.ones(int(mask.sum())), np.ascontiguousarray(R), U, 1)
            W += np.bincount(gp[mask], minlength=NU)
        C.log(f'   samegene {w} guide-excl {int(kg.sum())} gene-excl {int(kn.sum())} '
              f'({100*(1-kn.sum()/max(kg.sum(),1)):.2f}% dropped) [{time.time()-t0:.0f}s]')

    out = {}
    for nm, U, W in (('guide', Ug, Wg), ('gene', Un, Wn)):
        S = np.zeros((NG, NF)); nn = np.zeros(NG)
        K.patch_to_gene(UG, np.ascontiguousarray(U.reshape(NU, NF).astype(np.float64)), S)
        K.patch_to_gene_count(UG, W, nn)
        out[f'E_{nm}'] = S / np.maximum(nn, 1)[:, None]
        out[f'n_{nm}'] = nn
    np.savez('/mnt/SPATIAL/vnext/samegene_effect.npz', genes=genes, feats=np.array(FE), **out)
    C.log(f'[samegene] wrote samegene_effect.npz [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
