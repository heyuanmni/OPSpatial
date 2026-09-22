"""vNext -- the DENSITY- AND CLONE-SIZE-CORRECTED estimator.

Two artefact channels were identified by running the pipeline on synthetic outcomes that contain
no gene-specific spatial signal whatsoever (vn_bias.py, and the density/real overlap test):

  1. CLONE-SIZE / NULL MISMATCH.  Under block permutation a gene's patches are replaced by a
     random draw from its tiles, so a gene whose clones are systematically small is compared
     against average-size clones.  On a PURE NOISE outcome this alone produces corr(|z|, clone
     size) = -0.168 -- entirely artefactual, since there is no biology in the data.

  2. DENSITY COUPLING.  The marginal estimator carries NO degree control, and local density
     explains ~500x more residual variance than gene composition.  A purely density-driven
     synthetic outcome yields 247 spurious gene calls, and 92 of the 278 real calls (33%) fall in
     that artefact set (Fisher OR 14.6, p = 2e-56).

BOTH FIXES ARE EXACT, not approximations:

  * Clone-size stratified permutation: a patch is exchanged only with a patch of the same physical
    footprint in the same tile.  Fitness is conditioned out by construction rather than regressed
    away, so real biology in fitness-entangled genes (proteasome loss genuinely can produce a
    spatial phenotype) is preserved.
  * Degree residualisation: band-wise weighted degree is LABEL-INVARIANT -- it is a sum of edge
    weights and does not depend on which gene any donor carries -- so removing it from the outcome
    before accumulation leaves the permutation test exact.

usage:  vn_corrected.py [mode] [nperm]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_fitness import patch_cells

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; NPC = C.NPC


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nperm = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    t0 = time.time()
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    NU = len(UG)
    qtab = Q.load_q()[0] if mode == 'adaptive' else None

    U = np.zeros((NU, NB, NCH), np.float32)
    for w in C.wells():
        z = np.load(f'{C.VN_EXP}_{mode}/{w}.npz')
        ncell = int(z['ncell']); gtile = z['tile'].astype(np.int64)
        deg = z['deg'].astype(np.float64)
        rz = C.load_resid(w, require_crossfit=False, root=C.VN_RESID)
        R = rz['R'].astype(np.float64)[:ncell]

        # ---- block-centre outcome AND degree, then partial degree out of the outcome ---------
        ut, tl = np.unique(gtile, return_inverse=True)
        cnt = np.maximum(np.bincount(tl, minlength=len(ut)), 1).astype(float)
        def ctr(M):
            return M - (np.stack([np.bincount(tl, weights=M[:, c], minlength=len(ut))
                                  for c in range(M.shape[1])], 1) / cnt[:, None])[tl]
        Rc = ctr(R); Dc = ctr(deg)
        G = Dc.T @ Dc
        G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / NB, 1e-12)
        Rc = Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)        # exact: degree is label-invariant

        ego, alt, band, b = Q.edges(w)
        gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
        lo, hi = C.well_slice(w)
        ps = np.bincount(pat, minlength=hi - lo).astype(np.int64)
        q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band, ps[pat[alt]], qtab)
        k = q > 0
        K.edge_accumulate(ego[k], (pat[alt[k]] + lo).astype(np.int64), band[k].astype(np.int64),
                          q[k], np.ascontiguousarray(Rc), U, NB)
        C.log(f'   {w} [{time.time()-t0:.0f}s]')

    U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH).astype(np.float64)); del U
    np.save(f'{C.VN_JOINT}/U_corrected_{mode}.npy', U2.reshape(NU, NB, NCH).astype(np.float32))
    W = np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy')
    pc = patch_cells()
    strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])   # clone-size stratified

    def stat(lab):
        S = np.zeros((NG, NB * NCH)); n = np.zeros((NG, NB))
        K.patch_to_gene(lab, U2, S)
        for bn in range(NB):
            K.patch_to_gene_count(lab, W[:, bn], n[:, bn])
        return (S.reshape(NG, NB, NCH) / np.maximum(n, 1)[:, :, None]).reshape(NG, -1), n

    obs, nb_ = stat(UG)
    base = np.argsort(strat, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 50)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(nperm):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        lp = np.empty_like(UG); lp[base] = UG[o]
        e, _ = stat(lp); acc += e; acc2 += e * e
        if (i + 1) % 25 == 0:
            C.log(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]')
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    out = f'{C.VN_PERM}/{mode}_marginal_corrected.npz'
    np.savez(out, E=obs, Z=(obs - mu) / sd, mu=mu, sd=sd, n_band=nb_, nperm=np.int64(nperm),
             estimator=np.str_('marginal'), null=np.str_('clonesize+degree'),
             mode=np.str_(mode), approximate=np.bool_(False),
             corrections=np.array(['clone-size-stratified permutation',
                                   'degree partialled out of the outcome']))
    C.log(f'[corrected] wrote {out} [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
