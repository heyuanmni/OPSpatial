"""vNext [4] -- randomization inference.

DESIGN-BASED, exactly as the baseline: coordinates, the graph, clone-patch membership, the pair
weights q, the recipient residuals and every covariate are FROZEN, and only the donor
patch -> gene labels are permuted, as whole units, within design blocks.  Nothing about the
outcome moves.  Two nulls:

    block        permute within tile                          (seed 21100)
    stratified   permute within tile x gene cell-count quartile (seed 21200)

New seeds, disjoint from the baseline's 19000/20000/20100, so a vNext draw can never be confused
with or overwrite a baseline artefact.

TWO ESTIMATORS ARE TESTED, under the SAME null:

  marginal   beta[g,b] = sum_{patches of g} U[p,b] / n[g,b]
             the cross-fitted analogue of the baseline's neighbour mean -- EXACT under permutation,
             because a draw is only a re-aggregation of per-patch sufficient statistics.

  joint      tau = A^{-1} [s(pi); NtR]  with s(pi) the re-aggregated score
             APPROXIMATE: the information matrix A = G + penalties is frozen at its observed
             value while only the score is recomputed.  This is a score test studentised by an
             observed information, NOT the permutation distribution of the refitted estimator.
             It is labelled approximate everywhere it is reported, and `validate` compares it
             against genuine full refits (which re-accumulate G under the permuted labels).

usage:  vn_perm.py run      [mode] [estimator] [null] [nperm] [tag]
        vn_perm.py validate [mode] [nfull]
"""
import os, sys, time
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J
import vn_kernels as K
from vn_fitness import patch_cells

NG = len(C.genes()); P = J.P; NCH = C.NCH; NB = C.NB


def strata(null):
    """Permutation strata: the tile, optionally crossed with a fitness bin.

    'clonesize' is NATIVE fitness conditioning and is the preferred null.  A patch is exchanged
    only with a patch of the same PHYSICAL FOOTPRINT in the same tile, so the donor's clone size --
    and therefore its contribution to local density and crowding -- is held fixed by construction.
    The contrast becomes "given a donor clone of this size, here, does its IDENTITY matter", which
    is the question the project actually wants to ask.

    This is better than gene-level fitness regression, which removes any gene-level covariance
    with fitness including real biology: proteasome or ribosome loss can genuinely produce a
    spatial phenotype, and regressing on fitness would delete it along with the confound.  It is
    also finer than stratifying on the gene's total cell count (`stratified`), because the
    confound acts through the individual clone's footprint, not the gene's library-wide abundance.
    """
    I = C.idx()
    BLOCK = I['BLOCK'].astype(np.int64); UG = I['UG'].astype(np.int64)
    if null == 'block':
        return BLOCK
    if null == 'clonesize':
        pc = patch_cells()
        b = np.digitize(pc, [2, 3, 5, 9, 17])          # 1 | 2 | 3-4 | 5-8 | 9-16 | 17+
        return BLOCK * 6 + b
    cells = np.bincount(UG, minlength=NG).astype(float)      # patches per gene as the fitness proxy
    ok = cells > 0
    q = np.zeros(NG, np.int64)
    q[ok] = np.digitize(np.log1p(cells[ok]), np.quantile(np.log1p(cells[ok]), [.25, .5, .75]))
    return BLOCK * 4 + q[UG]


def permuter(strat, seed):
    base = np.argsort(strat, kind='stable')
    rng = np.random.default_rng(seed)
    n = len(strat)

    def draw(lab):
        key = strat * (1 << 22) + (rng.random(n) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        out = np.empty_like(lab); out[base] = lab[o]
        return out
    return draw


def aggregate(lab, U2, nunit):
    """(NG, NB*NCH) score and (NG, NB) pair counts for a labelling."""
    S = np.zeros((NG, U2.shape[1]))
    K.patch_to_gene(lab, U2, S)
    return S


def run(mode, estimator, null, nperm, tag='', alpha_r=1e-2, alpha_b=1e-2):
    t0 = time.time()
    Suf = np.load(J.suff_path(mode, tag), allow_pickle=True)
    U = np.load(J.upath(mode, tag), mmap_mode='r')
    NU = U.shape[0]
    U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH))
    C.log(f'[perm] U {U.shape} -> {U2.shape} in memory [{time.time()-t0:.0f}s]')

    I = C.idx(); UG = I['UG'].astype(np.int64)
    nEdge = Suf['nEdge'].reshape(NG, NB)

    # per-patch weighted donor counts, so n[g,b] can be re-aggregated under permutation too
    W = np.zeros((NU, NB))
    # recovered from nEdge consistency: accumulate from U is not possible, so recompute counts
    # by aggregating the same edge weights the accumulation used.
    cnt_path = f'{C.VN_JOINT}/pcnt_{mode}.npy'
    if os.path.exists(cnt_path):
        W = np.load(cnt_path)
    else:
        import vn_q as Q
        qtab = Q.load_q()[0] if mode == 'adaptive' else None
        for well in C.wells():
            ego, alt, band, b = Q.edges(well)
            gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
            lo, hi = C.well_slice(well)
            ps = np.bincount(pat, minlength=hi - lo).astype(np.int64)
            q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band, ps[pat[alt]], qtab)
            k = q > 0
            gp = (pat[alt[k]] + lo).astype(np.int64)
            for bb in range(NB):
                m = band[k] == bb
                W[:, bb] += np.bincount(gp[m], weights=q[k][m], minlength=NU)
        np.save(cnt_path, W)
    C.log(f'[perm] patch donor counts ready [{time.time()-t0:.0f}s]')

    # frozen information matrix for the joint score statistic
    cho = None
    if estimator == 'joint':
        _, _, meta = J.solve(mode, alpha_r, alpha_b, tag, S=Suf)
        G, Gdn, Gnn = Suf['G'], Suf['Gdn'], Suf['Gnn']
        A = np.zeros((P + J.ND, P + J.ND))
        A[:P, :P] = G; A[:P, P:] = Gdn; A[P:, :P] = Gdn.T; A[P:, P:] = Gnn
        A[np.arange(P), np.arange(P)] += meta['lam_ridge']
        L = J.range_penalty_block(NB) * meta['lam_range']
        for b1 in range(NB):
            for b2 in range(NB):
                if L[b1, b2]:
                    idx = np.arange(NG) * NB
                    A[idx + b1, idx + b2] += L[b1, b2]
        A[P:, P:] += 1e-9 * np.eye(J.ND)
        cho = sla.cho_factor(A, lower=True, check_finite=False)
        del A
        C.log(f'[perm] frozen information matrix factored [{time.time()-t0:.0f}s]')
    NtR = Suf['NtR']

    def stat(lab):
        S = aggregate(lab, U2, NU)                    # (NG, NB*NCH)
        if estimator == 'marginal':
            n = np.zeros((NG, NB))
            for bb in range(NB):
                K.patch_to_gene_count(lab, W[:, bb], n[:, bb])
            return (S.reshape(NG, NB, NCH) / np.maximum(n, 1)[:, :, None]).reshape(NG, -1)
        rhs = np.vstack([S.reshape(NG * NB, NCH), NtR])
        sol = sla.cho_solve(cho, rhs, check_finite=False)
        return sol[:P].reshape(NG, NB * NCH)

    obs = stat(UG)
    C.log(f'[perm] observed statistic {obs.shape} [{time.time()-t0:.0f}s]')

    strat = strata(null)
    seed = {'block': C.SEED_PERM, 'stratified': C.SEED_PERM_STRAT,
            'clonesize': C.SEED_PERM_STRAT + 50}[null]
    draw = permuter(strat, seed)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(nperm):
        Ep = stat(draw(UG))
        acc += Ep; acc2 += Ep * Ep
        if (i + 1) % 5 == 0:
            C.log(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]')
    mu = acc / nperm
    sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    Z = (obs - mu) / sd
    # Monte-Carlo uncertainty on each z from a finite number of draws
    mc_se = np.sqrt((1.0 + Z ** 2 / 2.0) / nperm)

    out = f'{C.VN_PERM}/{mode}_{estimator}_{null}{tag}.npz'
    os.makedirs(C.VN_PERM, exist_ok=True)
    np.savez(out, E=obs, Z=Z, mu=mu, sd=sd, mc_se=mc_se, nperm=np.int64(nperm),
             n_band=nEdge, estimator=np.str_(estimator), null=np.str_(null),
             mode=np.str_(mode), approximate=np.bool_(estimator == 'joint'),
             alpha_ridge=np.float64(alpha_r), alpha_range=np.float64(alpha_b))
    C.log(f'[perm] wrote {out}  [{time.time()-t0:.0f}s]')
    return out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run':
        mode = sys.argv[2]; est = sys.argv[3]; null = sys.argv[4]
        nperm = int(sys.argv[5]); tag = sys.argv[6] if len(sys.argv) > 6 else ''
        ar = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-2
        ab = float(sys.argv[8]) if len(sys.argv) > 8 else 1e-2
        run(mode, est, null, nperm, tag, ar, ab)
