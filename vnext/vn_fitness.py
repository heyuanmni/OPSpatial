"""vNext -- fitness-conditioned spatial effects.

THE PROBLEM.  The annotation test (section 11c.3) found the spatial calls enriched 10x for the
PROTEASOME -- a negative control -- and 2x for the ribosome, with ZERO secreted, ECM or
growth-factor genes.  Those are the most growth-defective genes in the library.  The
fitness-stratified null helps (geometry lambda_OR 2.59 -> 2.11) but clearly does not remove the
confound: it matches only on a coarse quartile of total cell count.

WHY NOT JUST ADD A FITNESS COVARIATE TO THE MODEL.  The obvious fix -- regress the recipient's
residual on the fitness-weighted exposure sum_j q_ij K_b fit(gene(j)) -- BREAKS THE PERMUTATION
TEST, because that covariate depends on donor gene labels and therefore changes under permutation.
Freezing it at its observed value would make the inference approximate, which is the same
compromise already criticised in section 9.

THE EXACT ALTERNATIVE.  Adjust at the GENE level, recomputing the fitness covariates from each
labelling's own assigned patches:

    for a labelling L:  E(L)  = per-gene spatial statistic
                        F(L)  = per-gene fitness covariates, from the patches L assigns
                        R(L)  = residual of E(L) on F(L), across genes

and z-score R(observed) against R(permuted).  Under permutation a gene receives a random set of
patches and its fitness covariates move with them, so the adjustment is applied identically to
observed and null draws.  The test stays EXACT.

The estimand becomes: the spatial effect of gene g BEYOND what its clone abundance, clone size and
coverage predict.

usage:  vn_fitness.py [mode] [nperm]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J
import vn_kernels as K

NG = len(C.genes()); NB = C.NB; NCH = C.NCH


def patch_cells():
    """Cells per global patch -- the raw material for every fitness covariate."""
    cache = f'{C.VN}/patch_cells.npy'
    if os.path.exists(cache):
        return np.load(cache)
    I = C.idx()
    out = np.zeros(len(I['UG']))
    for i, w in enumerate(I['wells']):
        lo, hi = int(I['off'][i]), int(I['off'][i + 1])
        pat = np.load(f'{C.B14}/{w}.npz')['pat'].astype(np.int64)
        out[lo:hi] = np.bincount(pat, minlength=hi - lo)
    np.save(cache, out)
    return out


def gene_fitness(lab, pcells, W):
    """Per-gene fitness covariates under labelling `lab`, recomputed from ITS assigned patches."""
    npatch = np.bincount(lab, minlength=NG).astype(float)
    ncell = np.bincount(lab, weights=pcells, minlength=NG)
    cov = np.zeros(NG)
    K.patch_to_gene_count(lab, W[:, 0], cov)
    mean_clone = ncell / np.maximum(npatch, 1)
    return np.column_stack([np.log1p(ncell), np.log1p(npatch), mean_clone,
                            np.log1p(cov), np.sqrt(np.maximum(mean_clone, 0))])


def adjust(E, F, keep, ridge=1e-8):
    """Residualise every column of E on F, across the genes in `keep`."""
    D = np.column_stack([np.ones(len(F)), F])
    G = D[keep].T @ D[keep]
    G[np.diag_indices_from(G)] += ridge * max(np.trace(G) / len(G), 1e-12)
    B = np.linalg.solve(G, D[keep].T @ E[keep])
    return E - D @ B


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nperm = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    t0 = time.time()

    U = np.load(J.upath(mode, ''), mmap_mode='r')
    NU = U.shape[0]
    U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH))
    W = np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy')
    pcells = patch_cells()
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    C.log(f'[fit] statistics loaded, {NU:,} patches [{time.time()-t0:.0f}s]')

    ref = np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz', allow_pickle=True)
    keep = C.admit(ref['n_band'][:, 0])[1]                 # the `real` testable set

    def stat(lab):
        S = np.zeros((NG, NB * NCH)); n = np.zeros((NG, NB))
        K.patch_to_gene(lab, U2, S)
        for b in range(NB):
            K.patch_to_gene_count(lab, W[:, b], n[:, b])
        E = (S.reshape(NG, NB, NCH) / np.maximum(n, 1)[:, :, None]).reshape(NG, -1)
        return adjust(E, gene_fitness(lab, pcells, W), keep), n

    obs, nb_ = stat(UG)
    C.log(f'[fit] observed fitness-adjusted statistic [{time.time()-t0:.0f}s]')

    base = np.argsort(BLOCK, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(nperm):
        key = BLOCK * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        lp = np.empty_like(UG); lp[base] = UG[o]
        e, _ = stat(lp)
        acc += e; acc2 += e * e
        if (i + 1) % 20 == 0:
            C.log(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]')
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    out = f'{C.VN_PERM}/{mode}_marginal_block_fitadj.npz'
    np.savez(out, E=obs, Z=(obs - mu) / sd, mu=mu, sd=sd, n_band=nb_,
             nperm=np.int64(nperm), estimator=np.str_('marginal'), null=np.str_('block'),
             mode=np.str_(mode), approximate=np.bool_(False),
             fitness_adjusted=np.bool_(True))
    C.log(f'[fit] wrote {out} [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
