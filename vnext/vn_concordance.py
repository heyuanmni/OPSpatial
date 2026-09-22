"""vNext -- guide-level concordance.

Donor effects are estimated at GENE level for the primary analysis.  Where a gene has several
guides, those guides are independent reagents targeting the same gene, so agreement between them
is a reagent-independent check that the effect is real biology rather than a guide-specific
artefact (off-target, differential cutting efficiency, or a clone that happens to be large).

Estimates tau at GUIDE level from the same per-patch sufficient statistics, then asks: for genes
called at gene level, do their guides agree more than guides paired at random?

usage:  vn_concordance.py [mode] [tag]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J
import vn_kernels as K

NB = C.NB; NCH = C.NCH; NPC = C.NPC


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    tag = sys.argv[2] if len(sys.argv) > 2 else ''
    t0 = time.time()
    I = C.idx()
    UG = I['UG'].astype(np.int64); UGD = I['UGD'].astype(np.int64)
    NGENE = len(C.genes()); NGUIDE = len(C.guides())

    U = np.load(J.upath(mode, tag), mmap_mode='r')
    NU = U.shape[0]
    U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH))
    W = np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy')
    C.log(f'[conc] statistics loaded [{time.time()-t0:.0f}s]')

    def agg(lab, n):
        S = np.zeros((n, NB * NCH)); cnt = np.zeros((n, NB))
        K.patch_to_gene(lab, U2, S)
        for b in range(NB):
            K.patch_to_gene_count(lab, W[:, b], cnt[:, b])
        return (S.reshape(n, NB, NCH) / np.maximum(cnt, 1)[:, :, None]), cnt

    Tg, ng = agg(UG, NGENE)
    Td, nd = agg(UGD, NGUIDE)
    C.log(f'[conc] gene- and guide-level estimates done [{time.time()-t0:.0f}s]')

    # contact-band phenotype vector per guide, admitted guides only
    V = Td[:, 0, :NPC]
    ok = nd[:, 0] >= C.MIN_CONTACT_PAIRS
    g_of = np.full(NGUIDE, -1, np.int64)
    g_of[UGD] = UG                                     # guide -> gene
    # Centre across admitted guides before comparing directions.  Every guide's contact-band
    # vector shares a large common component (the overall neighbourhood mean), which drives every
    # cosine to ~0.9 and hides the reagent-specific signal.  Concordance must be measured on the
    # DEVIATION from that common direction.
    V = V - V[ok].mean(0)
    Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    # which genes were called at gene level, under the primary permutation run?
    perm = f'{C.VN_PERM}/{mode}_marginal_block{tag}.npz'
    called = None
    if os.path.exists(perm):
        z = np.load(perm, allow_pickle=True)
        Z = np.nan_to_num(z['Z']); nb = z['n_band']
        adm, real = C.admit(nb[:, 0])
        from scipy.stats import norm
        ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
        zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
        called = real & (np.abs(Z[:, ph]) > zb).any(1)

    rng = np.random.default_rng(C.SEED_SHORTCUT)
    rows = []
    for name, sel in [('all_admitted_genes', np.ones(NGENE, bool))] + \
                     ([('called_genes', called)] if called is not None else []):
        within = []; pairs = 0
        for g in np.flatnonzero(sel):
            gi = np.flatnonzero(ok & (g_of == g))
            if len(gi) < 2:
                continue
            M = Vn[gi]
            Csim = M @ M.T
            iu = np.triu_indices(len(gi), 1)
            within.append(Csim[iu]); pairs += len(iu[0])
        if not within:
            continue
        within = np.concatenate(within)
        # matched random baseline: guide pairs from DIFFERENT genes, same count
        idx = np.flatnonzero(ok)
        a = rng.choice(idx, size=len(within) * 2); b = rng.choice(idx, size=len(within) * 2)
        keep = (g_of[a] != g_of[b]) & (a != b)
        a, b = a[keep][:len(within)], b[keep][:len(within)]
        between = np.einsum('ij,ij->i', Vn[a], Vn[b])
        rows.append(dict(set=name, n_guide_pairs=int(len(within)),
                         mean_within_gene_cosine=float(within.mean()),
                         mean_between_gene_cosine=float(between.mean()),
                         median_within=float(np.median(within)),
                         median_between=float(np.median(between)),
                         frac_within_positive=float((within > 0).mean()),
                         frac_between_positive=float((between > 0).mean())))
        C.log(f"  {name:<20} {len(within):7d} guide pairs   within-gene cos "
              f"{within.mean():+.4f}   between-gene {between.mean():+.4f}")

    C.jdump(dict(mode=mode, tag=tag, n_guides_admitted=int(ok.sum()), rows=rows,
                 note=('Guides of the same gene are independent reagents. Agreement above the '
                       'between-gene baseline is a reagent-independent check that a called '
                       'effect is gene biology rather than a guide-specific artefact.')),
            f'{C.VN_JOINT}/guide_concordance_{mode}{tag}.json')
    C.log(f'[conc] done [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
