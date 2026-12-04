"""vNext -- is the PIPELINE biased toward calling fitness-affecting genes?

This is a question about the estimator, not about biology, so it is answered by deleting the
biology.  The real graph, real clone structure and real per-gene patch-size distributions are kept
exactly; only the recipient outcome is replaced by something with NO gene-specific spatial signal
whatsoever.  Any residual association between the resulting |z| and gene fitness is then 100%
pipeline artefact.

THREE SYNTHETIC OUTCOMES, each isolating one candidate mechanism:

  noise     R_i ~ N(0, s^2), iid.  No signal, no spatial structure at all.
            Tests whether CLONE STRUCTURE ALONE biases z -- e.g. because a growth-defective gene's
            small clones are replaced, under permutation, by average-size clones drawn from its
            tiles, so observed and null statistics are computed over different patch-size
            distributions.

  density   R_i = standardised local degree + noise.  No gene-specific effect, but the outcome is
            driven by exactly the quantity that a growth defect changes.  Tests whether the
            pipeline CONVERTS density structure into gene-specific calls.  This is the realistic
            confound: the marginal estimator carries no degree control at all, and density explains
            ~500x more residual variance than gene composition.

  clonesize R_i = standardised size of the recipient's OWN clone + noise.  Tests the same thing one
            step closer to fitness.

If |z| correlates with gene fitness under `noise`, the bias is structural.  If it appears only
under `density`/`clonesize`, the bias runs through the uncontrolled density channel and is fixable
by conditioning.  If it appears under none, the pipeline is unbiased and the essentiality
enrichment seen on real data is biology.

usage:  vn_bias.py [mode] [nperm]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J
import vn_kernels as K
import vn_q as Q
from vn_fitness import patch_cells
from scipy.stats import spearmanr, norm

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; NPC = C.NPC
ARMS = ('noise', 'density', 'clonesize')


def synth(arm, well, ncell, gtile, rng, pcells_w, pat):
    """A recipient outcome containing no gene-specific spatial effect."""
    Y = rng.standard_normal((ncell, NCH))
    if arm == 'density':
        b = np.load(f'{C.B14}/{well}.npz')
        deg = b['Z'][:ncell, 7].astype(np.float64)          # capped degree, label-free
        Y[:, :NPC] += ((deg - deg.mean()) / (deg.std() or 1.0))[:, None]
    elif arm == 'clonesize':
        sz = pcells_w[pat[:ncell]].astype(np.float64)
        Y[:, :NPC] += ((sz - sz.mean()) / (sz.std() or 1.0))[:, None]
    # block-centre, exactly as the real residual is
    ut, tl = np.unique(gtile, return_inverse=True)
    cnt = np.maximum(np.bincount(tl, minlength=len(ut)), 1).astype(float)
    Y -= (np.stack([np.bincount(tl, weights=Y[:, c], minlength=len(ut))
                    for c in range(NCH)], 1) / cnt[:, None])[tl]
    return Y


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nperm = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    t0 = time.time()
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    NU = len(UG)
    W = np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy')
    pc = patch_cells()
    ref = np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz', allow_pickle=True)
    keep = C.admit(ref['n_band'][:, 0])[1]

    # gene-level fitness, the thing |z| must NOT track when there is no signal
    npatch = np.bincount(UG, minlength=NG).astype(float)
    ncells = np.bincount(UG, weights=pc, minlength=NG)
    fit = np.log1p(ncells)
    meanclone = ncells / np.maximum(npatch, 1)

    qtab = Q.load_q()[0] if mode == 'adaptive' else None
    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    out = {}
    for arm in ARMS:
        rng = np.random.default_rng(C.SEED_SIM + 7)
        U = np.zeros((NU, NB, NCH), np.float32)
        for w in C.wells():
            z = np.load(f'{C.VN_EXP}_{mode}/{w}.npz')
            ncell = int(z['ncell']); gtile = z['tile'].astype(np.int64)
            b = np.load(f'{C.B14}/{w}.npz'); pat = b['pat'].astype(np.int64)
            lo, hi = C.well_slice(w)
            Y = synth(arm, w, ncell, gtile, rng, pc[lo:hi], pat)
            ego, alt, band, bb = Q.edges(w)
            gid = bb['gid'].astype(np.int64); p2 = bb['pat'].astype(np.int64)
            ps = np.bincount(p2, minlength=hi - lo).astype(np.int64)
            q = Q.apply_q(mode, gid[ego], gid[alt], p2[ego], p2[alt], band, ps[p2[alt]], qtab)
            k = q > 0
            K.edge_accumulate(ego[k], (p2[alt[k]] + lo).astype(np.int64),
                              band[k].astype(np.int64), q[k], np.ascontiguousarray(Y), U, NB)
        U2 = np.ascontiguousarray(U.reshape(NU, NB * NCH).astype(np.float64)); del U
        C.log(f'[bias] {arm}: accumulated [{time.time()-t0:.0f}s]')

        def stat(lab):
            S = np.zeros((NG, NB * NCH)); n = np.zeros((NG, NB))
            K.patch_to_gene(lab, U2, S)
            for bn in range(NB):
                K.patch_to_gene_count(lab, W[:, bn], n[:, bn])
            return (S.reshape(NG, NB, NCH) / np.maximum(n, 1)[:, :, None]).reshape(NG, -1)

        res = {}
        base = np.argsort(BLOCK, kind='stable')
        for null in ('block', 'clonesize'):
            st = BLOCK if null == 'block' else BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
            bs = np.argsort(st, kind='stable')
            obs = stat(UG)
            rngp = np.random.default_rng(C.SEED_PERM)
            acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
            for i in range(nperm):
                key = st * (1 << 22) + (rngp.random(NU) * (1 << 22)).astype(np.int64)
                o = np.argsort(key, kind='stable')
                lp = np.empty_like(UG); lp[bs] = UG[o]
                e = stat(lp); acc += e; acc2 += e * e
            mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
            Z = (obs - mu) / sd
            mx = np.abs(Z[:, ph]).max(1)
            zb = float(norm.isf(0.05 / (2 * keep.sum() * Z.shape[1])))
            res[null] = dict(
                spearman_absZ_vs_fitness=float(spearmanr(mx[keep], fit[keep]).statistic),
                spearman_absZ_vs_meanclone=float(spearmanr(mx[keep], meanclone[keep]).statistic),
                lambda_gc=C.genomic_lambda(Z[keep][:, ph].ravel()),
                call_rate=float((np.abs(Z[keep][:, ph]) > zb).mean()),
                genes_called=int((np.abs(Z[np.ix_(keep, ph)]) > zb).any(1).sum()))
            C.log(f"  {arm:<10} null={null:<10} corr(|z|, fitness) "
                  f"{res[null]['spearman_absZ_vs_fitness']:+.4f}   "
                  f"corr(|z|, mean clone) {res[null]['spearman_absZ_vs_meanclone']:+.4f}   "
                  f"lambda {res[null]['lambda_gc']:.3f}   genes called "
                  f"{res[null]['genes_called']}")
        out[arm] = res

    # the real-data reference, for comparison
    Zr = np.nan_to_num(ref['Z']); mxr = np.abs(Zr[:, ph]).max(1)
    out['REAL_DATA_reference'] = dict(
        spearman_absZ_vs_fitness=float(spearmanr(mxr[keep], fit[keep]).statistic),
        spearman_absZ_vs_meanclone=float(spearmanr(mxr[keep], meanclone[keep]).statistic))
    C.log(f"  {'REAL':<10} null=block      corr(|z|, fitness) "
          f"{out['REAL_DATA_reference']['spearman_absZ_vs_fitness']:+.4f}   "
          f"corr(|z|, mean clone) "
          f"{out['REAL_DATA_reference']['spearman_absZ_vs_meanclone']:+.4f}")

    C.jdump(dict(mode=mode, nperm=nperm, arms=out,
                 note=('Synthetic outcomes with NO gene-specific spatial effect, on the REAL '
                       'graph and clone structure. Any correlation between |z| and gene fitness '
                       'is therefore pure pipeline artefact.')),
            f'{C.VN}/pipeline_bias_{mode}.json')
    C.log(f'[bias] wrote {C.VN}/pipeline_bias_{mode}.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
