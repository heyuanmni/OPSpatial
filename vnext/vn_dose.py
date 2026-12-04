"""vNext -- dose-response: does the neighbourhood effect scale with donor exposure?

If the exposure model is right, a recipient touched by TWO cells of gene g should shift about twice
as far along g's effect direction as one touched by ONE.  A flat or non-monotone profile would say
the signal is not really dose-driven, which would undercut the whole exposure-mapping framing
regardless of how well the permutation test calibrates.

AVOIDING THE OBVIOUS CIRCULARITY.  The effect direction tau_g must not be fitted on the cells whose
projection is being measured, or dose-response appears by construction.  Here tau_g is estimated on
the TRAINING PLATES and the projection is measured on HELD-OUT PLATES, binned by dose.  The
direction is therefore out-of-sample in exactly the way that matters.

usage:  vn_dose.py [mode] [max_dose]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_joint as J
from scipy.stats import norm

NB, NCH, NPC = C.NB, C.NCH, C.NPC
NG = len(C.genes())


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    maxd = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    t0 = time.time()

    # tau_g direction from the TRAINING plates only
    Str = np.load(J.suff_path(mode, '_train'), allow_pickle=True)
    n_tr = Str['nEdge'].reshape(NG, NB)
    tau = (Str['XtR'].reshape(NG, NB, NCH) / np.maximum(n_tr, 1)[:, :, None])
    d_tr = tau[:, 0, :NPC]                                  # contact band, phenotype channels
    nrm = np.linalg.norm(d_tr, axis=1)
    d_tr = d_tr / np.maximum(nrm, 1e-12)[:, None]

    # which genes are worth testing: called on the full data, and well covered in training
    pf = np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz', allow_pickle=True)
    Z = np.nan_to_num(pf['Z']); nb = pf['n_band']
    adm, real = C.admit(nb[:, 0])
    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
    called = real & (np.abs(Z[:, ph]) > zb).any(1) & (n_tr[:, 0] >= 50)
    C.log(f'[dose] {called.sum()} called genes with >=50 training contact pairs')

    qtab = Q.load_q()[0] if mode == 'adaptive' else None
    # accumulate, on HELD-OUT plates only, the projection of each recipient's residual on the
    # training-fitted direction of each gene it is exposed to, stratified by dose
    # A raw dose-response is CONFOUNDED: higher dose to gene g also means higher total degree,
    # and degree drives the residual (it explains ~500x more held-out variance than gene
    # composition).  The control must hold dose and degree fixed while destroying only the
    # gene-specific direction, so the same recipient-gene-dose triples are re-projected onto a
    # PERMUTED gene's direction.  The gene-specific effect is the excess over that null.
    num = np.zeros(maxd + 1); den = np.zeros(maxd + 1)
    numc = np.zeros(maxd + 1); denc = np.zeros(maxd + 1)      # direction-permuted null
    dperm = d_tr[np.random.default_rng(C.SEED_PERM).permutation(NG)]
    for w in C.wells():
        if C.is_train_well(w):
            continue
        z = np.load(f'{C.VN_EXP}_{mode}/{w}.npz')
        ip, ind, dat = z['indptr'], z['indices'], z['data']
        rz = C.load_resid(w, require_crossfit=False, root=C.VN_RESID)
        R = rz['R'].astype(np.float64)[:, :NPC]
        rows = np.repeat(np.arange(int(z['ncell'])), np.diff(ip))
        band = ind % NB; gene = ind // NB
        m = band == 0                                        # contact band only
        r, g, d = rows[m], gene[m], dat[m].astype(np.float64)
        proj = np.einsum('ij,ij->i', R[r], d_tr[g])          # residual projected on tau_g
        projn = np.einsum('ij,ij->i', R[r], dperm[g])        # same triples, permuted direction
        dose = np.clip(np.round(d).astype(int), 0, maxd)
        iscall = called[g]
        for k in range(1, maxd + 1):
            s = (dose == k) & iscall
            num[k] += proj[s].sum(); den[k] += s.sum()
            numc[k] += projn[s].sum(); denc[k] += s.sum()
        C.log(f'   {w} [{time.time()-t0:.0f}s]')

    mean = num / np.maximum(den, 1)
    meanc = numc / np.maximum(denc, 1)
    rows_out = [dict(dose=k, n=int(den[k]), mean_proj=float(mean[k]),
                     mean_proj_dirperm_null=float(meanc[k]),
                     excess=float(mean[k] - meanc[k]))
                for k in range(1, maxd + 1) if den[k] > 0]
    # slope through the origin, weighted by count
    ks = np.array([r['dose'] for r in rows_out], float)
    ys = np.array([r['excess'] for r in rows_out])           # the gene-specific component
    ws = np.array([r['n'] for r in rows_out], float)
    slope = float((ws * ks * ys).sum() / max((ws * ks * ks).sum(), 1e-12))
    monotone = bool(np.all(np.diff(ys) >= -1e-9))

    C.log('')
    C.log('  dose          n   proj on tau_g   dir-permuted null   EXCESS (gene-specific)')
    for r in rows_out:
        C.log(f"  {r['dose']:>4}  {r['n']:>9,}   {r['mean_proj']:>+13.5f}   "
              f"{r['mean_proj_dirperm_null']:>+17.5f}   {r['excess']:>+21.5f}")
    C.log(f'  slope through origin {slope:+.5f}   monotone increasing: {monotone}')
    C.jdump(dict(mode=mode, rows=rows_out, slope_through_origin=slope, monotone=monotone,
                 note=('tau_g estimated on TRAINING plates, projection measured on HELD-OUT '
                       'plates, so the direction is out-of-sample. The null re-projects the SAME '
                       'recipient-gene-dose triples onto a PERMUTED gene direction, holding dose '
                       'and degree fixed; the gene-specific effect is the excess over it.')),
            f'{C.VN}/dose_response_{mode}.json')
    C.log(f'[dose] wrote {C.VN}/dose_response_{mode}.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
