"""vNext -- cross-dataset replication of gene-level spatial effects.

The sharpest validation available without new experiments: do the genes that show a spatial effect
on Funk show one on PERISCOPE?  Different cell line, different imaging panel, different pixel size,
different library, independently processed.  4,868 genes are testable in both.

TWO COMPARISONS, because the two datasets do NOT share a phenotype basis:

  MAGNITUDE  The 40 phenotype PCs are fitted separately per dataset, so individual channels are not
             comparable.  Per-gene effect SIZE (max |z| over beta_pheno) is.

  DIRECTION  The four GEOMETRY channels are the same physical quantities in both datasets --
             first/second-neighbour distance, percent touching, degree.  So the 12-dimensional
             (3 bands x 4 geometry) z-vector IS directly comparable, and its cosine similarity
             across datasets is a genuine directional replication test.

Both are compared against a gene-label permutation null, so "genes agree" is measured against
"genes agree by chance given the marginal distributions".

usage:  vn_replicate.py
"""
import os, sys, re, json
import numpy as np
from scipy.stats import norm, spearmanr, mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

PS = '/mnt/PERISCOPE/vnext'
NB, NCH, NPC = C.NB, C.NCH, C.NPC
PH = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
GE = np.array([b * NCH + f for b in range(NB) for f in range(NPC, NCH)])


def load(path, names=None):
    z = np.load(path, allow_pickle=True)
    Z = np.nan_to_num(z['Z']); nb = z['n_band']
    g = z['genes'].astype(str) if 'genes' in z.files else np.array(C.genes())
    return g, Z, nb


def testable(g, nb):
    orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', x)) for x in g])
    ntc = np.array([('nontargeting' in x.lower()) for x in g])
    return (nb[:, 0] >= C.MIN_CONTACT_PAIRS) & ~orm & ~ntc


def main():
    out = {}
    gF, ZF, nF = load('/mnt/SPATIAL/vnext/perm/hard_clone_marginal_block.npz')
    tF = testable(gF, nF)
    zbF = float(norm.isf(0.05 / (2 * tF.sum() * ZF.shape[1])))
    calledF = tF & (np.abs(ZF[:, PH]) > zbF).any(1)
    C.log(f'[repl] Funk: {tF.sum()} testable, {calledF.sum()} called')

    rng = np.random.default_rng(C.SEED_EVALFOLD)
    for ds in ('HeLa', 'A549'):
        gP, ZP, nP = load(f'{PS}/perm_{ds}_marginal_block.npz')
        tP = testable(gP, nP)
        idxP = {x: i for i, x in enumerate(gP)}
        shared = np.array([i for i, x in enumerate(gF)
                           if tF[i] and x in idxP and tP[idxP[x]]])
        jP = np.array([idxP[gF[i]] for i in shared])
        C.log(f'[repl] {ds}: {len(shared)} genes testable in BOTH')

        # ---- magnitude ------------------------------------------------------------------
        mF = np.abs(ZF[np.ix_(shared, PH)]).max(1)
        mP = np.abs(ZP[np.ix_(jP, PH)]).max(1)
        rho = spearmanr(mF, mP).statistic
        perm_rho = np.array([spearmanr(mF, mP[rng.permutation(len(mP))]).statistic
                             for _ in range(200)])

        # are Funk-CALLED genes elevated in PERISCOPE?
        isc = calledF[shared]
        u = mannwhitneyu(mP[isc], mP[~isc], alternative='greater')
        # rank-biserial effect size
        n1, n2 = int(isc.sum()), int((~isc).sum())
        rb = 2 * u.statistic / (n1 * n2) - 1

        # ---- direction, on the comparable geometry channels -----------------------------
        vF = ZF[np.ix_(shared, GE)]; vP = ZP[np.ix_(jP, GE)]
        nrmF = np.maximum(np.linalg.norm(vF, axis=1, keepdims=True), 1e-12)
        nrmP = np.maximum(np.linalg.norm(vP, axis=1, keepdims=True), 1e-12)
        cos = np.einsum('ij,ij->i', vF / nrmF, vP / nrmP)
        perm_cos = []
        for _ in range(200):
            q = rng.permutation(len(cos))
            perm_cos.append(float(np.einsum('ij,ij->i', vF / nrmF, (vP / nrmP)[q]).mean()))
        perm_cos = np.array(perm_cos)

        out[ds] = dict(
            n_shared=int(len(shared)), n_funk_called_shared=int(isc.sum()),
            magnitude_spearman=float(rho),
            magnitude_null_mean=float(perm_rho.mean()),
            magnitude_null_sd=float(perm_rho.std()),
            magnitude_z=float((rho - perm_rho.mean()) / max(perm_rho.std(), 1e-12)),
            funk_called_elevated_p=float(u.pvalue),
            funk_called_rank_biserial=float(rb),
            median_maxz_called=float(np.median(mP[isc])),
            median_maxz_not_called=float(np.median(mP[~isc])),
            geometry_cosine_mean=float(cos.mean()),
            geometry_cosine_null_mean=float(perm_cos.mean()),
            geometry_cosine_null_sd=float(perm_cos.std()),
            geometry_cosine_z=float((cos.mean() - perm_cos.mean()) /
                                    max(perm_cos.std(), 1e-12)),
            geometry_cosine_called_mean=float(cos[isc].mean()))
        C.log(f"    magnitude Spearman {rho:+.4f} (null {perm_rho.mean():+.4f}+-{perm_rho.std():.4f}"
              f" -> z {out[ds]['magnitude_z']:+.1f})")
        C.log(f"    Funk-called genes elevated in {ds}: median max|z| "
              f"{np.median(mP[isc]):.3f} vs {np.median(mP[~isc]):.3f}, p={u.pvalue:.2e}, "
              f"rank-biserial {rb:+.3f}")
        C.log(f"    geometry-channel cosine {cos.mean():+.4f} (null {perm_cos.mean():+.4f}"
              f"+-{perm_cos.std():.4f} -> z {out[ds]['geometry_cosine_z']:+.1f}); "
              f"called-only {cos[isc].mean():+.4f}")

    # ---- HeLa vs A549: the within-PERISCOPE positive control -----------------------------
    gH, ZH, nH = load(f'{PS}/perm_HeLa_marginal_block.npz')
    gA, ZA, nA = load(f'{PS}/perm_A549_marginal_block.npz')
    tH, tA = testable(gH, nH), testable(gA, nA)
    ia = {x: i for i, x in enumerate(gA)}
    sh = np.array([i for i, x in enumerate(gH) if tH[i] and x in ia and tA[ia[x]]])
    ja = np.array([ia[gH[i]] for i in sh])
    mH = np.abs(ZH[np.ix_(sh, PH)]).max(1); mA = np.abs(ZA[np.ix_(ja, PH)]).max(1)
    rho2 = spearmanr(mH, mA).statistic
    out['HeLa_vs_A549_positive_control'] = dict(n_shared=int(len(sh)),
                                                magnitude_spearman=float(rho2))
    C.log(f'[repl] within-PERISCOPE control (HeLa vs A549, {len(sh)} genes): '
          f'Spearman {rho2:+.4f}')

    # ---- CONTROL 1: does replication improve with power? ---------------------------------
    pw = np.minimum(nH[sh, 0], nA[ja, 0])
    dec = []
    q = np.quantile(pw, np.linspace(0, 1, 11))
    for k in range(10):
        m = (pw >= q[k]) & (pw <= q[k + 1]) if k == 9 else (pw >= q[k]) & (pw < q[k + 1])
        if m.sum() < 50:
            continue
        dec.append(dict(lo=float(q[k]), hi=float(q[k + 1]), n=int(m.sum()),
                        spearman=float(spearmanr(mH[m], mA[m]).statistic)))
    out['power_stratified_HeLa_vs_A549'] = dec
    C.log('[repl] power-stratified HeLa vs A549 Spearman: '
          + ', '.join(f"{d['spearman']:+.3f}" for d in dec))

    # ---- CONTROL 2: the AUTONOMOUS benchmark on the same two cell lines -------------------
    # This is the control that decides whether low spatial replication means "cell lines differ"
    # or "the spatial estimate is noise".  If the autonomous readout from the SAME cells
    # replicates well and the spatial one does not, cell-line specificity cannot be the reason.
    try:
        cH = np.load('/mnt/PERISCOPE/step19rich/cp_profile_HeLa.npz', allow_pickle=True)
        cA = np.load(f'{PS}/cp_profile_A549.npz', allow_pickle=True)
        aH = cH['genes'].astype(str); aA = cA['genes'].astype(str)
        iaa = {x: i for i, x in enumerate(aA)}
        s2 = np.array([i for i, x in enumerate(aH) if x in iaa])
        j2 = np.array([iaa[aH[i]] for i in s2])
        CH = np.nan_to_num(cH['CP'])[s2]; CA = np.nan_to_num(cA['CP'])[j2]
        kp = (cH['den'][s2] > 0) & (cA['den'][j2] > 0)
        CH, CA = CH[kp] - CH[kp].mean(0), CA[kp] - CA[kp].mean(0)
        nn1 = np.maximum(np.linalg.norm(CH, axis=1), 1e-12)
        nn2 = np.maximum(np.linalg.norm(CA, axis=1), 1e-12)
        acos = np.einsum('ij,ij->i', CH / nn1[:, None], CA / nn2[:, None])
        anull = np.array([float(np.einsum('ij,ij->i', CH / nn1[:, None],
                                          (CA / nn2[:, None])[rng.permutation(len(acos))]).mean())
                          for _ in range(100)])
        out['autonomous_benchmark_HeLa_vs_A549'] = dict(
            n_shared=int(kp.sum()),
            magnitude_spearman=float(spearmanr(nn1, nn2).statistic),
            direction_cosine_mean=float(acos.mean()),
            direction_cosine_z=float((acos.mean() - anull.mean()) / max(anull.std(), 1e-12)))
        C.log(f"[repl] AUTONOMOUS benchmark, same two cell lines: magnitude Spearman "
              f"{out['autonomous_benchmark_HeLa_vs_A549']['magnitude_spearman']:+.4f}, "
              f"direction z {out['autonomous_benchmark_HeLa_vs_A549']['direction_cosine_z']:+.1f}"
              f"  -- against SPATIAL magnitude {rho2:+.4f}")
    except FileNotFoundError as e:
        C.log(f'[repl] autonomous benchmark skipped: {e}')

    C.jdump(dict(results=out, nperm=200,
                 note=('Magnitude compares per-gene max|z| over beta_pheno; the 40 PCs are fitted '
                       'separately per dataset so individual channels are not comparable. '
                       'Direction uses the four GEOMETRY channels, which are the same physical '
                       'quantities in both datasets. The autonomous benchmark is the control '
                       'that decides whether low spatial replication means cell lines differ or '
                       'the spatial estimate is noise.')),
            '/mnt/SPATIAL/vnext/replication.json')
    C.log('[repl] wrote /mnt/SPATIAL/vnext/replication.json')


if __name__ == '__main__':
    main()
