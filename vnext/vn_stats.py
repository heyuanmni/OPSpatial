"""vNext -- calibration, multiplicity and call tables for any vNext permutation output.

THE YARDSTICK is unchanged from the baseline and that is deliberate: the olfactory-receptor
controls (^OR\\d+[A-Z]\\d*$) cut, produce a real double-strand break, and hit nothing expressed.
Against a permutation baseline that is itself a cutting population they should be null, so the
genomic-control lambda over the OR rows should sit at 1.0.  `nontargeting` SHOULD read large --
NTC guides do not cut, so they genuinely differ from a cutting baseline; it is a positive control,
not drift.

Reported per channel block, so the phenotype and geometry channels are never averaged together
(the baseline's geometry channels are the ones that fail to calibrate).

usage:  vn_stats.py <perm_npz> [outdir]
"""
import os, sys, json
import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; NPC = C.NPC


def blocks():
    """Column index sets over the (NB*NCH) statistic, band-major: index = b*NCH + ch."""
    out = {}
    out['beta_pheno'] = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    out['beta_geom']  = np.array([b * NCH + f for b in range(NB) for f in range(NPC, NCH)])
    for b in range(NB):
        out[f'beta_pheno_band{b}'] = np.array([b * NCH + f for f in range(NPC)])
    return out


def analyse(path, outdir=None):
    z = np.load(path, allow_pickle=True)
    Z = np.nan_to_num(z['Z']); n_band = z['n_band']
    approx = bool(z['approximate']) if 'approximate' in z.files else False
    est = str(z['estimator']); null = str(z['null']); mode = str(z['mode'])
    nperm = int(z['nperm'])

    admitted, real = C.admit(n_band[:, 0])
    orm = C.or_control_mask() & admitted
    nti = C.ntc_index()
    B = blocks()

    ncols = Z.shape[1]
    ntests = int(real.sum()) * ncols
    zb = float(norm.isf(0.05 / (2 * ntests)))

    rows = []
    for name, cols in B.items():
        zr = Z[np.ix_(real, cols)]
        zo = Z[np.ix_(orm, cols)]
        calls = int((np.abs(zr) > zb).sum())
        genes = int((np.abs(zr) > zb).any(1).sum())
        orcalls = int((np.abs(zo) > zb).sum())
        orgenes = int((np.abs(zo) > zb).any(1).sum())
        per = calls / max(real.sum(), 1); orper = orcalls / max(orm.sum(), 1)
        rows.append(dict(
            block=name, k=len(cols),
            lambda_real=C.genomic_lambda(zr), lambda_OR=C.genomic_lambda(zo),
            ntc_max_absZ=float(np.abs(Z[nti, cols]).max()) if nti >= 0 else float('nan'),
            calls=calls, genes=genes, OR_calls=orcalls, OR_genes=orgenes,
            per_gene=float(per), OR_per_gene=float(orper),
            implied_FDP=float(orper / per) if per > 0 else 0.0))

    # Guard forced by vn_validate.py: against genuine full refits the frozen-information
    # approximation reproduces the PHENOTYPE null almost exactly (null-SD ratio 1.003, z
    # correlation 0.983) but NOT the geometry null (ratio 1.416, z correlation 0.463, and it
    # drives lambda from 1.29 to 2.01).  Joint geometry channels are therefore not to be read as
    # calibrated, and say so in the output rather than relying on a footnote.
    unreliable = ['beta_geom'] if approx else []
    for r in rows:
        if r['block'] in unreliable:
            r['inference_warning'] = ('approximate inference is NOT validated for geometry '
                                      'channels (z corr 0.46 vs full refits); do not read this '
                                      'lambda as calibrated')

    meta = dict(path=os.path.basename(path), estimator=est, null=null, clone_mode=mode,
                nperm=nperm, approximate_inference=approx,
                n_testable_genes=int(real.sum()), n_OR_controls=int(orm.sum()),
                n_tests=ntests, bonferroni_z=zb,
                causal_grade='design-calibrated spatial response',
                blocks=rows)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        C.jdump(meta, f'{outdir}/{os.path.basename(path)[:-4]}_calib.json')
    return meta


def show(meta):
    a = ' [APPROXIMATE INFERENCE]' if meta['approximate_inference'] else ''
    print(f"\n=== {meta['path']} ===")
    print(f"  estimator={meta['estimator']}  null={meta['null']}  clone={meta['clone_mode']}  "
          f"nperm={meta['nperm']}{a}")
    print(f"  testable genes {meta['n_testable_genes']}  OR controls {meta['n_OR_controls']}  "
          f"Bonferroni |z| > {meta['bonferroni_z']:.4f}")
    print(f"  {'block':<20} {'k':>5} {'lam_real':>9} {'lam_OR':>8} {'NTC|z|':>8} "
          f"{'calls':>7} {'genes':>6} {'ORcall':>7} {'FDP':>7}")
    for r in meta['blocks']:
        warn = '  <-- approx inference NOT validated here' if 'inference_warning' in r else ''
        print(f"  {r['block']:<20} {r['k']:>5} {r['lambda_real']:>9.3f} {r['lambda_OR']:>8.3f} "
              f"{r['ntc_max_absZ']:>8.2f} {r['calls']:>7} {r['genes']:>6} {r['OR_calls']:>7} "
              f"{r['implied_FDP']:>7.3f}{warn}")


if __name__ == '__main__':
    m = analyse(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else C.VN_PERM)
    show(m)
