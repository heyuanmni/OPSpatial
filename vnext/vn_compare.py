"""vNext -- the required-comparison grid, collected into one machine-readable table.

Every arm is scored the same way: genomic-control lambda against the OR cutting controls, calls at
the Bonferroni threshold, control calls, and the band decay that constitutes the signed
specification test.

usage:  vn_compare.py [outdir]
"""
import os, sys, glob, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_stats as S

LABEL = {
    'hard_clone_marginal_block':          'cross-fitted marginal, hard clone, block null',
    'hard_clone_marginal_stratified':     'cross-fitted marginal, hard clone, fitness-stratified',
    'hard_clone_joint_block':             'JOINT, hard clone [approx inference]',
    'adaptive_marginal_block_adaptive':   'cross-fitted marginal, ADAPTIVE q',
    'adaptive_joint_block_adaptive':      'JOINT, ADAPTIVE q [approx inference]',
    'known_lineage_marginal_block_lineage':   'cross-fitted marginal, KNOWN LINEAGE (patch only)',
    'known_lineage_joint_block_lineage':      'JOINT, known lineage [approx inference]',
    'hard_clone_marginal_block_noresid':  'marginal, NO autonomous residualisation',
    'hard_clone_joint_block_noresid':     'JOINT, NO autonomous residualisation [approx]',
    'hard_clone_marginal_block_insample': 'marginal, IN-SAMPLE residualisation',
    'hard_clone_joint_block_insample':    'JOINT, in-sample residualisation [approx]',
    'hard_clone_marginal_block_condpheno':'marginal, GEOMETRY-CONDITIONED phenotype',
    'hard_clone_joint_block_condpheno':   'JOINT, geometry-conditioned phenotype [approx]',
}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else C.VN_EVAL
    rows = []
    for p in sorted(glob.glob(f'{C.VN_PERM}/*.npz')):
        name = os.path.basename(p)[:-4]
        try:
            m = S.analyse(p)
        except Exception as e:
            C.log(f'   (skip {name}: {e})'); continue
        bp = next(r for r in m['blocks'] if r['block'] == 'beta_pheno')
        bg = next(r for r in m['blocks'] if r['block'] == 'beta_geom')
        bands = [next(r for r in m['blocks'] if r['block'] == f'beta_pheno_band{b}')['genes']
                 for b in range(C.NB)]
        rows.append(dict(
            arm=name, label=LABEL.get(name, name),
            estimator=m['estimator'], null=m['null'], clone=m['clone_mode'],
            approximate=m['approximate_inference'],
            lambda_OR_pheno=bp['lambda_OR'], lambda_real_pheno=bp['lambda_real'],
            genes_pheno=bp['genes'], calls_pheno=bp['calls'], OR_calls_pheno=bp['OR_calls'],
            lambda_OR_geom=bg['lambda_OR'], genes_geom=bg['genes'],
            ntc_absZ=bp['ntc_max_absZ'],
            genes_by_band=bands,
            band_decay_ok=bool(bands[0] >= bands[1] >= bands[2])))

    # baseline, for the two required reference rows
    base = []
    for tag, f in [('baseline Step 20, block null', '/mnt/SPATIAL/step20/model20.npz'),
                   ('baseline Step 20, fitness-stratified',
                    '/mnt/SPATIAL/step20/model20_strat.npz'),
                   ('baseline Step 19 encoder', '/mnt/SPATIAL/step19/encoding.npz')]:
        if not os.path.exists(f):
            continue
        z = np.load(f); Z = np.nan_to_num(z['Z']); nb = z['n_band']
        adm, real = C.admit(nb[:, 0])
        orm = C.or_control_mask() & adm
        if Z.shape[1] == 220:
            cols = np.array([b * 44 + k for b in range(3) for k in range(40)])
        else:
            cols = np.arange(120)
        from scipy.stats import norm
        zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
        a = np.abs(Z[np.ix_(real, cols)])
        base.append(dict(arm=tag, label=tag, estimator='baseline', approximate=False,
                         lambda_OR_pheno=C.genomic_lambda(Z[np.ix_(orm, cols)]),
                         lambda_real_pheno=C.genomic_lambda(Z[np.ix_(real, cols)]),
                         genes_pheno=int((a > zb).any(1).sum()),
                         OR_calls_pheno=int((np.abs(Z[np.ix_(orm, cols)]) > zb).sum())))

    C.jdump(dict(baseline=base, vnext=rows), f'{out}/comparison_grid.json')
    w = max(len(r['label']) for r in rows + base) + 1
    print(f"\n{'arm':<{w}} {'lamOR_ph':>9} {'genes':>6} {'ORcall':>7} {'lamOR_geo':>10} "
          f"{'NTC|z|':>7}  bands")
    for r in base:
        print(f"{r['label']:<{w}} {r['lambda_OR_pheno']:>9.3f} {r['genes_pheno']:>6} "
              f"{r['OR_calls_pheno']:>7} {'-':>10} {'-':>7}")
    print('-' * (w + 45))
    for r in sorted(rows, key=lambda x: x['label']):
        print(f"{r['label']:<{w}} {r['lambda_OR_pheno']:>9.3f} {r['genes_pheno']:>6} "
              f"{r['OR_calls_pheno']:>7} {r['lambda_OR_geom']:>10.3f} {r['ntc_absZ']:>7.2f}  "
              f"{r['genes_by_band']}")


if __name__ == '__main__':
    main()
