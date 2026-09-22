"""vNext -- consolidate every machine-readable output into one index.

Writes /mnt/SPATIAL/vnext/RESULTS_INDEX.json, which points at every artefact produced and inlines
the headline numbers, so a reader does not have to know the directory layout to check a claim in
docs/VNEXT_RESULTS.md.

usage:  vn_report.py
"""
import os, sys, glob, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_stats as S

PSCOPE = '/mnt/PERISCOPE/vnext'


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def main():
    idx = dict(
        generated_by='vnext/vn_report.py',
        causal_grade='design-calibrated spatial response',
        frozen_config=f'{C.VN}/FROZEN.json',
        artefacts={}, headline={})

    # --- calibration for every permutation output -------------------------------------------
    calib = {}
    for p in sorted(glob.glob(f'{C.VN_PERM}/*.npz')):
        name = os.path.basename(p)[:-4]
        try:
            m = S.analyse(p)
        except Exception as e:
            continue
        bp = next(r for r in m['blocks'] if r['block'] == 'beta_pheno')
        bg = next(r for r in m['blocks'] if r['block'] == 'beta_geom')
        calib[name] = dict(
            estimator=m['estimator'], null=m['null'], clone=m['clone_mode'],
            approximate=m['approximate_inference'],
            lambda_OR_pheno=bp['lambda_OR'], genes_pheno=bp['genes'],
            OR_calls_pheno=bp['OR_calls'], ntc_absZ=bp['ntc_max_absZ'],
            lambda_OR_geom=bg['lambda_OR'],
            genes_by_band=[next(r for r in m['blocks']
                                if r['block'] == f'beta_pheno_band{b}')['genes']
                           for b in range(C.NB)])
    idx['calibration'] = calib

    # --- everything else, by pointer + the numbers that matter -------------------------------
    for key, path in [
            ('clonality', f'{C.VN_Q}/q_diagnostics.json'),
            ('lambda_selection', f'{C.VN_JOINT}/lambda_hard_clone.json'),
            ('nested_exposure', f'{C.VN_JOINT}/nested_hard_clone.json'),
            ('score_approximation', f'{C.VN_PERM}/score_approx_validation_hard_clone.json'),
            ('shortcut_diagnostics', f'{C.VN}/shortcut_diagnostics.json'),
            ('simulation', f'{C.VN_SIM}/sim_bench.json'),
            ('comparison_grid', f'{C.VN_EVAL}/comparison_grid.json')]:
        d = load(path)
        idx['artefacts'][key] = dict(path=path, present=d is not None)
        if d is not None:
            idx['artefacts'][key]['data'] = d

    ev = {}
    for p in sorted(glob.glob(f'{C.VN_EVAL}/eval_*.json')):
        d = load(p)
        if not d:
            continue
        name = os.path.basename(p)[:-5]
        r = d['results']
        ev[name] = dict(
            path=p, n_genes=d['n_genes'], nfold=d['nfold'],
            significant_positive={
                arm: sum(1 for gt in r
                         if r[gt].get(arm, {}).get('reject') and r[gt][arm]['delta_mAP'] > 0)
                for arm in ('S', 'A+S', 'Sperp', 'A+Sperp', 'A+O', 'A+S+O')},
            n_priors=len(r),
            degree_matched_AUC={arm: r['corum_pairs_all_human_inlib'][arm]['degree_matched_AUC']
                                for arm in ('A', 'S', 'A+S', 'Sperp', 'A+Sperp')
                                if arm in r.get('corum_pairs_all_human_inlib', {})},
            mAP=r)
    idx['evaluation'] = ev

    # --- PERISCOPE transfer ------------------------------------------------------------------
    import re
    ps = {}
    for f in sorted(glob.glob(f'{PSCOPE}/perm_*_marginal_block.npz')):
        ds = os.path.basename(f).split('_')[1]
        z = np.load(f, allow_pickle=True)
        Z = np.nan_to_num(z['Z']); nb = z['n_band']; genes = z['genes'].astype(str)
        NCH = C.NCH
        ph = np.array([b * NCH + k for b in range(C.NB) for k in range(C.NPC)])
        ge = np.array([b * NCH + k for b in range(C.NB) for k in range(C.NPC, NCH)])
        orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
        ntc = np.array([('nontargeting' in g.lower()) for g in genes])
        adm = nb[:, 0] >= C.MIN_CONTACT_PAIRS
        real = adm & ~orm & ~ntc
        from scipy.stats import norm
        zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
        ps[ds] = dict(
            path=f, n_genes=int(len(genes)), n_testable=int(real.sum()),
            n_OR=int((orm & adm).sum()),
            lambda_OR_pheno=C.genomic_lambda(Z[np.ix_(orm & adm, ph)]),
            lambda_OR_geom=C.genomic_lambda(Z[np.ix_(orm & adm, ge)]),
            genes_called=int((np.abs(Z[np.ix_(real, ph)]) > zb).any(1).sum()),
            OR_calls=int((np.abs(Z[np.ix_(orm & adm, ph)]) > zb).sum()),
            genes_by_band=[int((np.abs(Z[np.ix_(real, np.array(
                [b * NCH + k for k in range(C.NPC)]))]) > zb).any(1).sum())
                for b in range(C.NB)])
    idx['periscope_transfer'] = ps

    # --- headline ------------------------------------------------------------------------------
    prim = calib.get('hard_clone_marginal_block', {})
    ebl = ev.get('eval_hard_clone_marginal_block', {})
    idx['headline'] = dict(
        primary_arm='hard_clone_marginal_block (X40_total, cross-fitted, block null, 100 draws)',
        lambda_OR_pheno=prim.get('lambda_OR_pheno'),
        OR_control_calls=prim.get('OR_calls_pheno'),
        genes_called=prim.get('genes_pheno'),
        genes_by_band=prim.get('genes_by_band'),
        A_plus_S_significant_of_9=ebl.get('significant_positive', {}).get('A+S'),
        A_plus_Sperp_significant_of_9=ebl.get('significant_positive', {}).get('A+Sperp'),
        degree_matched_AUC=ebl.get('degree_matched_AUC'),
        conclusion=('Spatial signatures improve the MEASUREMENT of autonomous biological axes; '
                    'they do not carry functional information orthogonal to them. The A+S '
                    'retrieval gain does not survive degree-matched negatives.'))

    C.jdump(idx, f'{C.VN}/RESULTS_INDEX.json')
    print(json.dumps(idx['headline'], indent=1))
    print(f'\nwrote {C.VN}/RESULTS_INDEX.json')
    print('calibration arms:', len(calib), '| evaluations:', len(ev),
          '| periscope:', list(ps))


if __name__ == '__main__':
    main()
