"""vNext -- head-to-head comparison of estimator arms on a common footing.

The question "is vNext better than the shipped estimator?" cannot be settled on hit counts, because
there is no ground truth for which genes truly have neighbour effects.  It is settled by (a)
calibration against cutting controls, and (b) EXTERNAL replication -- do an arm's calls show
elevated neighbour effect in an independent screen?  (b) is the decisive criterion: an arm that
removes artefact should replicate BETTER while calling FEWER genes.

Arms compared (all on the identical 5,021-gene testable set and identical controls):
  block            X40_total, block null, no degree control          (vNext marginal, uncorrected)
  corrected        + degree partialled + clone-size-stratified null  (vNext primary)
  corrected_sizeinv  + recipient cell size partialled out
  corrected_cond   the SAME two corrections on the geometry-CONDITIONED outcome  <-- the hybrid
  block_condpheno  geometry-conditioned outcome, block null, no corrections
  insample / noresid  residualisation ablations

usage: vn_armcompare.py
"""
import os, sys, re, json
import numpy as np
from scipy.stats import norm, spearmanr, mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

P = '/mnt/SPATIAL/vnext/perm'
PS = '/mnt/PERISCOPE/vnext'
NB, NCH, NPC = C.NB, C.NCH, C.NPC
PH = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
GE = np.array([b * NCH + f for b in range(NB) for f in range(NPC, NCH)])

ARMS = [
    ('block',              'hard_clone_marginal_block.npz',              'X40_total, block null, NO corrections'),
    ('corrected',          'hard_clone_marginal_corrected.npz',          'X40_total + degree + clone-size strata (PRIMARY)'),
    ('corrected_sizeinv',  'hard_clone_marginal_corrected_sizeinv.npz',  '+ recipient size partialled'),
    ('corrected_cond',     'hard_clone_marginal_corrected_cond.npz',     'HYBRID: conditioned outcome + both corrections'),
    ('block_condpheno',    'hard_clone_marginal_block_condpheno.npz',    'conditioned outcome, block null, NO corrections'),
    ('block_insample',     'hard_clone_marginal_block_insample.npz',     'in-sample residualisation'),
    ('block_noresid',      'hard_clone_marginal_block_noresid.npz',      'no autonomous residualisation'),
]

ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')


def load(path):
    z = np.load(path, allow_pickle=True)
    Z = np.nan_to_num(z['Z']); nb = z['n_band']
    g = z['genes'].astype(str) if 'genes' in z.files else np.array(C.genes())
    return g, Z, nb


def masks(g, nb):
    orm = np.array([bool(ORPAT.match(x)) for x in g])
    ntc = np.array([('nontargeting' in x.lower()) for x in g])
    adm = nb[:, 0] >= C.MIN_CONTACT_PAIRS
    return orm, ntc, adm


def main():
    # PERISCOPE reference, loaded once
    gP, ZP, nP = load(f'{PS}/perm_HeLa_marginal_block.npz')
    orP, ntP, adP = masks(gP, nP)
    tP = adP & ~orP & ~ntP
    idxP = {x: i for i, x in enumerate(gP)}

    rows = {}
    callsets = {}
    for name, fn, desc in ARMS:
        path = f'{P}/{fn}'
        if not os.path.exists(path):
            print(f'  [skip] {name}: {fn} not found'); continue
        g, Z, nb = load(path)
        orm, ntc, adm = masks(g, nb)
        test = adm & ~orm & ~ntc
        zb = float(norm.isf(0.05 / (2 * test.sum() * Z.shape[1])))
        for blk, cols in (('pheno', PH), ('geom', GE)):
            zr = Z[np.ix_(test, cols)]; zo = Z[np.ix_(orm & adm, cols)]
            called = test & (np.abs(Z[:, cols]) > zb).any(1)
            orcall = (orm & adm) & (np.abs(Z[:, cols]) > zb).any(1)
            ntcmax = float(np.abs(Z[np.ix_(ntc, cols)]).max()) if ntc.sum() else np.nan
            rows[f'{name}|{blk}'] = dict(
                arm=name, block=blk, desc=desc,
                lambda_real=float(C.genomic_lambda(zr)), lambda_OR=float(C.genomic_lambda(zo)),
                genes=int(called.sum()), OR_genes=int(orcall.sum()), ntc_max_absz=ntcmax,
                bonferroni_z=zb)
            if blk == 'pheno':
                callsets[name] = set(g[called])

        # ---- EXTERNAL replication: are this arm's calls elevated in PERISCOPE HeLa? ----
        shared = np.array([i for i, x in enumerate(g) if test[i] and x in idxP and tP[idxP[x]]])
        jP = np.array([idxP[g[i]] for i in shared])
        called_sh = (np.abs(Z[np.ix_(shared, PH)]) > zb).any(1)
        for blk, cols in (('pheno', PH), ('geom', GE)):
            mP = np.abs(ZP[np.ix_(jP, cols)]).max(1)
            n1, n2 = int(called_sh.sum()), int((~called_sh).sum())
            if n1 < 5 or n2 < 5:
                continue
            u = mannwhitneyu(mP[called_sh], mP[~called_sh], alternative='greater')
            rb = 2 * u.statistic / (n1 * n2) - 1
            rows[f'{name}|pheno']['repl_' + blk + '_rank_biserial'] = float(rb)
            rows[f'{name}|pheno']['repl_' + blk + '_p'] = float(u.pvalue)
            rows[f'{name}|pheno']['repl_n_called_shared'] = n1

    # ---------------- print ----------------
    print(f'\n{"arm":<20} {"block":<6} {"lam_OR":>7} {"lam_real":>8} {"genes":>6} {"ORg":>4} '
          f'{"NTCmax":>7}   description')
    for k, r in rows.items():
        print(f'{r["arm"]:<20} {r["block"]:<6} {r["lambda_OR"]:>7.3f} {r["lambda_real"]:>8.3f} '
              f'{r["genes"]:>6} {r["OR_genes"]:>4} {r["ntc_max_absz"]:>7.2f}   '
              f'{r["desc"] if r["block"]=="pheno" else ""}')

    print(f'\n--- EXTERNAL replication in PERISCOPE HeLa (are this arm\'s calls elevated?) ---')
    print(f'{"arm":<20} {"nCalled":>8} {"pheno rb":>9} {"pheno p":>10} {"geom rb":>9} {"geom p":>10}')
    for k, r in rows.items():
        if r['block'] != 'pheno' or 'repl_geom_rank_biserial' not in r:
            continue
        print(f'{r["arm"]:<20} {r["repl_n_called_shared"]:>8} '
              f'{r.get("repl_pheno_rank_biserial", np.nan):>9.3f} {r.get("repl_pheno_p", np.nan):>10.2e} '
              f'{r["repl_geom_rank_biserial"]:>9.3f} {r["repl_geom_p"]:>10.2e}')

    print('\n--- pairwise hit-set overlap (phenotype block) ---')
    ks = list(callsets)
    print(f'{"":<20}' + ''.join(f'{k[:11]:>13}' for k in ks))
    for a in ks:
        line = f'{a:<20}'
        for b in ks:
            inter = len(callsets[a] & callsets[b]); uni = len(callsets[a] | callsets[b])
            line += f'{(inter if a == b else round(inter / max(uni,1), 2)):>13}'
        print(line)

    # intersection of primary and hybrid = high-confidence set
    if 'corrected' in callsets and 'corrected_cond' in callsets:
        hi = callsets['corrected'] & callsets['corrected_cond']
        print(f'\nHIGH-CONFIDENCE (corrected AND corrected_cond): {len(hi)} genes')
        print('  ' + ', '.join(sorted(hi)[:40]) + (' ...' if len(hi) > 40 else ''))
        # does the intersection replicate better than either alone?
        for nm, S in (('corrected only', callsets['corrected'] - hi),
                      ('hybrid only', callsets['corrected_cond'] - hi),
                      ('intersection', hi)):
            idx = np.array([idxP[x] for x in S if x in idxP and tP[idxP[x]]])
            if len(idx) >= 5:
                rest = np.array([i for i in range(len(gP)) if tP[i] and gP[i] not in S])
                mA = np.abs(ZP[np.ix_(idx, GE)]).max(1); mB = np.abs(ZP[np.ix_(rest, GE)]).max(1)
                u = mannwhitneyu(mA, mB, alternative='greater')
                rb = 2 * u.statistic / (len(mA) * len(mB)) - 1
                print(f'  {nm:<16} n={len(idx):>4}  geom rank-biserial {rb:+.3f}  p={u.pvalue:.2e}')

    json.dump(rows, open('/mnt/SPATIAL/vnext/arm_comparison.json', 'w'), indent=1, default=float)
    print('\nwrote /mnt/SPATIAL/vnext/arm_comparison.json')


if __name__ == '__main__':
    main()
