"""vNext -- Funk vs PERISCOPE global spatial-only PC hits, and the DAPI/phalloidin PC run on
replicating hits.

Each screen is reduced to per-gene PC hit calls using ONLY its own spatial (neighbour) features and
ONLY its own channels -- Funk 58 features over DAPI/tubulin/phalloidin/shape, PERISCOPE 125 over
DAPI/Phalloidin/ConA/Mito/WGA/shape.  Both use the identical estimator (contact band,
different-guide edges, degree-partialled, clone-size-stratified permutation, OR-referenced inside
every draw) and both score PCs against an exact permutation null through fixed loadings.

The two screens share no feature names and no phenotype basis, so the comparison is made at the
level of the GENE CALL, not the feature vector:
  * overlap of the two global spatial-only hit lists, against a hypergeometric null
  * are one screen's calls elevated in the other screen's PC statistic (rank-biserial)
  * REPLICATING set = called in both; then the DAPI-only and phalloidin-only PC runs -- the two
    channels the screens physically share -- are re-examined on that set.

usage: vn_crossscreen_pc.py
"""
import os, sys, json, collections
import numpy as np
from scipy.stats import norm, hypergeom, mannwhitneyu, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FD = '/mnt/SPATIAL/vnext/gh2ax'
PP = '/mnt/PERISCOPE/vnext/channel_pc_HeLa.npz'
OUT = '/mnt/SPATIAL/vnext/spatial_only'
NPC_GL, NPC_CH = 10, 3


def chan_funk(f):
    for c in ('dapi', 'tubulin', 'phalloidin'):
        if c in f:
            return c
    return 'shape'


def funk_pcs():
    S = np.load(f'{FD}/stat.npz', allow_pickle=True)
    DR = np.load(f'{FD}/draws.npz', allow_pickle=True)
    genes = S['genes'].astype(str); names = list(S['names'].astype(str))
    feats = list(S['feats'].astype(str)); gh = set(S['gh'].astype(str))
    CH = [f for f in feats if f not in gh]
    cols = np.array([names.index(f'TOT_b0_{f}') for f in CH])
    obs = S['obs_or'][:, cols]; draws = DR['draws_or'][:, :, cols]
    isor = S['is_or']; ntc = np.array([g.startswith('nontarget') for g in genes])
    real = ~isor & ~ntc
    chan = np.array([chan_funk(f) for f in CH])
    out = {}
    for key, idx, npc in ([('global', np.arange(len(CH)), NPC_GL)] +
                          [(c, np.where(chan == c)[0], NPC_CH) for c in ('dapi', 'phalloidin')]):
        X = obs[:, idx]; mu = X[real].mean(0)
        _, s, Vt = np.linalg.svd(X[real] - mu, full_matrices=False)
        V = Vt[:npc].T; ve = (s ** 2 / (s ** 2).sum())[:npc]
        P = (X - mu) @ V; Dn = (draws[:, :, idx] - mu) @ V
        m = Dn.mean(0); sd = np.maximum(Dn.std(0), 1e-12)
        out[key] = dict(Z=(P - m) / sd, ve=ve, npc=npc)
    return genes, real, out


def calls(Z, real, npc):
    zb = float(norm.isf(0.05 / (2 * real.sum() * npc)))
    return real & (np.abs(Z) > zb).any(1), zb


def main():
    gF, realF, F = funk_pcs()
    p = np.load(PP, allow_pickle=True)
    gP = p['genes'].astype(str); realP = ~p['is_or'] & ~p['is_ntc']
    P = {k: dict(Z=p[f'Z_{k}'], ve=p[f've_{k}'], npc=p[f'Z_{k}'].shape[1])
         for k in ('global', 'DAPI', 'Phalloidin')}

    res = {}
    print('=== [A] GLOBAL spatial-only PC hits, each screen on ALL its own channels ===')
    cF, zbF = calls(F['global']['Z'], realF, NPC_GL)
    cP, zbP = calls(P['global']['Z'], realP, NPC_GL)
    print(f'  Funk      {len(gF)} genes, {realF.sum()} testable, 58 feats, '
          f'PC1-10 VE {F["global"]["ve"].sum():.2f} -> z*{zbF:.2f}, {cF.sum()} hits, '
          f'{((~realF) & (np.abs(F["global"]["Z"]) > zbF).any(1)).sum()} control calls')
    print(f'  PERISCOPE {len(gP)} genes, {realP.sum()} testable, 125 feats, '
          f'PC1-10 VE {P["global"]["ve"].sum():.2f} -> z*{zbP:.2f}, {cP.sum()} hits, '
          f'{((~realP) & (np.abs(P["global"]["Z"]) > zbP).any(1)).sum()} control calls')

    iP = {g: i for i, g in enumerate(gP)}
    sh = np.array([i for i, g in enumerate(gF) if realF[i] and g in iP and realP[iP[g]]])
    jP = np.array([iP[gF[i]] for i in sh])
    N = len(sh)
    hf = cF[sh]; hp = cP[jP]
    ov = int((hf & hp).sum())
    exp = hf.sum() * hp.sum() / N
    pval = float(hypergeom.sf(ov - 1, N, int(hf.sum()), int(hp.sum())))
    print(f'\n  {N} genes testable in BOTH; Funk {hf.sum()} hits, PERISCOPE {hp.sum()} hits')
    print(f'  overlap {ov} vs {exp:.1f} expected -> {ov/max(exp,1e-9):.1f}x, hypergeometric p={pval:.2e}')
    mP = np.abs(P['global']['Z'][jP]).max(1); mF = np.abs(F['global']['Z'][sh]).max(1)
    for nm, hits, m, other in (('Funk hits elevated in PERISCOPE', hf, mP, 'PERISCOPE'),
                               ('PERISCOPE hits elevated in Funk', hp, mF, 'Funk')):
        u = mannwhitneyu(m[hits], m[~hits], alternative='greater')
        rb = 2 * u.statistic / (int(hits.sum()) * int((~hits).sum())) - 1
        print(f'  {nm:34s} rank-biserial {rb:+.3f}  p={u.pvalue:.2e}')
    rho = spearmanr(mF, mP).statistic
    print(f'  magnitude Spearman(max|PC z|) across {N} shared genes: {rho:+.3f}')
    repl = set(np.array(gF)[sh][hf & hp])
    print(f'\n  REPLICATING SET, strict (global PC hit in BOTH at Bonferroni): {len(repl)} genes')

    # PERISCOPE is far less powered per gene here: sparser contact graph and a stiffer threshold
    # over 20k genes.  A Bonferroni-AND rule therefore mostly measures PERISCOPE's power, not
    # agreement.  Define the working replicating set by RANK in both screens instead, which does
    # not depend on either threshold, and state it as the relaxed definition it is.
    TOPN = 500
    rF = np.argsort(-np.abs(F['global']['Z'][sh]).max(1))
    rP = np.argsort(-np.abs(P['global']['Z'][jP]).max(1))
    topF = set(np.array(gF)[sh][rF[:TOPN]]); topP = set(np.array(gF)[sh][rP[:TOPN]])
    rank_repl = topF & topP
    exp_r = TOPN * TOPN / N
    pr = float(hypergeom.sf(len(rank_repl) - 1, N, TOPN, TOPN))
    print(f'  REPLICATING SET, rank-based (top {TOPN} by max|PC z| in BOTH): {len(rank_repl)} genes '
          f'vs {exp_r:.1f} expected -> {len(rank_repl)/max(exp_r,1e-9):.2f}x, p={pr:.2e}')
    print('   ' + ', '.join(sorted(rank_repl)[:50]) + (' ...' if len(rank_repl) > 50 else ''))
    res['global'] = dict(n_shared=N, funk_hits=int(hf.sum()), pscope_hits=int(hp.sum()),
                         overlap=ov, expected=float(exp), fold=float(ov / max(exp, 1e-9)),
                         hypergeom_p=pval, magnitude_spearman=float(rho),
                         replicating_strict=sorted(repl), topn=TOPN,
                         replicating_rank=sorted(rank_repl), rank_expected=float(exp_r),
                         rank_fold=float(len(rank_repl) / max(exp_r, 1e-9)), rank_p=pr)
    repl = rank_repl if len(repl) < 10 else repl
    if not repl:
        print('\n  no replicating set at either definition -- part B skipped')
        json.dump(res, open(f'{OUT}/crossscreen_pc.json', 'w'), indent=1, default=float)
        return

    print('\n=== [B] DAPI and phalloidin PC runs, restricted to the replicating set ===')
    print('    (the only two stains the screens physically share)')
    pairs = [('dapi', 'DAPI'), ('phalloidin', 'Phalloidin')]
    rmask_F = np.array([g in repl for g in gF])
    rmask_P = np.array([g in repl for g in gP])
    for cf, cp in pairs:
        ZF = F[cf]['Z']; ZP = P[cp]['Z']
        cfh, zf = calls(ZF, realF, NPC_CH); cph, zp = calls(ZP, realP, NPC_CH)
        shF = rmask_F & realF; shP = rmask_P & realP
        # within the replicating set, do the two screens agree on which genes are channel hits?
        idx = np.array([i for i in range(len(gF)) if rmask_F[i] and gF[i] in iP], dtype=int)
        j2 = np.array([iP[gF[i]] for i in idx], dtype=int)
        a = cfh[idx]; b = cph[j2]
        both = int((a & b).sum())
        e2 = a.sum() * b.sum() / max(len(idx), 1)
        mfa = np.abs(ZF[idx]).max(1); mpa = np.abs(ZP[j2]).max(1)
        r2 = spearmanr(mfa, mpa).statistic
        print(f'\n  --- {cf} / {cp} ---')
        print(f'    Funk      VE(PC1-3) {F[cf]["ve"].sum():.2f}, {cfh.sum()} hits genome-wide, '
              f'{int(a.sum())}/{len(idx)} within replicating set')
        print(f'    PERISCOPE VE(PC1-3) {P[cp]["ve"].sum():.2f}, {cph.sum()} hits genome-wide, '
              f'{int(b.sum())}/{len(idx)} within replicating set')
        print(f'    both channel-hit within replicating set: {both} vs {e2:.1f} expected')
        print(f'    magnitude Spearman within replicating set: {r2:+.3f} '
              f'(genome-wide {spearmanr(np.abs(ZF[sh]).max(1), np.abs(ZP[jP]).max(1)).statistic:+.3f})')
        top = sorted(zip(np.array(gF)[idx], mfa, mpa), key=lambda x: -(x[1] + x[2]))[:15]
        print('    top by combined |z|: ' + ', '.join(f'{g}({x:.1f}/{y:.1f})' for g, x, y in top))
        res[cf] = dict(funk_hits=int(cfh.sum()), pscope_hits=int(cph.sum()),
                       both_in_repl=both, expected=float(e2), spearman_repl=float(r2),
                       spearman_gw=float(spearmanr(np.abs(ZF[sh]).max(1),
                                                   np.abs(ZP[jP]).max(1)).statistic),
                       top=[[str(g), float(x), float(y)] for g, x, y in top],
                       funk_ve=float(F[cf]['ve'].sum()), pscope_ve=float(P[cp]['ve'].sum()))

    json.dump(res, open(f'{OUT}/crossscreen_pc.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/crossscreen_pc.json')


if __name__ == '__main__':
    main()
