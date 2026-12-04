"""vNext -- is the autonomous/spatial concordance real biology or perturbation-miscalling bleedover?

THE CONCERN.  Cells are assigned to perturbations with a non-zero error rate.  If recipient cell i is
truly perturbed in gene g but is called something else, the same-guide exclusion fails for i -- and
because siblings sit adjacent, i is exactly the cell likely to touch a true-g cell.  So i enters g's
neighbour statistic carrying g's OWN autonomous phenotype.  A second route needs no error at all:
the exclusion is on GUIDE, not gene, so a recipient carrying guide 2 of gene g beside a donor
carrying guide 1 is kept by design.  Both give the same signature:

    S_f(g) = eps * A_f(g) + T_f(g)

WHAT MAKES THIS TESTABLE.  Contamination is a SINGLE SCALAR eps -- identical for every feature and
every gene, because a contaminating cell copies the sender's whole phenotype, not one channel of it.
Real non-cell-autonomous biology is not.  So concordance on its own proves nothing; what discriminates
is (a) whether one common eps fits every feature, (b) how much signal survives removing the best-fit
eps*A, and (c) features/genes that are DISCORDANT, which contamination cannot produce at all.

Both sides are measured on the IDENTICAL 58 channel-resolved features with the identical prep
(winsorised, tile-demeaned, standardised): the spatial side is the contact-band, degree-partialled,
OR-referenced neighbour statistic; the autonomous side is the per-gene mean over the gene's OWN cells.
Both are referenced to the olfactory-receptor cutting controls so the regression has no intercept.

Artefact: /mnt/SPATIAL/vnext/bleedover.npz + bleedover.json
usage: vn_bleedover.py
"""
import os, sys, json
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
GD = '/mnt/SPATIAL/vnext/gh2ax'
OUT = '/mnt/SPATIAL/vnext'
NBOOT = 400
rng = np.random.default_rng(20260924)


def chan_of(f):
    for c in ('dapi', 'tubulin', 'phalloidin'):
        if c in f:
            return c
    return 'shape'


def load():
    S = np.load(f'{GD}/stat.npz', allow_pickle=True)
    feats = [str(x) for x in S['feats']]; gh = set(str(x) for x in S['gh'])
    names = [str(x) for x in S['names']]
    CH = [f for f in feats if f not in gh]
    scol = np.array([names.index(f'TOT_b0_{f}') for f in CH])
    acol = np.array([feats.index(f) for f in CH])
    genes = S['genes'].astype(str); isor = S['is_or']
    ntc = np.array([g.startswith('nontarget') for g in genes])
    real = ~isor & ~ntc
    Sp = S['obs_or'][:, scol]                       # already OR-referenced
    A = S['auto'][:, acol]
    A = A - A[isor].mean(0, keepdims=True)          # reference autonomous to the same controls
    return genes, np.array(CH), Sp, A, real, isor, ntc, S


def slope(a, s):
    """OLS through the origin: the contamination model has no intercept."""
    d = float(a @ a)
    return float(a @ s) / d if d > 0 else np.nan


def main():
    genes, CH, Sp, A, real, isor, ntc, RAW = load()
    chan = np.array([chan_of(f) for f in CH])
    comp = np.array(['nucleus' if f.startswith('nucleus') else 'cell' for f in CH])
    Ar, Sr = A[real], Sp[real]
    NG, NF = Ar.shape
    print(f'{NG} testable genes x {NF} features; both sides OR-referenced, identical prep\n')
    R = {}

    # ---------------- [1] per-feature mirror slope ----------------
    beta = np.array([slope(Ar[:, f], Sr[:, f]) for f in range(NF)])
    bb = np.empty((NBOOT, NF))
    for b in range(NBOOT):
        k = rng.integers(0, NG, NG)
        for f in range(NF):
            bb[b, f] = slope(Ar[k, f], Sr[k, f])
    se = bb.std(0)
    print('[1] per-feature mirror slope  beta_f  (S_f = beta_f * A_f across genes)')
    print(f'    median {np.median(beta):+.4f}   range {beta.min():+.4f} .. {beta.max():+.4f}')
    for c in ['dapi', 'tubulin', 'phalloidin', 'shape']:
        m = chan == c
        print(f'      {c:11s} n={m.sum():2d}  median {np.median(beta[m]):+.4f}  '
              f'min {beta[m].min():+.4f}  max {beta[m].max():+.4f}')
    for c in ['nucleus', 'cell']:
        m = comp == c
        print(f'      {c:11s} n={m.sum():2d}  median {np.median(beta[m]):+.4f}  min {beta[m].min():+.4f}')
    R['beta'] = dict(zip(CH.tolist(), beta.round(5).tolist()))
    R['beta_se'] = dict(zip(CH.tolist(), se.round(5).tolist()))

    # ---------------- [2] does ONE eps fit every feature? ----------------
    w = 1.0 / np.maximum(se, 1e-9) ** 2
    eps_pool = float((w * beta).sum() / w.sum())
    Q = float((w * (beta - eps_pool) ** 2).sum())           # Cochran Q, df = NF-1
    from scipy.stats import chi2
    pQ = float(chi2.sf(Q, NF - 1))
    I2 = max(0.0, (Q - (NF - 1)) / Q) * 100
    print(f'\n[2] homogeneity of beta across features (the contamination null = ONE common eps)')
    print(f'    pooled eps_hat {eps_pool:+.4f} | Cochran Q {Q:.1f} on {NF-1} df, p={pQ:.2e}, I2={I2:.1f}%')
    print('    -> ' + ('slopes are NOT homogeneous: a single miscall rate cannot explain them'
                       if pQ < 0.05 else 'consistent with a single common slope'))
    R['homogeneity'] = dict(eps_pooled=eps_pool, Q=Q, df=NF - 1, p=pQ, I2=I2)

    # ---------------- [3] ceiling on eps ----------------
    lo = float(np.quantile(beta, 0.05)); mn = float(beta.min())
    nuc_mn = float(beta[comp == 'nucleus'].min())
    print(f'\n[3] ceiling on eps  (beta_f = eps + cov(A_f,T_f)/var(A_f); the smallest slope bounds eps)')
    print(f'    min over all 58   {mn:+.4f}  ({CH[int(beta.argmin())]})')
    print(f'    5th percentile    {lo:+.4f}')
    print(f'    min over nucleus  {nuc_mn:+.4f}   <- protected from optical bleed, closest to the '
          f'pure miscall rate')
    R['eps_ceiling'] = dict(min_all=mn, q05=lo, min_nucleus=nuc_mn,
                            argmin=str(CH[int(beta.argmin())]))

    # ---------------- [4] sign concordance ----------------
    conc = np.array([(np.sign(Ar[:, f]) == np.sign(Sr[:, f])).mean() for f in range(NF)])
    strong = np.abs(Ar) > 1.0
    conc_s = np.array([(np.sign(Ar[strong[:, f], f]) == np.sign(Sr[strong[:, f], f])).mean()
                       for f in range(NF)])
    print(f'\n[4] sign concordance per feature: median {np.median(conc):.3f} '
          f'(genes with |A|>1: {np.median(conc_s):.3f})')
    print(f'    features below 50% (discordant): {(conc < 0.5).sum()} / {NF}')
    R['concordance'] = dict(median=float(np.median(conc)), median_strong=float(np.median(conc_s)),
                            n_discordant=int((conc < 0.5).sum()))

    # ---------------- [5] what survives removing the best single eps ----------------
    resid = Sr - eps_pool * Ar
    tot = float((Sr ** 2).sum()); rem = float((resid ** 2).sum())
    print(f'\n[5] remove the best-fit single eps: S_perp = S - {eps_pool:.4f}*A')
    print(f'    spatial signal retained overall: {100*rem/tot:.1f}%  '
          f'(contamination model explains {100*(1-rem/tot):.1f}%)')
    for c in ['dapi', 'tubulin', 'phalloidin', 'shape']:
        m = chan == c
        t = float((Sr[:, m] ** 2).sum()); r = float((resid[:, m] ** 2).sum())
        print(f'      {c:11s} retained {100*r/t:5.1f}%')
    # using the CEILING eps instead (most conservative)
    resid_c = Sr - nuc_mn * Ar
    print(f'    using the nucleus ceiling eps={nuc_mn:.4f}: retained '
          f'{100*float((resid_c**2).sum())/tot:.1f}%')
    R['retained'] = dict(pooled=100 * rem / tot,
                         ceiling=100 * float((resid_c ** 2).sum()) / tot,
                         per_channel={c: float(100 * (resid[:, chan == c] ** 2).sum()
                                                / (Sr[:, chan == c] ** 2).sum())
                                      for c in ['dapi', 'tubulin', 'phalloidin', 'shape']})

    # ---------------- [6] discordant evidence: contamination cannot make these ----------------
    per_gene = np.array([slope(Ar[g], Sr[g]) for g in range(NG)])   # gene-wise slope across features
    amag = np.sqrt((Ar ** 2).mean(1)); smag = np.sqrt((Sr ** 2).mean(1))
    gg = genes[real]
    strong_g = (amag > 2) & (smag > 2)
    neg = strong_g & (per_gene < 0)
    print(f'\n[6] per-gene slope across features (contamination predicts every gene at eps)')
    print(f'    median {np.median(per_gene):+.4f}, IQR {np.percentile(per_gene,25):+.4f} '
          f'.. {np.percentile(per_gene,75):+.4f}')
    print(f'    strongly-signalled genes (|A|,|S| RMS > 2): {strong_g.sum()}')
    print(f'    of those, ANTI-correlated with their own autonomous profile: {neg.sum()}')
    if neg.sum():
        o = np.argsort(per_gene[neg])
        print('      ' + ', '.join(f'{g}({v:+.2f})' for g, v in
                                   zip(gg[neg][o][:12], per_gene[neg][o][:12])))
    R['per_gene'] = dict(median=float(np.median(per_gene)),
                         n_strong=int(strong_g.sum()), n_anticorrelated=int(neg.sum()),
                         anticorrelated=[[str(g), float(v)] for g, v in
                                         zip(gg[neg], per_gene[neg])])

    # ---------------- [7] PC-level ----------------
    print(f'\n[7] PC level: does the spatial signature live in the autonomous span?')
    Ac = Ar - Ar.mean(0); Sc = Sr - Sr.mean(0)
    Ua, sa, Vat = np.linalg.svd(Ac, full_matrices=False)
    Us, ss, Vst = np.linalg.svd(Sc, full_matrices=False)
    vea = sa ** 2 / (sa ** 2).sum(); ves = ss ** 2 / (ss ** 2).sum()
    print(f'    autonomous PC1-3 var {vea[:3].round(3)}   spatial PC1-3 var {ves[:3].round(3)}')
    # slope of each SPATIAL pc score on the matching projection of A through the same loadings
    print('    per spatial PC: slope of S-score on A projected through the SAME loading, '
          'and R^2 of S-score on ALL 58 autonomous features')
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    rows = []
    for p in range(6):
        v = Vst[p]
        sp_score = Sc @ v; au_score = Ac @ v
        b = slope(au_score, sp_score)
        pred = np.zeros(NG)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(Ac):
            pred[te] = Ridge(alpha=100.0).fit(Ac[tr], sp_score[tr]).predict(Ac[te])
        r2 = 1 - ((sp_score - pred) ** 2).sum() / ((sp_score - sp_score.mean()) ** 2).sum()
        ld = {c: float((v[chan == c] ** 2).sum()) for c in ['dapi', 'tubulin', 'phalloidin', 'shape']}
        dom = max(ld, key=ld.get)
        rows.append(dict(pc=p + 1, var=float(ves[p]), mirror_slope=b, xfit_r2=float(r2), dominant=dom))
        print(f'      spatial PC{p+1}  var {ves[p]:.3f}  mirror slope {b:+.4f}  '
              f'cross-fit R2 on autonomous {r2:+.3f}  [{dom}-led]')
    R['pcs'] = rows

    np.savez(f'{OUT}/bleedover.npz', genes=genes, feats=CH, chan=chan, comp=comp,
             beta=beta, beta_se=se, per_gene_slope=per_gene, gene_real=gg,
             A=Ar, S=Sr, eps_pooled=eps_pool, resid=resid)
    json.dump(R, open(f'{OUT}/bleedover.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/bleedover.json and bleedover.npz')


if __name__ == '__main__':
    main()
