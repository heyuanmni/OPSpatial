"""vNext -- perturbation-level analysis using ONLY the spatial (neighbour) features.

Everything here is built from the contact-band, degree-partialled, clone-size-stratified,
OR-referenced neighbour statistic over the 58 channel-resolved Funk features
(DAPI / tubulin / phalloidin x 7 intensity moments x {cell, nucleus} + 16 AreaShape), together with
its 200-draw exact permutation null.  Both come from `vn_gh2ax.py` (stat.npz / draws.npz), which
accumulated those 58 features alongside the gamma-H2AX block; no new estimator pass is needed and
no autonomous information enters any hit call.

  [i]   PER-CHANNEL PCA hit calls.  Within each imaging channel, PCA the per-gene neighbour
        signature, project every permutation draw through the SAME loadings, and z-score each
        gene's PC score against its own null.  Calling on PCs rather than raw features tests the
        channel's dominant axes instead of 14 correlated single features.
  [ii]  GLOBAL PCA hit calls across all 58 features at once.
  [iii] AUTONOMOUS vs SPATIAL, redone.  The per-gene autonomous CP profile against the per-gene
        spatial signature, in the channel-resolved basis, with a cross-fitted ridge measuring how
        much of the spatial signature is a linear readout of the sender's own morphology.
  [iv]  PHATE at the PERTURBATION level: autonomous-only, spatial-only and combined embeddings,
        scored by how well each recovers CORUM complex membership.

Artefacts: /mnt/SPATIAL/vnext/spatial_only/{hits.json, embed.npz}
usage: vn_spatial_only.py
"""
import os, sys, re, csv, json, collections
import numpy as np
from scipy.stats import norm, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = '/mnt/SPATIAL/vnext/gh2ax'
OUT = '/mnt/SPATIAL/vnext/spatial_only'
GT = '/mnt/QPROF/groundtruth'
os.makedirs(OUT, exist_ok=True)
NPC_CH = 3          # PCs kept per channel
NPC_GL = 10         # PCs kept globally


def channel_of(f):
    for c in ('dapi', 'tubulin', 'phalloidin'):
        if c in f:
            return c
    return 'shape'


def load():
    S = np.load(f'{D}/stat.npz', allow_pickle=True)
    DR = np.load(f'{D}/draws.npz', allow_pickle=True)
    genes = S['genes'].astype(str)
    names = list(S['names'].astype(str)); feats = list(S['feats'].astype(str))
    gh = set(S['gh'].astype(str))
    CH = [f for f in feats if f not in gh]
    cols = np.array([names.index(f'TOT_b0_{f}') for f in CH])
    obs = S['obs_or'][:, cols]                 # (G, 58) OR-referenced observed
    draws = DR['draws_or'][:, :, cols]         # (P, G, 58) OR-referenced null draws
    isor = S['is_or']
    ntc = np.array([g.startswith('nontarget') for g in genes])
    real = ~isor & ~ntc
    return genes, np.array(CH), obs, draws, isor, ntc, real


def pca_hits(obs, draws, idx, npc, real, tag, genes):
    """PCA on the observed signature over `idx` features; project draws through the SAME loadings;
    z-score each gene's PC score against its own permutation null.  Loadings are fixed across
    observed and null, so the test is valid; they are fitted on observed data, which inflates
    variance-explained but not the per-gene z."""
    X = obs[:, idx]
    mu = X[real].mean(0)
    Xc = X - mu
    U, s, Vt = np.linalg.svd(Xc[real], full_matrices=False)
    V = Vt[:npc].T                                   # (f, npc) loadings
    ve = (s ** 2 / (s ** 2).sum())[:npc]
    P = Xc @ V                                       # (G, npc) observed scores
    Dn = (draws[:, :, idx] - mu) @ V                 # (P, G, npc) null scores
    m = Dn.mean(0); sd = np.maximum(Dn.std(0), 1e-12)
    Z = (P - m) / sd
    zb = float(norm.isf(0.05 / (2 * real.sum() * npc)))
    called = real & (np.abs(Z) > zb).any(1)
    orcall = (~real) & (np.abs(Z) > zb).any(1)
    lam = float(np.median(Z[real] ** 2) / 0.4549364)
    return dict(tag=tag, n_feats=len(idx), npc=npc, var_explained=[float(v) for v in ve],
                cum_ve=float(ve.sum()), bonferroni_z=zb, lambda_real=lam,
                n_called=int(called.sum()), n_control_called=int(orcall.sum()),
                called_genes=[str(g) for g in np.asarray(genes)[called]],
                top=[(genes[i], float(np.abs(Z[i]).max())) for i in np.argsort(-np.abs(Z).max(1))[:25]
                     if real[i]][:20]), Z, called, V, ve


def corum_map(genes):
    g2c = collections.defaultdict(set)
    with open(f'{GT}/corum_complexes_filtered.tsv') as fh:
        r = csv.reader(fh, delimiter='\t'); hdr = next(r)
        ci = [i for i, h in enumerate(hdr) if 'subunit' in h.lower() or 'gene' in h.lower()]
        for row in r:
            for i in ci:
                for gg in row[i].replace(';', ',').replace('|', ',').split(','):
                    if gg.strip():
                        g2c[row[0]].add(gg.strip())
    gs = set(genes)
    return {c: (m & gs) for c, m in g2c.items() if len(m & gs) >= 3}


def knn_purity(E, labels_sets, genes, k=10):
    """Fraction of each gene's k nearest neighbours in the embedding that share a complex."""
    gi = {g: i for i, g in enumerate(genes)}
    member = collections.defaultdict(set)
    for c, m in labels_sets.items():
        for g in m:
            member[g].add(c)
    keep = np.array([i for i, g in enumerate(genes) if g in member])
    if len(keep) < k + 1:
        return float('nan'), 0
    nn = NearestNeighbors(n_neighbors=k + 1).fit(E)
    _, ind = nn.kneighbors(E[keep])
    hit = 0; tot = 0
    for r, i in enumerate(keep):
        mi = member[genes[i]]
        for j in ind[r][1:]:
            tot += 1
            if member.get(genes[j], set()) & mi:
                hit += 1
    return hit / max(tot, 1), len(keep)


def main():
    genes, CH, obs, draws, isor, ntc, real = load()
    print(f'{len(genes)} genes x {len(CH)} channel-resolved spatial features, '
          f'{draws.shape[0]} permutation draws; {real.sum()} testable, {isor.sum()} OR controls')
    res = {'per_channel': {}, 'global': {}}

    # ---------- [i] per-channel PCA hit calls ----------
    print('\n[i] PER-CHANNEL PCA hit calls (spatial features only, exact permutation null)')
    print(f'{"channel":12s} {"feats":>5} {"cum VE":>7} {"lambda":>7} {"z*":>6} {"genes":>6} {"ORctl":>6}   top genes')
    chan = np.array([channel_of(f) for f in CH])
    Zc = {}
    for c in ['dapi', 'tubulin', 'phalloidin', 'shape']:
        idx = np.where(chan == c)[0]
        r, Z, called, V, ve = pca_hits(obs, draws, idx, NPC_CH, real, c, genes)
        res['per_channel'][c] = r; Zc[c] = (Z, called)
        print(f'{c:12s} {len(idx):>5} {r["cum_ve"]:>7.2f} {r["lambda_real"]:>7.3f} {r["bonferroni_z"]:>6.2f} '
              f'{r["n_called"]:>6} {r["n_control_called"]:>6}   ' + ', '.join(g for g, _ in r['top'][:8]))
    sets = {c: set(np.array(genes)[v[1]]) for c, v in Zc.items()}
    print('\n  pairwise channel hit overlap (Jaccard):')
    ks = list(sets)
    print('  ' + ' ' * 12 + ''.join(f'{k[:10]:>12}' for k in ks))
    for a in ks:
        print('  ' + f'{a:<12}' + ''.join(
            f'{(len(sets[a]) if a==b else round(len(sets[a]&sets[b])/max(len(sets[a]|sets[b]),1),2)):>12}'
            for b in ks))
    union = set().union(*sets.values())
    print(f'  union across channels: {len(union)} genes; in >=2 channels: '
          f'{sum(1 for g in union if sum(g in s for s in sets.values()) >= 2)}')

    # ---------- [ii] global PCA hit calls ----------
    print('\n[ii] GLOBAL PCA hit calls across all 58 features')
    rg, Zg, calledg, Vg, veg = pca_hits(obs, draws, np.arange(len(CH)), NPC_GL, real, 'global', genes)
    res['global'] = rg
    print(f'  {NPC_GL} PCs, cumulative VE {rg["cum_ve"]:.2f} '
          f'(PC1 {veg[0]:.2f}, PC2 {veg[1]:.2f}, PC3 {veg[2]:.2f})')
    print(f'  lambda {rg["lambda_real"]:.3f}, z* {rg["bonferroni_z"]:.2f} -> '
          f'{rg["n_called"]} genes called, {rg["n_control_called"]} OR-control calls')
    print('  top: ' + ', '.join(f'{g}({v:.1f})' for g, v in rg['top'][:15]))
    gset = set(np.array(genes)[calledg])
    print(f'  global vs per-channel union: {len(gset & union)} shared, '
          f'{len(gset - union)} global-only, {len(union - gset)} channel-only')
    # channel loadings of the global PCs
    print('  global PC channel composition (share of squared loading):')
    res['global']['pc_channel'] = [
        {'pc': f'PC{p+1}',
         **{c: float((Vg[chan == c, p] ** 2).sum())
            for c in ['dapi', 'tubulin', 'phalloidin', 'shape']}}
        for p in range(NPC_GL)]
    for p in range(min(4, NPC_GL)):
        sh = {c: float((Vg[chan == c, p] ** 2).sum()) for c in ['dapi', 'tubulin', 'phalloidin', 'shape']}
        print(f'    PC{p+1} (VE {veg[p]:.2f}): ' + '  '.join(f'{k} {v:.2f}' for k, v in sh.items()))

    # ---------- [iii] autonomous vs spatial ----------
    print('\n[iii] AUTONOMOUS Z vs SPATIAL Z (redone, channel-resolved basis)')
    cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
    ga = cp['genes'].astype(str); A = cp['median_Z'].astype(float)
    ai = {g: i for i, g in enumerate(ga)}
    keep = np.array([i for i, g in enumerate(genes) if g in ai and real[i]])
    Aa = A[[ai[genes[i]] for i in keep]]; Ss = obs[keep]
    gk = genes[keep]
    smag = np.sqrt((Ss ** 2).mean(1)); amag = np.sqrt((Aa ** 2).mean(1))
    rho, p = spearmanr(smag, amag)
    print(f'  aligned {len(keep)} genes | autonomous {Aa.shape} spatial {Ss.shape}')
    print(f'  magnitude Spearman(spatial, autonomous) = {rho:+.3f} (p={p:.1e})')
    Sp = np.zeros_like(Ss)
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Ss):
        Sp[te] = Ss[te] - Ridge(alpha=100.0).fit(Aa[tr], Ss[tr]).predict(Aa[te])
    frac = 1 - Sp.var() / Ss.var()
    print(f'  cross-fit ridge autonomous -> spatial explains {100*frac:.1f}% of spatial variance')
    print(f'  => {100*(1-frac):.1f}% of the spatial signature is NOT a linear readout of own morphology')
    perch = {}
    for c in ['dapi', 'tubulin', 'phalloidin', 'shape']:
        i2 = np.where(chan == c)[0]
        f2 = 1 - Sp[:, i2].var() / Ss[:, i2].var()
        perch[c] = float(f2)
        print(f'    {c:11s} autonomous explains {100*f2:5.1f}%')
    res['auto_vs_spatial'] = dict(n=len(keep), magnitude_spearman=float(rho),
                                  ridge_frac_explained=float(frac), per_channel=perch)

    # ---------- [iv] PHATE ----------
    print('\n[iv] PHATE at the perturbation level (CORUM k-NN purity, k=10)')
    import phate
    cx = corum_map(gk)
    print(f'  {len(cx)} CORUM complexes with >=3 members among the {len(gk)} aligned genes')

    def z(M):
        return (M - M.mean(0)) / np.maximum(M.std(0), 1e-9)
    reps = {'autonomous': z(Aa), 'spatial': z(Ss),
            'combined': np.hstack([z(Aa), z(Ss)]),
            'spatial_orth': z(Sp)}
    emb = {}
    for nm, M in reps.items():
        op = phate.PHATE(n_components=2, knn=10, decay=40, n_jobs=8, verbose=0, random_state=0)
        E = op.fit_transform(M)
        emb[nm] = E
        pur, nlab = knn_purity(E, cx, gk)
        purH = knn_purity(M, cx, gk)[0]
        print(f'  {nm:14s} PHATE CORUM purity {pur:.4f} | in full feature space {purH:.4f} (n={nlab})')
        res.setdefault('phate', {})[nm] = dict(purity_phate=float(pur), purity_fullspace=float(purH),
                                               n_labelled=int(nlab))
    # random baseline
    rng = np.random.default_rng(0)
    base = np.mean([knn_purity(rng.normal(size=(len(gk), 2)), cx, gk)[0] for _ in range(5)])
    print(f'  {"random":14s} PHATE CORUM purity {base:.4f}  <- chance')
    res['phate']['random_baseline'] = float(base)

    np.savez(f'{OUT}/embed.npz', genes=gk, **{f'phate_{k}': v for k, v in emb.items()},
             spatial=Ss, autonomous=Aa, spatial_orth=Sp, feats=CH, chan=chan)
    json.dump(res, open(f'{OUT}/hits.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/hits.json and {OUT}/embed.npz')


if __name__ == '__main__':
    main()
