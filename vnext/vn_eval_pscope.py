"""vNext -- the seven-arm CORUM/STRING evaluation, on PERISCOPE.

Same protocol as vn_eval.py (complex-disjoint folds, S_perp fitted on training genes only,
co-embedding weight tuned inside training folds only, query-gene bootstrap, degree-matched
negatives), applied to a genome-wide screen in two cell lines.

WHAT DIFFERS FROM FUNK, and why:

  * The gene vocabulary is the dataset's own (20,422 HeLa / 20,393 A549), not Funk's 5,050.
  * A_g is the PERISCOPE per-gene Cell Painting profile.  For HeLa this is the pre-existing
    cp_profile_HeLa.npz; for A549 it was built with the SHIPPED cp_profile() function from
    periscope/p19_eval.py so the two cell lines get an identical recipe.  Building it any other
    way would confound cell line with profile construction.
  * O_g and the S_perp conditioning set are derived from the dataset's own pair counts, since the
    Funk patch index does not apply.

usage:  vn_eval_pscope.py <HeLa|A549> [outdir] [nfold]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/mnt/SPATIAL/step16')
sys.path.insert(0, '/home/unix/hni/QPROF')
import vn_common as C
import vn_signature as G
import vn_eval as E
from vendored_stats import paired_bootstrap, holm, BOOT_SEED

PS = '/mnt/PERISCOPE/vnext'
NB, NCH, NPC = C.NB, C.NCH, C.NPC


def cp_path(ds):
    for p in (f'{PS}/cp_profile_{ds}.npz', f'/mnt/PERISCOPE/step19rich/cp_profile_{ds}.npz'):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'no CP profile for {ds}')


def organisation(n_band):
    """Coverage / exposure summary standing in for the Funk clone-organisation block."""
    return np.column_stack([
        np.log1p(n_band[:, 0]), np.log1p(n_band.sum(1)),
        np.log1p(n_band[:, 0]) - np.log1p(np.maximum(n_band[:, 2], 1))])


def main():
    ds = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else PS
    nfold = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    z = np.load(f'{PS}/perm_{ds}_marginal_block.npz', allow_pickle=True)
    Z = np.nan_to_num(z['Z']); n_band = z['n_band']; names = z['genes'].astype(str)
    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    ge = np.array([b * NCH + f for b in range(NB) for f in range(NPC, NCH)])
    Sph, Sge = Z[:, ph], Z[:, ge]

    c = np.load(cp_path(ds), allow_pickle=True)
    cg = c['genes'].astype(str)
    assert (cg == names).all(), f'{ds}: CP profile gene order differs from the permutation output'
    A_full = np.nan_to_num(c['CP'].astype(np.float64))
    hasA = np.isfinite(A_full).all(1) & (c['den'] > 0)

    import re
    orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in names])
    ntc = np.array([('nontargeting' in g.lower()) for g in names])
    adm = n_band[:, 0] >= C.MIN_CONTACT_PAIRS
    universe = np.flatnonzero(adm & ~orm & ~ntc & hasA)
    C.log(f'[eval {ds}] {len(universe)} genes (admitted, non-OR, non-NTC, with a CP profile) '
          f'of {len(names)}')

    A = A_full[universe]; S = Sph[universe]
    O = np.column_stack([organisation(n_band)[universe], Sge[universe]])
    Cond = np.column_stack([A, organisation(n_band)[universe]])

    fold = E.complex_folds(universe, nfold, names=names)
    C.log(f'[eval {ds}] complex-disjoint folds: {np.bincount(fold).tolist()}')

    adjs = {}
    for gt in E.GTS:
        p = E.GT + gt + '.tsv'
        if os.path.exists(p):
            adjs[gt] = E.adjacency(p, universe, names=names)

    rng = np.random.default_rng(BOOT_SEED)
    ARMS = ('A', 'S', 'A+S', 'Sperp', 'A+Sperp', 'A+O', 'A+S+O')
    per = {a: {gt: [] for gt in adjs} for a in ARMS}
    dm = {a: {gt: [] for gt in adjs} for a in ARMS}
    chosen = {a: [] for a in ('A+S', 'A+Sperp', 'A+O', 'A+S+O')}

    for f in range(nfold):
        tr = fold != f; te = fold == f
        Sperp = G.residualise_on_train(S, Cond, tr)
        An, Sn, Spn, On = G.prep(A), G.prep(S), G.prep(Sperp), G.prep(O)

        def tune(base, other):
            best, bw = -np.inf, E.WGRID[0]
            gtk = 'corum_pairs_all_human_inlib' if 'corum_pairs_all_human_inlib' in adjs \
                else list(adjs)[0]
            for w in E.WGRID:
                r = E.retrieval(E.coembed(base, other, w), adjs[gtk], tr)
                if r is not None and r['ap'].mean() > best:
                    best, bw = r['ap'].mean(), w
            return bw

        wAS = tune(An, Sn); wASp = tune(An, Spn); wAO = tune(An, On)
        SOn = G.prep(np.hstack([S, O])); wASO = tune(An, SOn)
        chosen['A+S'].append(wAS); chosen['A+Sperp'].append(wASp)
        chosen['A+O'].append(wAO); chosen['A+S+O'].append(wASO)

        arms = {'A': An, 'S': Sn, 'Sperp': Spn,
                'A+S': E.coembed(An, Sn, wAS), 'A+Sperp': E.coembed(An, Spn, wASp),
                'A+O': E.coembed(An, On, wAO), 'A+S+O': E.coembed(An, SOn, wASO)}
        for gt, adj in adjs.items():
            for a, X in arms.items():
                r = E.retrieval(X, adj, te)
                if r is None:
                    continue
                per[a][gt].append(r)
                dm[a][gt].append(E.degree_matched_auc(X, adj, te, rng))
        C.log(f'   fold {f}: w(A+S)={wAS} w(A+Sperp)={wASp} [{time.time()-t0:.0f}s]')

    res = {}
    for gt in adjs:
        pooled = {a: np.concatenate([r['ap'] for r in per[a][gt]]) for a in ARMS if per[a][gt]}
        if 'A' not in pooled:
            continue
        res[gt] = {}
        for a in pooled:
            r = per[a][gt]
            res[gt][a] = dict(
                mAP=float(pooled[a].mean()),
                P10=float(np.concatenate([x['p10'] for x in r]).mean()),
                AUC=float(np.nanmean(np.concatenate([x['auc'] for x in r]))),
                degree_matched_AUC=float(np.nanmean(dm[a][gt])),
                n_query=int(len(pooled[a])))
        pv = {}
        for a in pooled:
            if a == 'A':
                continue
            d = paired_bootstrap(pooled[a] - pooled['A'], np.random.default_rng(BOOT_SEED))
            res[gt][a].update(delta_mAP=d['mean_diff'], ci=[d['ci_lo'], d['ci_hi']])
            pv[a] = d['p']
        hp = holm(pv)
        for a in pv:
            res[gt][a]['p_holm'] = hp[a]['p_holm']
            res[gt][a]['reject'] = bool(hp[a]['reject_at_0.05'])

    out = dict(dataset=ds, perm=f'perm_{ds}_marginal_block.npz', n_genes=int(len(universe)),
               nfold=nfold, fold_sizes=np.bincount(fold).tolist(),
               cp_profile=cp_path(ds), chosen_weights=chosen,
               causal_grade='design-calibrated spatial response', results=res)
    C.jdump(out, f'{outdir}/eval_{ds}.json')
    C.log(f'[eval {ds}] wrote {outdir}/eval_{ds}.json [{time.time()-t0:.0f}s]')

    hdr = list(ARMS)
    print(f"\n{ds}  {'prior':<32}" + ''.join(f'{h:>9}' for h in hdr))
    for gt, d in res.items():
        print(f"{'':6}{gt:<32}" + ''.join(f"{d[h]['mAP']:>9.4f}" if h in d else f"{'-':>9}"
                                          for h in hdr))
    for a in ('A+S', 'A+Sperp', 'A+O'):
        n = sum(1 for gt in res if res[gt].get(a, {}).get('reject')
                and res[gt][a]['delta_mAP'] > 0)
        print(f'  significant POSITIVE {a} vs A: {n}/{len(res)}')


if __name__ == '__main__':
    main()
