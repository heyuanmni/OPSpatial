"""vNext -- CORUM/STRING evaluation of the seven required feature arms.

    1 A            autonomous only (the baseline's CP profile)
    2 S            vNext spatial only
    3 A + S        co-embedded
    4 S_perp       spatial, orthogonalised to autonomous + coverage/fitness/clonality
    5 A + S_perp   THE ARM THAT MATTERS
    6 A + O        diagnostic: does clone organisation alone explain any gain
    7 A + S + O    diagnostic

SAFEGUARDS, all of which the baseline evaluation lacked:

  * COMPLEX-DISJOINT folds.  A CORUM complex lives entirely in one fold, so a gene can never be
    retrieved by a partner that trained the residualisation.  Gene-disjoint alone is not enough:
    with gene-level splitting the two halves of one complex land in different folds and the fold
    boundary itself becomes informative.
  * S_perp is fitted on TRAINING genes inside each fold and applied to held-out genes.
  * Feature scaling and the co-embedding weight are tuned INSIDE training folds only.
  * Identical preprocessing and identical similarity for every arm.
  * Bootstrap at the QUERY-GENE level, never at the individual pair level -- pair-level
    resampling treats the ~10^2 pairs a hub gene contributes as independent and collapses the
    standard error.
  * A separate pair-classification AUC with DEGREE-MATCHED negatives, because raw retrieval
    rewards simply ranking hub genes highly.

usage:  vn_eval.py <perm_npz> [outdir] [nfold]
"""
import os, sys, csv, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '/mnt/SPATIAL/step16')
sys.path.insert(0, '/home/unix/hni/QPROF')
import vn_common as C
import vn_signature as G
import s16_lib as L
from vendored_stats import paired_bootstrap, holm, BOOT_SEED

GT = '/mnt/QPROF/groundtruth/'
GTS = ['corum_pairs_filtered_inlib', 'corum_pairs_all_human_inlib',
       'string_700_inlib', 'string_900_inlib', 'string_950_inlib',
       'stringch_experimental_inlib', 'stringch_database_inlib',
       'stringch_coexpression_inlib', 'stringch_textmining_inlib']
WGRID = [0.05, 0.10, 0.20, 0.30, 0.50]


def complex_folds(genes_idx, nfold, seed=C.SEED_EVALFOLD, names=None):
    """Assign every gene a fold such that each CORUM complex is wholly inside one fold."""
    names = C.genes() if names is None else names
    gi = {names[g]: k for k, g in enumerate(genes_idx)}
    comps = []
    with open(GT + 'corum_complexes_filtered.tsv') as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            mem = [gi[g] for g in r['genes'].split(';') if g in gi]
            if mem:
                comps.append(sorted(set(mem)))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(comps))
    fold = np.full(len(genes_idx), -1, int)
    load = np.zeros(nfold)
    for ci in order:                       # greedy: whole complex to the lightest fold
        mem = [m for m in comps[ci] if fold[m] < 0]
        if not mem:
            continue
        f = int(np.argmin(load))
        fold[mem] = f; load[f] += len(mem)
    free = np.flatnonzero(fold < 0)        # genes in no complex: spread evenly
    fold[free] = rng.permutation(len(free)) % nfold
    return fold


def adjacency(path, genes_idx, names=None):
    names = C.genes() if names is None else names
    gi = {names[g]: k for k, g in enumerate(genes_idx)}
    n = len(genes_idx)
    adj = [[] for _ in range(n)]
    seen = set()
    with open(path) as fh:
        rd = csv.reader(fh, delimiter='\t'); next(rd, None)
        for row in rd:
            if len(row) < 2:
                continue
            a, b = gi.get(row[0], -1), gi.get(row[1], -1)
            if a < 0 or b < 0 or a == b:
                continue
            k = (min(a, b), max(a, b))
            if k in seen:
                continue
            seen.add(k)
            adj[a].append(b); adj[b].append(a)
    return adj


def retrieval(Xn, adj, sub):
    """mAP, P@10 and per-query AUC restricted to the gene subset `sub` (a boolean mask)."""
    idx = np.flatnonzero(sub)
    pos = {g: [p for p in adj[g] if sub[p]] for g in idx}
    q = [g for g in idx if len(pos[g]) > 0]
    if len(q) < 20:
        return None
    loc = {g: k for k, g in enumerate(idx)}
    M = Xn[idx]
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-30)
    Cs = M @ M.T
    np.fill_diagonal(Cs, -np.inf)
    ap = np.empty(len(q)); p10 = np.empty(len(q)); auc = np.empty(len(q))
    for i, g in enumerate(q):
        s = Cs[loc[g]]
        o = np.argsort(-s, kind='stable')
        hit = np.zeros(len(idx), bool)
        hit[[loc[p] for p in pos[g]]] = True
        h = hit[o]
        h = h[np.isfinite(s[o])]
        cum = np.cumsum(h)
        ranks = np.flatnonzero(h) + 1
        ap[i] = (cum[h] / ranks).mean() if len(ranks) else 0.0
        p10[i] = h[:10].mean()
        npos = h.sum(); nneg = len(h) - npos
        if npos == 0 or nneg == 0:
            auc[i] = np.nan
        else:
            # h is already in descending-similarity order, so flatnonzero(h) gives the 0-based
            # ranks of the positives directly -- Mann-Whitney AUC from the rank sum.
            rpos = np.flatnonzero(h).sum()
            auc[i] = 1.0 - (rpos - npos * (npos - 1) / 2) / (npos * nneg)
    return dict(ap=ap, p10=p10, auc=auc, q=np.array(q))


def degree_matched_auc(Xn, adj, sub, rng, nneg_per_pos=1):
    """Pair-classification AUC where each positive pair is matched to a negative pair whose
    endpoints have similar prior degree.  Without this, a method that merely ranks hub genes
    highly scores well for the wrong reason."""
    idx = np.flatnonzero(sub)
    loc = {g: k for k, g in enumerate(idx)}
    deg = np.array([len([p for p in adj[g] if sub[p]]) for g in idx], float)
    M = Xn[idx]; M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-30)
    pos = [(loc[a], loc[b]) for a in idx for b in adj[a] if sub[b] and loc[a] < loc[b]]
    if len(pos) < 50:
        return float('nan')
    pos = pos[:20000]
    db = np.log1p(deg)
    order = np.argsort(db)
    rank = np.empty(len(db), int); rank[order] = np.arange(len(db))
    posset = {(min(a, b), max(a, b)) for a, b in pos}
    neg = []
    for a, b in pos:
        for _ in range(nneg_per_pos):
            for _try in range(20):
                a2 = order[min(max(rank[a] + rng.integers(-25, 26), 0), len(db) - 1)]
                b2 = order[min(max(rank[b] + rng.integers(-25, 26), 0), len(db) - 1)]
                if a2 != b2 and (min(a2, b2), max(a2, b2)) not in posset:
                    neg.append((a2, b2)); break
    sp = np.array([M[a] @ M[b] for a, b in pos])
    sn = np.array([M[a] @ M[b] for a, b in neg])
    if len(sn) == 0:
        return float('nan')
    allv = np.concatenate([sp, sn])
    r = np.empty(len(allv)); r[np.argsort(allv, kind='stable')] = np.arange(len(allv))
    return float((r[:len(sp)].sum() - len(sp) * (len(sp) - 1) / 2) / (len(sp) * len(sn)))


def coembed(An, Sn, w):
    return np.hstack([np.sqrt(1 - w) * An, np.sqrt(w) * Sn])


def main():
    perm_path = sys.argv[1]
    outdir = sys.argv[2] if len(sys.argv) > 2 else C.VN_EVAL
    nfold = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    Z, n_band = G.load_perm(perm_path)
    Sph, Sge = G.split_channels(Z)
    A_full, hasA = G.build_A()
    admitted, real = C.admit(n_band[:, 0])
    universe = np.flatnonzero(real & hasA)
    C.log(f'[eval] {len(universe)} genes (admitted, non-OR, non-NTC, with a CP profile)')

    A = A_full[universe]; S = Sph[universe]; Ge = Sge[universe]
    O = G.build_O(Sge, n_band)[universe]
    Cond = G.conditioning_set(A_full, Sge, n_band)[universe]

    fold = complex_folds(universe, nfold)
    C.log(f'[eval] complex-disjoint folds: sizes {np.bincount(fold).tolist()}')

    adjs = {}
    for gt in GTS:
        p = GT + gt + '.tsv'
        if os.path.exists(p):
            adjs[gt] = adjacency(p, universe)

    rng = np.random.default_rng(BOOT_SEED)
    per_arm = {a: {gt: [] for gt in adjs} for a in
               ('A', 'S', 'A+S', 'Sperp', 'A+Sperp', 'A+O', 'A+S+O')}
    per_arm_q = {a: {gt: [] for gt in adjs} for a in per_arm}
    dm = {a: {gt: [] for gt in adjs} for a in per_arm}
    chosen_w = {a: [] for a in ('A+S', 'A+Sperp', 'A+O', 'A+S+O')}

    for f in range(nfold):
        tr = fold != f; te = fold == f
        # S_perp fitted on TRAINING genes only, applied everywhere
        Sperp = G.residualise_on_train(S, Cond, tr)
        An, Sn, Spn, On = G.prep(A), G.prep(S), G.prep(Sperp), G.prep(O)

        def tune(base, other):
            """Pick the co-embedding weight on TRAINING genes only."""
            best, bw = -np.inf, WGRID[0]
            gtk = 'corum_pairs_all_human_inlib' if 'corum_pairs_all_human_inlib' in adjs \
                else list(adjs)[0]
            for w in WGRID:
                r = retrieval(coembed(base, other, w), adjs[gtk], tr)
                if r is not None and r['ap'].mean() > best:
                    best, bw = r['ap'].mean(), w
            return bw

        w_AS = tune(An, Sn); w_ASp = tune(An, Spn); w_AO = tune(An, On)
        w_ASO = tune(An, G.prep(np.hstack([S, O])))
        chosen_w['A+S'].append(w_AS); chosen_w['A+Sperp'].append(w_ASp)
        chosen_w['A+O'].append(w_AO); chosen_w['A+S+O'].append(w_ASO)

        arms = {'A': An, 'S': Sn, 'Sperp': Spn,
                'A+S': coembed(An, Sn, w_AS),
                'A+Sperp': coembed(An, Spn, w_ASp),
                'A+O': coembed(An, On, w_AO),
                'A+S+O': coembed(An, G.prep(np.hstack([S, O])), w_ASO)}
        for gt, adj in adjs.items():
            for a, X in arms.items():
                r = retrieval(X, adj, te)
                if r is None:
                    continue
                per_arm[a][gt].append(r)
                per_arm_q[a][gt].append(r['q'])
                dm[a][gt].append(degree_matched_auc(X, adj, te, rng))
        C.log(f'   fold {f}: w(A+S)={w_AS} w(A+Sperp)={w_ASp} [{time.time()-t0:.0f}s]')

    # ---- pool folds, then bootstrap at the QUERY-GENE level ------------------------------
    res = {}
    for gt in adjs:
        res[gt] = {}
        pooled = {a: np.concatenate([r['ap'] for r in per_arm[a][gt]]) for a in per_arm
                  if per_arm[a][gt]}
        if 'A' not in pooled:
            continue
        for a in pooled:
            r = per_arm[a][gt]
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

    out = dict(perm=os.path.basename(perm_path), n_genes=int(len(universe)), nfold=nfold,
               fold_sizes=np.bincount(fold).tolist(),
               chosen_weights={k: v for k, v in chosen_w.items()},
               causal_grade='design-calibrated spatial response',
               note=('Complex-disjoint folds; S_perp fitted on training genes only; co-embedding '
                     'weight tuned inside training folds only; bootstrap at the query-gene level; '
                     'degree-matched negatives for pair classification.'),
               results=res)
    C.jdump(out, f'{outdir}/eval_{os.path.basename(perm_path)[:-4]}.json')
    C.log(f'[eval] wrote {outdir}/eval_{os.path.basename(perm_path)[:-4]}.json '
          f'[{time.time()-t0:.0f}s]')
    return out


if __name__ == '__main__':
    r = main()
    print()
    hdr = ['A', 'S', 'A+S', 'Sperp', 'A+Sperp', 'A+O', 'A+S+O']
    print(f"{'prior':<34}" + ''.join(f'{h:>10}' for h in hdr))
    for gt, d in r['results'].items():
        print(f'{gt:<34}' + ''.join(f"{d[h]['mAP']:>10.4f}" if h in d else f"{'-':>10}"
                                    for h in hdr))
