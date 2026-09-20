"""ASK 1, broadened: multiple ground truths AND multiple analysis types.

Retrieval mAP alone can be misled by a few very-well-connected genes, and it only asks about
ranking.  Four complementary readouts are computed for every arm x ground truth:

  mAP        mean average precision           ranking quality over the whole list
  P@10       precision in the top 10          what a user actually looks at
  AUC        per-query Mann-Whitney AUC       rank separation, insensitive to list length
  ARI        adjusted Rand index vs CORUM     do CLUSTERS agree, not just neighbour rankings

Ground truths: CORUM (filtered / all) and STRING at three cutoffs, plus STRING split by evidence
channel.  The channel split is the point of care: text-mining and database edges are partly derived
from the same literature that defines complexes, so agreement there is partly circular.  The
EXPERIMENTAL channel is the most independent prior available in this setup.
"""
import os, sys, json, csv
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16'); sys.path.insert(0, '/home/unix/hni/QPROF')
import s16_lib as L
from vendored_stats import paired_bootstrap, holm, BOOT_SEED

GT = '/mnt/QPROF/groundtruth/'
OUT = '/mnt/SPATIAL/step19'
NB, NPC = 3, 40
BLOCKS = {'A_bands': (0, NB * NPC), 'B_hetero': (NB * NPC, NB * NPC + NPC),
          'C_moderation': (NB * NPC + NPC, NB * NPC + 2 * NPC),
          'D_selforg': (NB * NPC + 2 * NPC, NB * NPC + 2 * NPC + 4)}
GTS = ['corum_pairs_filtered_inlib', 'corum_pairs_all_human_inlib',
       'string_700_inlib', 'string_900_inlib', 'string_950_inlib',
       'stringch_experimental_inlib', 'stringch_database_inlib',
       'stringch_coexpression_inlib', 'stringch_textmining_inlib']


def metrics(C, q, A):
    """mAP, P@10 and per-query AUC from one similarity matrix."""
    n = C.shape[1]
    ap = L.ap_fast(C, q, A)
    p10 = np.empty(len(q)); auc = np.empty(len(q))
    for i, g in enumerate(q):
        s = C[g].copy(); s[g] = -np.inf
        o = np.argsort(-s, kind='stable')
        hit = A[i][o]
        p10[i] = hit[:10].mean()
        npos = hit.sum(); nneg = len(hit) - 1 - npos
        if npos == 0 or nneg == 0:
            auc[i] = np.nan; continue
        ranks = np.empty(len(o)); ranks[o] = np.arange(len(o))
        rpos = ranks[A[i]].sum()
        auc[i] = 1.0 - (rpos - npos * (npos - 1) / 2) / (npos * nneg)
    return ap, p10, auc


def corum_labels(genes):
    """Discrete complex assignment for ARI: each gene -> its largest CORUM complex."""
    gi = {g: i for i, g in enumerate(genes)}
    lab = -np.ones(len(genes), int); size = np.zeros(len(genes))
    with open(GT + 'corum_complexes_filtered.tsv') as fh:
        for k, r in enumerate(csv.DictReader(fh, delimiter='\t')):
            mem = [gi[g] for g in r['genes'].split(';') if g in gi]
            for m in mem:
                if len(mem) > size[m]:
                    lab[m] = k; size[m] = len(mem)
    return lab


def main():
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    enc = np.load(sys.argv[1] if len(sys.argv) > 1 else f'{OUT}/encoding.npz')
    Z = np.nan_to_num(enc['Z'])
    qg = L.qgenes(); r = L.spatial_row_index(qg); ok = r >= 0
    Zq = np.zeros((len(qg), Z.shape[1])); Zq[ok] = Z[r[ok]]
    CP = np.nan_to_num(L.cp_cache()['median_Z'].astype(np.float64))
    prep = lambda X: L.blockprep(X / L.mad_scale(X), 'rn')
    CPn, SPn = prep(CP), prep(Zq)
    perm = np.random.default_rng(BOOT_SEED).permutation(len(qg))

    arms = {'CP_only': CPn, 'SPATIAL_only': SPn, 'SPATIAL_permuted': prep(Zq[perm]),
            'CP+SPATIAL_w0.10': L.coembed(CPn, SPn, 0.10),
            'CP+SPATIAL_w0.20': L.coembed(CPn, SPn, 0.20)}
    for b, (s, t) in BLOCKS.items():
        arms['SPATIAL_' + b] = prep(Zq[:, s:t])
    COS = {k: L.cos(v) for k, v in arms.items()}

    lab = corum_labels(qg); has = lab >= 0
    K = len(set(lab[has]))
    print(f'genes {len(qg)}  arms {len(arms)}  ARI target: {has.sum()} genes in {K} CORUM complexes\n',
          flush=True)

    res = {}
    for gt in GTS:
        p = GT + gt + '.tsv'
        if not os.path.exists(p):
            print(f'  (missing {gt})'); continue
        adj = L.load_gt(p, {g: i for i, g in enumerate(qg)})
        if len(adj) < 50:
            continue
        q, A = L.adj_matrix(adj, len(qg))
        print(f'=== {gt}  ({len(q)} query genes) ===', flush=True)
        store = {}
        for name, C in COS.items():
            ap, p10, auc = metrics(C, q, A)
            store[name] = ap
            res.setdefault(gt, {})[name] = dict(
                mAP=float(ap.mean()), P10=float(p10.mean()), AUC=float(np.nanmean(auc)))
            print(f'  {name:22s} mAP {ap.mean():.4f}  P@10 {p10.mean():.4f}  '
                  f'AUC {np.nanmean(auc):.4f}', flush=True)
        pv = {k: paired_bootstrap(store[k] - store['CP_only'],
                                  np.random.default_rng(BOOT_SEED))['p']
              for k in store if k != 'CP_only'}
        hp = holm(pv)
        for k in pv:
            d = paired_bootstrap(store[k] - store['CP_only'], np.random.default_rng(BOOT_SEED))
            res[gt][k]['delta_mAP'] = d['mean_diff']
            res[gt][k]['ci'] = [d['ci_lo'], d['ci_hi']]
            res[gt][k]['p_holm'] = hp[k]['p_holm']
            res[gt][k]['reject'] = bool(hp[k]['reject_at_0.05'])
        json.dump(res, open(f'{OUT}/eval2.json', 'w'), indent=1)

    print('\n=== ARI / NMI: agglomerative clustering vs CORUM complexes ===', flush=True)
    ari = {}
    for name, M in arms.items():
        cl = AgglomerativeClustering(n_clusters=K, metric='cosine', linkage='average'
                                     ).fit_predict(M[has])
        ari[name] = dict(ARI=float(adjusted_rand_score(lab[has], cl)),
                         NMI=float(normalized_mutual_info_score(lab[has], cl)))
        print(f'  {name:22s} ARI {ari[name]["ARI"]:.4f}  NMI {ari[name]["NMI"]:.4f}', flush=True)
    json.dump(dict(pairwise=res, clustering=ari), open(f'{OUT}/eval2.json', 'w'), indent=1)
    print('\nwrote', f'{OUT}/eval2.json')


if __name__ == '__main__':
    main()
