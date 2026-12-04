"""vNext -- CORUM benchmark re-implemented to mirror Makino et al., "Supervised Contrastive Block
Disentanglement" (arXiv:2502.07281), Appendix A.3.

Their protocol, on the same Funk et al. (2022) OPS dataset we use:

  1. average cell embeddings -> sgRNA -> gene
  2. SUBTRACT THE NON-TARGETING CONTROL embedding
  3. standardise so each component has mean zero and unit variance across genes
  4. discard genes absent from CORUM
  5. cosine similarity for every gene pair = the prediction that they share a complex
  6. binarise at percentile thresholds i in {80..100}: the i'th percentile is the upper threshold
     and the (100-i)'th the lower one; precision/recall at each i gives the PR curve -> AUPRC

Ours differs in all of 2, 3, 4, 5/6. This runs the factorial so each choice is attributable
rather than bundled.

ONE SUBSTANTIVE CONFLICT, surfaced not silently adopted: step 2 references to non-targeting
controls. NTC guides do not cut, so an NTC-referenced profile leaves the double-strand-break
response in every targeting gene's signature; this project references OR cutting controls
precisely to subtract it. Both are computed below.

usage: vn_scbd_corum.py
"""
import sys, re, json, csv, itertools
import numpy as np
from sklearn.metrics import average_precision_score

VN = '/mnt/SPATIAL/vnext'
GT = '/mnt/QPROF/groundtruth/'
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
S = np.load(f'{VN}/auto_split.npz', allow_pickle=True)
genes = F['genes'].astype(str)
assert (genes == S['genes'].astype(str)).all()
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
print(f'{len(genes)} genes | {orm.sum()} OR controls | {ntc.sum()} NTC row\n')

# ---- blocks -----------------------------------------------------------------
LV = 0.5*(np.log(np.asarray(S['var_0'], float)+1e-6) + np.log(np.asarray(S['var_1'], float)+1e-6))
BLOCKS = {'AUTONOMOUS': np.asarray(F['auto'], float),
          'SPATIAL':    np.asarray(F['obs'],  float),
          'DISPERSION': LV}


def corum_pairs(path, gsub):
    """unordered same-complex pairs restricted to gsub"""
    idx = {g: i for i, g in enumerate(gsub)}
    P = set()
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter='\t'):
            a, b = r['gene_a'], r['gene_b']
            if a in idx and b in idx:
                i, j = idx[a], idx[b]
                if i != j:
                    P.add((min(i, j), max(i, j)))
    return P


def auprc_scbd(cosv, y):
    """their percentile sweep: i in {80..100}, i'th pct upper AND (100-i)'th pct lower threshold.
       The sentence is garbled in the paper; the two readings are computed separately."""
    out = {}
    for tag, two_sided in (('scbd_2sided', True), ('scbd_1sided', False)):
        pr = []
        for i in range(80, 101):
            hi = np.percentile(cosv, i)
            pred = (cosv >= hi) if not two_sided else ((cosv >= hi) | (cosv <= np.percentile(cosv, 100-i)))
            tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
            p = tp/max(tp+fp, 1); r = tp/max(tp+fn, 1)
            pr.append((r, p))
        pr = sorted(pr)
        rs = np.array([a for a, _ in pr]); ps = np.array([b for _, b in pr])
        out[tag] = float(np.trapezoid(ps, rs)) if len(set(rs)) > 1 else 0.0
    return out


def ap_per_gene_map(Cm, adj):
    """our incumbent metric, for the bridge"""
    q = sorted(adj); ap = []
    for g in q:
        s = Cm[g].copy(); s[g] = -np.inf
        o = np.argsort(-s, kind='stable')
        hit = np.isin(o, list(adj[g]))
        cum = np.cumsum(hit); k = np.flatnonzero(hit)
        ap.append((cum[k]/(k+1)).mean() if len(k) else 0.0)
    return float(np.mean(ap))


rows = []
for gtname, gtpath in (('CORUM_all', GT+'corum_pairs_all_human_inlib.tsv'),
                       ('CORUM_filtered', GT+'corum_pairs_filtered_inlib.tsv')):
    for bname, B in BLOCKS.items():
        for refname in ('NTC (paper)', 'OR (ours)'):
            ref = B[ntc].mean(0, keepdims=True) if refname.startswith('NTC') else B[orm].mean(0, keepdims=True)
            X = B - ref
            for dim in (202, 64):
                # gene pool: targeting genes only, then CORUM-annotated only (their step 4)
                base = ~ntc & ~orm if refname.startswith('OR') else ~ntc
                gsub_idx = np.where(base)[0]
                Xs = X[gsub_idx]
                if dim < Xs.shape[1]:
                    Xc = Xs - Xs.mean(0)
                    _u, _s, Vt = np.linalg.svd(Xc, full_matrices=False)
                    Xs = Xc @ Vt[:dim].T
                # their step 3: each component mean 0, unit variance
                Xs = (Xs - Xs.mean(0)) / np.maximum(Xs.std(0), 1e-12)
                gs = genes[gsub_idx]
                P = corum_pairs(gtpath, gs)
                inc = sorted({i for p in P for i in p})          # their step 4
                remap = {g: k for k, g in enumerate(inc)}
                Xi = Xs[inc]; gi = gs[inc]
                Cn = Xi/np.maximum(np.linalg.norm(Xi, axis=1, keepdims=True), 1e-30)
                Cm = Cn @ Cn.T
                iu = np.triu_indices(len(inc), 1)
                cosv = Cm[iu]
                pos = {(remap[a], remap[b]) for a, b in P}
                y = np.fromiter(((i, j) in pos for i, j in zip(*iu)), bool, len(cosv)).astype(int)
                a = auprc_scbd(cosv, y)
                ap_std = float(average_precision_score(y, cosv))
                adj = {}
                for i, j in pos:
                    adj.setdefault(i, set()).add(j); adj.setdefault(j, set()).add(i)
                mp = ap_per_gene_map(Cm, adj)
                rows.append(dict(gt=gtname, block=bname, ref=refname, dim=dim,
                                 n_genes=len(inc), n_pairs=len(P), pos_rate=float(y.mean()),
                                 auprc_std=ap_std, mAP=mp, **a))
                print(f'{gtname:15s}{bname:12s}{refname:12s}d={dim:<4d}'
                      f'genes={len(inc):5d} pairs={len(P):6d} posrate={y.mean():.4f}  '
                      f'AUPRC={ap_std:.4f}  scbd1={a["scbd_1sided"]:.4f} '
                      f'scbd2={a["scbd_2sided"]:.4f}  mAP={mp:.4f}', flush=True)
json.dump(rows, open(f'{VN}/scbd_corum.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/scbd_corum.json')
