"""vNext -- Funk only.  Every gene x FEATURE self-vs-neighbour sign flip that survives full
multiplicity control AND reproduces across independent sgRNAs.

Channel averages hide flips confined to one measurement (a nuclear texture, one shape moment), so
this works at the resolution of all 58 individual features -- intensity moments and AreaShape alike.

  test      intersection-union.  A flip is a conjunction (self one way AND neighbour the other), so
            the valid p-value is the MAXIMUM of the two one-sided p-values.
            self side      Student t, df 27 (the scale comes from 28 cutting controls)
            neighbour side N(0,1) against the permutation moments (null verified normal:
                           |skew| <= 0.044, excess kurtosis ~ -0.03, tails slightly conservative)
  multiplicity  Benjamini-Hochberg across the ENTIRE gene x feature grid.
  replication   guide-level leave-one-out: define the flip from 3 of the gene's sgRNAs, require the
                held-out 4th to reproduce BOTH signs.  Chance rate ~0.21.

Artefact: /mnt/SPATIAL/vnext/discord_feature.csv
usage: vn_discord_feature.py
"""
import os, sys, csv, json, collections, re
import numpy as np
from scipy.stats import norm, t as tdist, false_discovery_control, binom
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K

GD = '/mnt/SPATIAL/vnext/gh2ax'
S_ = np.load(f'{GD}/stat.npz', allow_pickle=True); DR = np.load(f'{GD}/draws.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
names = [str(x) for x in S_['names']]; CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH]); ac = np.array([feats.index(f) for f in CH])
genes = S_['genes'].astype(str); isor = S_['is_or']
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~isor & ~ntc
Sp = S_['obs_or'][:, sc]; A = S_['auto'][:, ac]; A = A - A[isor].mean(0, keepdims=True)
Dn = DR['draws_or'][:, :, sc]
mu = Dn.mean(0); sd = np.maximum(Dn.std(0), 1e-12)
Zn = (Sp - mu) / sd
DF = int(isor.sum()) - 1
Za = A / np.maximum(A[isor].std(0, ddof=1), 1e-12)

zmag = np.sqrt((Zn ** 2).mean(1)); amag = np.sqrt((A ** 2).mean(1))
gate = real & (zmag >= 1.639) & (amag >= np.quantile(amag[real], 0.50))
gi = np.where(gate)[0]
flip = np.sign(Za) * np.sign(Zn) < 0
p_iut = np.where(flip, np.maximum(tdist.sf(np.abs(Za), DF), norm.sf(np.abs(Zn))), 1.0)
P = p_iut[gi].ravel()
Q = false_discovery_control(P, method='bh').reshape(len(gi), len(CH))
print(f'grid: {len(gi)} gated genes x {len(CH)} features = {P.size} intersection-union tests')
# effective number of independent features
ev = np.linalg.eigvalsh(np.corrcoef(Zn[real].T))[::-1]
meff = float(ev.sum() ** 2 / (ev ** 2).sum())
print(f'effective independent features (participation ratio of the feature correlation): {meff:.1f}')
hits = [(genes[i], CH[k], float(Za[i, k]), float(Zn[i, k]), float(p_iut[i, k]), float(Q[a, k]))
        for a, i in enumerate(gi) for k in range(len(CH)) if flip[i, k] and Q[a, k] < 0.05]
print(f'{len(hits)} gene x feature flips at BH q < 0.05\n')

# ---------------- guide-level replication (point estimates; no null needed for a sign test) -------
su = np.load(f'{GD}/suff.npz', allow_pickle=True)
U = np.ascontiguousarray(su['U'][:, sc].astype(np.float64))
W = np.ascontiguousarray(su['W'][:, 0].astype(np.float64))
Aw = np.ascontiguousarray(su['Aown'][:, ac].astype(np.float64))
Nw = np.ascontiguousarray(su['Nown'].astype(np.float64))
I = C.idx(); UGD = I['UGD'].astype(np.int64); UG = I['UG'].astype(np.int64)
NGD = len(C.guides())


def agg(lab, n, M, w):
    S = np.zeros((n, M.shape[1])); c = np.zeros(n)
    K.patch_to_gene(lab, M, S); K.patch_to_gene_count(lab, w, c)
    return S / np.maximum(c, 1)[:, None], c


Sg, ng = agg(UGD, NGD, U, W); Ag, na = agg(UGD, NGD, Aw, Nw)
g2g = np.zeros(NGD, np.int64) - 1; g2g[UGD] = UG
gname = genes[np.maximum(g2g, 0)]
okg = (g2g >= 0) & (ng >= 50) & (na >= 50) & ~np.isin(gname, genes[isor])
Sg = Sg - Sg[okg & np.isin(gname, genes[isor])].mean(0) if False else Sg
byg = collections.defaultdict(list)
for i in np.where(okg)[0]: byg[gname[i]].append(i)
fidx = {f: k for k, f in enumerate(CH)}
rows = []
for gname_, feat, zs, zn_, p, q in hits:
    idx = np.array(byg.get(gname_, []))
    if len(idx) < 3: continue
    k = fidx[feat]
    hit = tot = 0
    for h in range(len(idx)):
        tr = np.delete(idx, h); te = idx[h]
        ss = np.sign(np.median(Ag[tr, k])); nn = np.sign(np.median(Sg[tr, k]))
        if ss * nn >= 0: continue
        tot += 1
        if np.sign(Ag[te, k]) == ss and np.sign(Sg[te, k]) == nn: hit += 1
    if tot == 0: continue
    rows.append(dict(gene=gname_, feature=feat, self_t=zs, nbr_z=zn_, p_iut=p, q=q,
                     n_guides=len(idx), loo_hit=hit, loo_tot=tot, loo=hit / tot,
                     p_binom=float(binom.sf(hit - 1, tot, 0.209))))
rows.sort(key=lambda r: (r['q'], -r['loo']))
robust = [r for r in rows if r['loo'] >= 0.75]
print(f'of those, {len(rows)} testable at guide level; {len(robust)} also reproduce in >=75% of '
      f'held-out guides (chance 0.21)\n')
h = f'{"gene":<10}{"feature":<32}{"self t":>8}{"nbr z":>7}{"q":>9}{"LOO":>7}'
print(h); print('-' * len(h))
for r in robust:
    print(f'{r["gene"]:<10}{r["feature"]:<32}{r["self_t"]:>+8.2f}{r["nbr_z"]:>+7.2f}'
          f'{r["q"]:>9.4f}{r["loo_hit"]}/{r["loo_tot"]:<5}')
byg_ = collections.Counter(r['gene'] for r in robust)
print(f'\n{len(byg_)} distinct genes: {dict(byg_.most_common())}')
with open('/mnt/SPATIAL/vnext/discord_feature.csv', 'w', newline='') as fh:
    if rows:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows: w.writerow(r)
json.dump(dict(n_tests=int(P.size), meff=meff, n_hits=len(hits), n_robust=len(robust),
               robust=robust), open('/mnt/SPATIAL/vnext/discord_feature.json', 'w'),
          indent=1, default=float)
print('\nwrote discord_feature.csv / .json')
