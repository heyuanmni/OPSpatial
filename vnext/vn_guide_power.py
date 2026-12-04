"""vNext -- is the neighbour estimator powered at GUIDE level, not just gene level?

Gene-level significance can be produced by one strong reagent. The reagent-specificity control is
whether independent guides against the same gene agree, which requires the statistic to carry
signal at guide level at all. This measures that directly:

  n per guide          how many contact edges support a single sgRNA's signature
  within-gene cosine   agreement between independent guides against the SAME gene
  between-gene cosine  the same quantity for guides against DIFFERENT genes (the null)
  split-half           each guide's signature computed separately in the two plate groups, so
                       reliability can be measured without any gene-level pooling

usage: vn_guide_power.py
"""
import glob, re, json
import numpy as np

VN = '/mnt/SPATIAL/vnext'
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
B = np.load(f'{VN}/dl_cache2/_basis.npz', allow_pickle=True)
genes = B['genes'].astype(str); FE = [str(x) for x in B['feats']]
NG, NF = len(genes), len(FE)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])

files = sorted(glob.glob(f'{VN}/full_cache/*.npz'))
gmax = 0
for f in files:
    z = np.load(f); gmax = max(gmax, int(z['gid'].max())); del z
NGU = gmax + 1
print(f'{NGU:,} guide ids | {NG} genes | {NF} features', flush=True)

S = [np.zeros((NGU, NF), np.float32) for _ in range(2)]
W = [np.zeros(NGU) for _ in range(2)]
gene_of_guide = np.full(NGU, -1, np.int64)
for f in files:
    z = np.load(f)
    grp = int(GROUP[int(z['plate'])])
    X = z['X'].astype(np.float32)
    own = z['own_gene'].astype(np.int64); gid = z['gid'].astype(np.int64); diff = z['diff']
    e = z['ego'].astype(np.int64)[diff]; a = z['alt'].astype(np.int64)[diff]
    dgu = gid[a]                                  # donor GUIDE
    gene_of_guide[dgu] = own[a]
    R = X[e].astype(np.float64)
    for c in range(NF):
        S[grp][:, c] += np.bincount(dgu, weights=R[:, c], minlength=NGU).astype(np.float32)
    W[grp] += np.bincount(dgu, minlength=NGU)
    del z, X, R
G0 = S[0] / np.maximum(W[0], 1)[:, None]
G1 = S[1] / np.maximum(W[1], 1)[:, None]
n0, n1 = W[0], W[1]
ok_or = (gene_of_guide >= 0) & orm[np.maximum(gene_of_guide, 0)]
G0 -= G0[ok_or].mean(0, keepdims=True); G1 -= G1[ok_or].mean(0, keepdims=True)
M = (G0 * n0[:, None] + G1 * n1[:, None]) / np.maximum(n0 + n1, 1)[:, None]
n = n0 + n1
np.savez(f'{VN}/guide_power.npz', G0=G0, G1=G1, n0=n0, n1=n1, M=M,
         gene_of_guide=gene_of_guide, genes=genes, feats=np.array(FE))

real = (gene_of_guide >= 0) & ~orm[np.maximum(gene_of_guide, 0)] & (n >= 50) & (n0 >= 20) & (n1 >= 20)
print(f'\nguides with >=50 edges and >=20 in each plate group: {int(real.sum()):,}')
print(f'edges per guide: median {np.median(n[real]):.0f}  q10 {np.percentile(n[real],10):.0f}'
      f'  q90 {np.percentile(n[real],90):.0f}')
gl = gene_of_guide[real]
u, c = np.unique(gl, return_counts=True)
print(f'genes with >=2 usable guides: {(c>=2).sum():,} of {len(u):,}')


def cos(A, Bm):
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Bm = Bm / np.maximum(np.linalg.norm(Bm, axis=1, keepdims=True), 1e-12)
    return (A * Bm).sum(1)


idx = np.where(real)[0]
# (1) split-half reliability of a SINGLE guide: does one guide reproduce itself across batches?
r_self = cos(G0[idx], G1[idx])
print(f'\n[1] single-guide split-half cosine (same guide, independent plate groups):'
      f' mean {r_self.mean():+.4f}')

# (2) within-gene, between-guide agreement -- the reagent-specificity quantity
rng = np.random.default_rng(3)
pairs_in, pairs_out = [], []
by = {}
for i in idx:
    by.setdefault(int(gene_of_guide[i]), []).append(i)
for g, v in by.items():
    if len(v) < 2:
        continue
    for x in range(len(v)):
        for y in range(x + 1, len(v)):
            pairs_in.append((v[x], v[y]))
pairs_in = np.array(pairs_in)
pi = cos(M[pairs_in[:, 0]], M[pairs_in[:, 1]])
opp = rng.choice(idx, (len(pairs_in), 2))
keep = gene_of_guide[opp[:, 0]] != gene_of_guide[opp[:, 1]]
po = cos(M[opp[keep, 0]], M[opp[keep, 1]])
print(f'[2] guide-pair cosine   SAME gene  {pi.mean():+.4f}  (n={len(pi):,} pairs)')
print(f'                        DIFF gene  {po.mean():+.4f}  (n={len(po):,} pairs)')
sep = (pi.mean() - po.mean()) / np.sqrt(0.5 * (pi.var() + po.var()))
print(f'                        separation d = {sep:+.3f}')
auc = float((pi[:, None] > rng.choice(po, (1, min(2000, len(po))))).mean())
print(f'                        AUC(same > diff) = {auc:.4f}   (0.5 = no guide-level signal)')
json.dump(dict(n_guides=int(real.sum()), median_edges=float(np.median(n[real])),
               self_split_half=float(r_self.mean()), within_gene=float(pi.mean()),
               between_gene=float(po.mean()), cohen_d=float(sep), auc=auc),
          open(f'{VN}/guide_power.json', 'w'), indent=1)
print(f'\nwrote {VN}/guide_power.npz and .json')
