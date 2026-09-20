"""Two embeddings, one question: do the spatial hits form coherent groups, and where do those
groups sit in the cell-autonomous (CellProfiler) space?

  PANEL 1  UMAP of the 204-dim SPATIAL encoding, over the genes with a significant A/B/C call.
           Clustered with Leiden-style agglomerative clustering on the cosine metric.
  PANEL 2  UMAP of the 473-dim CP median profile, over ALL admitted genes, with the spatial hits
           overlaid and coloured by the cluster they were assigned in panel 1.

Both UMAPs are fit on cosine distance over the same standardisation used for retrieval
(robust-z per column, then row-normalised) so the geometry is comparable to the mAP numbers.
"""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, '/mnt/SPATIAL/step16'); sys.path.insert(0, '/home/unix/hni/QPROF')
import s16_lib as L
import umap
from sklearn.cluster import AgglomerativeClustering
from scipy.stats import norm

OUT = '/mnt/SPATIAL/step19'
NB, NPC = 3, 40
ABC = slice(0, NB * NPC + 2 * NPC)          # blocks A, B, C (D excluded: fitness-confounded)
SEED = 19

enc = np.load(f'{OUT}/encoding.npz')
Z = np.nan_to_num(enc['Z']); n = enc['n_band']
GEN = np.load('/mnt/SPATIAL/step3/genes.npy', allow_pickle=True).astype(str)
import re
ORI = np.array([i for i, g in enumerate(GEN) if re.match(r'^OR\d+[A-Z]\d*$', g)])
NTI = int(np.flatnonzero(GEN == 'nontargeting')[0])
adm = n[:, 0] >= 50
real = adm.copy(); real[ORI] = False; real[NTI] = False
zb = norm.isf(0.05 / (2 * real.sum() * Z.shape[1]))
hit = real & (np.abs(Z[:, ABC]) > zb).any(1)
print(f'admitted {real.sum()}  A/B/C hits {hit.sum()}  threshold |z|>{zb:.3f}', flush=True)

prep = lambda X: L.blockprep(X / L.mad_scale(X), 'rn')

# ---- panel 1: spatial space, hits only ----
S = prep(Z[hit][:, ABC])
u1 = umap.UMAP(n_neighbors=15, min_dist=0.25, metric='cosine', random_state=SEED).fit_transform(S)
# Spherical k-means: rows are already L2-normalised by blockprep('rn'), so Euclidean k-means on
# them IS cosine k-means.  Average-linkage agglomerative was tried first and produced degenerate
# clusters (13/7/113/3/1/2/238/16) -- two giants and four near-singletons, which is what
# average linkage does on a space with one dominant direction.
from sklearn.cluster import KMeans
K = 8
cl = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit_predict(S)
print('cluster sizes:', np.bincount(cl), flush=True)

# ---- panel 2: CP space, all admitted genes ----
qg = L.qgenes(); ridx = {g: i for i, g in enumerate(qg)}
CP = np.nan_to_num(L.cp_cache()['median_Z'].astype(np.float64))
keep = np.array([g in ridx for g in GEN]) & real
rows = np.array([ridx[g] for g in GEN[keep]])
C = prep(CP[rows])
u2 = umap.UMAP(n_neighbors=15, min_dist=0.25, metric='cosine', random_state=SEED).fit_transform(C)
print(f'CP UMAP over {keep.sum()} genes', flush=True)

hg = GEN[hit]
cmap = {g: int(c) for g, c in zip(hg, cl)}
df1 = pd.DataFrame(dict(gene=hg, x=u1[:, 0], y=u1[:, 1], cluster=cl,
                        maxz=np.abs(Z[hit][:, ABC]).max(1)))
df2 = pd.DataFrame(dict(gene=GEN[keep], x=u2[:, 0], y=u2[:, 1],
                        cluster=[cmap.get(g, -1) for g in GEN[keep]]))
df1.to_csv(f'{OUT}/umap_spatial.csv', index=False)
df2.to_csv(f'{OUT}/umap_cp.csv', index=False)
print('wrote umap_spatial.csv / umap_cp.csv')

# ---- annotate each spatial cluster by recognisable gene modules ----
FAM = {
 'actomyosin/Rho-Rac': r'^(RAC1|RHOA|CDC42|PAK\d|ROCK\d|CFL1|DSTN|WDR1|CAPZ|ARPC\d|ACTR\d|ACTB|ACTG1|MYL\d|MYH\d|MYO\d|PPP1R12|LIMK\d|MYLK|TLN\d|VCL|PXN|ZYX|FLNA|TPM\d|CORO1|FMNL|DIAPH|ANLN|ECT2|RACGAP1)',
 'adhesion/integrin':  r'^(ITGA|ITGB|CDH\d|CTNN|DSP|PKP\d|JUP|LAM[ABC]|FN1|COL\d|SDC\d|NID\d)',
 'membrane traffic':   r'^(DNM\d|CLT[CA]|AP[12]|EPS15|HIP1|SNX\d|RAB\d|VPS\d|EXOC\d|SEC\d|ARF\d|COP[AB])',
 'proteasome':         r'^(PSM|POMP|ADRM1|UCHL5)',
 'cullin-RING/ubiq':   r'^(CUL\d|RBX1|NEDD8|ARIH\d|DTL|KCTD\d|SKP\d|FBXW|FBXO|UBE2|UBA\d|DDB1|COPS\d)',
 'DNA replication':    r'^(DONSON|RRM\d|MCM\d+|TICRR|LRR1|ORC\d|POL[ADE]\d?|CDC6|CDC45|CDT1|GMNN|PCNA|PRIM\d|MTBP|MMS22L|RPA\d|FEN1|LIG1|RFC\d|GINS\d|TIMELESS|TIPIN|CLSPN)',
 'spliceosome':        r'^(SNRP|SF3|PRPF|LSM\d|EFTUD|BUD31|CRNKL|PLRG|AQR|SART|XAB2|U2AF|DHX\d|DDX\d|RBM\d)',
 'ribosome/translat.': r'^(RPL|RPS|EIF\d|EEF\d|FAU|NACA|BTF3|ABCE1)',
 'tubulin/spindle':    r'^(TUB[ABG]|KIF\d|MAD\d|BUB\d|TTK|CENP|NDC80|NUF2|PLK\d|AURK|STMN1|CKAP\d|KATN)',
}
import re as _re
d1 = pd.read_csv(f'{OUT}/umap_spatial.csv')
zb_ = zb
blk = {}
for c in sorted(d1.cluster.unique()):
    sub = d1[d1.cluster == c]
    # which block dominates this cluster?
    idx = np.array([int(np.flatnonzero(GEN == g)[0]) for g in sub.gene])
    a = np.abs(Z[idx][:, 0:NB*NPC]).max(1)
    b = np.abs(Z[idx][:, NB*NPC:NB*NPC+NPC]).max(1)
    cc = np.abs(Z[idx][:, NB*NPC+NPC:NB*NPC+2*NPC]).max(1)
    dom = ['A', 'B', 'C'][int(np.argmax([(a > zb_).mean(), (b > zb_).mean(), (cc > zb_).mean()]))]
    mods = []
    for fam, pat in FAM.items():
        m = [g for g in sub.gene if _re.match(pat, g)]
        if len(m) >= 3:
            mods.append(f'{fam} ({len(m)})')
    blk[int(c)] = dict(n=int(len(sub)), dominant_block=dom, modules=mods,
                       top=sub.nlargest(6, 'maxz').gene.tolist())
    print(f"cluster {c}: n={len(sub):3d}  dominant={dom}  {'; '.join(mods) if mods else '(no module >=3)'}")
    print(f"           top: {', '.join(blk[int(c)]['top'])}")
json.dump(blk, open(f'{OUT}/umap_clusters.json', 'w'), indent=1)
