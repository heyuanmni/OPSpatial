"""vNext -- training cache for a learned readout with NO curated labels.

Replaces the hand-written module regexes of vn_dl_cache.py, which were unusable for two reasons:
proteasome/ribosome/spliceosome ARE CORUM complexes, so supervising on them leaked the answer key
into the CORUM retrieval metric; and the gene lists were drawn from this screen's own results, so
nothing about them transfers.

Supervision here comes from the screen's design instead of from a curator:

    target_i  =  mean over i's different-guide contact donors j of  A_{gene(j)}

projected onto the top-20 PCs of the gene-level AUTONOMOUS profile matrix.  Those 20 axes are
data-derived modules -- each is a direction along which many genes act -- so they do the job the
hand-written lists were doing, without anyone choosing which genes matter.  The recipe needs only
(a) cell features, (b) perturbation identity, (c) a contact graph, so it ports unchanged to any
pooled screen, PERISCOPE included.

GENE-DISJOINT FOLDS.  Genes are split into 5 folds by a deterministic hash.  Each row carries a
5-bit mask of which gene-folds its donors fall in; a row is eligible to TRAIN in fold k only if
bit k is clear, so no training target ever contains a held-out gene.  Retrieval is then scored on
held-out genes only.

The permuted arm reuses the REAL fold mask for row selection, so the two arms are compared on
identical rows; its target is built from donor genes shuffled within tile.

Artefact: /mnt/SPATIAL/vnext/dl_cache2/{well}.npz
usage: vn_dl_cache2.py [rows_per_well] [npc]
"""
import os, sys, time, hashlib
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
from vn_shared import prep

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 80000
NPC = int(sys.argv[2]) if len(sys.argv) > 2 else 20
NFOLD = 5
OUT = '/mnt/SPATIAL/vnext/dl_cache2'
os.makedirs(OUT, exist_ok=True)
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes()); NG = len(genes)

# ---- target basis: top-20 PCs of the gene-level autonomous profile, fit once ----
FF = np.load('/mnt/SPATIAL/vnext/fullfeat.npz', allow_pickle=True)
assert list(FF['feats'].astype(str)) == FE, 'feature order drift vs fullfeat.npz'
import re as _re
A = np.asarray(FF['auto'], np.float64)
orm = np.array([bool(_re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
realg = ~orm & ~ntc & (FF['n'] > 200)
A = A - A[orm].mean(0, keepdims=True)                 # OR-referenced, as everywhere else
mu_t = A[realg].mean(0)
_, sv, Vt = np.linalg.svd(A[realg] - mu_t, full_matrices=False)
V = Vt[:NPC].T                                         # 202 x NPC, fixed for every fold
APC = (A - mu_t) @ V                                   # NG x NPC donor target profiles
APC /= np.maximum(APC[realg].std(0, keepdims=True), 1e-9)
ve = float((sv[:NPC] ** 2).sum() / (sv ** 2).sum())
print(f'{len(FE)} features | target = {NPC} autonomous PCs ({100*ve:.1f}% of gene-profile variance)',
      flush=True)

# ---- deterministic gene -> fold assignment ----
gfold = np.array([int(hashlib.md5(g.encode()).hexdigest()[:8], 16) % NFOLD for g in genes], np.int8)
print('genes per fold:', np.bincount(gfold, minlength=NFOLD), flush=True)
np.savez(f'{OUT}/_basis.npz', V=V, mu_t=mu_t, APC=APC, genes=genes, gfold=gfold,
         feats=np.array(FE), realg=realg, npc=NPC, ve=ve)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


I = C.idx(); UG = I['UG'].astype(np.int64)
rng = np.random.default_rng(777)
t0 = time.time(); tot = 0
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M
    ego, alt, band, _ = Q.edges(w)
    n = R.shape[0]
    deg = np.bincount(ego[band == 0], minlength=n).astype(float)
    R = partial1(R, deg, tile)

    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]
    gene_of_cell = UG[pat + lo]
    dg = gene_of_cell[a]                                  # donor gene per edge

    ndon = np.bincount(e, minlength=n).astype(np.float64)
    T = np.stack([np.bincount(e, weights=APC[dg, c], minlength=n) for c in range(NPC)], 1)
    T /= np.maximum(ndon, 1)[:, None]

    # which gene-folds does each recipient's donor set touch
    fmask = np.zeros(n, np.uint8)
    for f in range(NFOLD):
        hit = gfold[dg] == f
        if hit.any():
            fmask[np.unique(e[hit])] |= np.uint8(1 << f)

    # permuted arm: shuffle donor gene labels within tile
    pg = dg.copy()
    for tt in np.unique(tile[a]):
        s = np.where(tile[a] == tt)[0]
        pg[s] = dg[s][rng.permutation(len(s))]
    Tp = np.stack([np.bincount(e, weights=APC[pg, c], minlength=n) for c in range(NPC)], 1)
    Tp /= np.maximum(ndon, 1)[:, None]

    # up to 4 donor gene ids per recipient, -1 padded: lets an aggregation-aware objective group
    # recipients by the gene they are touching without a second pass over the graph
    MAXD = 4
    dg4 = np.full((n, MAXD), -1, np.int32); pg4 = np.full((n, MAXD), -1, np.int32)
    o_ = np.argsort(e, kind='stable'); es = e[o_]
    if len(es):
        first = np.flatnonzero(np.r_[True, es[1:] != es[:-1]])
        rank = np.arange(len(es)) - np.repeat(first, np.diff(np.r_[first, len(es)]))
        s_ = rank < MAXD
        dg4[es[s_], rank[s_]] = dg[o_][s_]
        pg4[es[s_], rank[s_]] = pg[o_][s_]

    ok = np.where(ndon >= 1)[0]
    if len(ok) > CAP:
        ok = rng.choice(ok, CAP, replace=False)
    np.savez(f'{OUT}/{w}.npz', X=R[ok].astype(np.float32), T=T[ok].astype(np.float32),
             Tperm=Tp[ok].astype(np.float32), ndon=ndon[ok].astype(np.float32),
             fmask=fmask[ok], deg=deg[ok].astype(np.float32),
             gene=gene_of_cell[ok].astype(np.int32), patch=(pat[ok] + lo).astype(np.int32),
             dgene=dg4[ok], dgene_perm=pg4[ok],
             plate=np.int8(C.plates().index(C.plate_of(w))))
    tot += len(ok)
    C.log(f'   cache2 {w} n={n} kept={len(ok)} med_ndon={np.median(ndon[ok]):.0f} '
          f'|T|={np.linalg.norm(T[ok],axis=1).mean():.3f} [{time.time()-t0:.0f}s]')
print(f'\ntotal {tot:,} rows in {OUT}')
