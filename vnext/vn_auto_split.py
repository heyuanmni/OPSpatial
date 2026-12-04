"""vNext -- plate-group split-half of the AUTONOMOUS profile, so it can be whitened like the spatial one.

The comparison behind "spatial adds nothing to autonomous" has been asymmetric in its statistical
treatment. The spatial signature gets a variance-aware readout -- whitening by its own noise
covariance W = cov(S0-S1)/2, which needs the plate-group split-half and is worth +36% (0.0397 PCA
-> 0.0539 whitened). The autonomous profile gets PC truncation on the mean only, because no
split-half of it was ever built, so there was no W_A to whiten with.

That asymmetry happens to FAVOUR the arm the project rejected -- spatial got the better readout and
still did not add -- but it leaves the autonomous bar untested, and if whitening lifts autonomous
the way it lifted spatial, the bar moves and the additivity comparison has to be redone with both
arms treated identically.

Emits the split for BOTH the conditioned and the total profile, so the symmetric comparison can be
run either way.

usage: vn_auto_split.py
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep

META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
GM = np.array([0, 0, 0, 0, 1, 1, 1, 1])          # the dataset's own plate-group split
I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
genes = np.array(C.genes()); NG = len(genes)
print(f'{NF} features | {NU} patches | {NG} genes', flush=True)


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


acc = {(v, g): np.zeros((NU, NF)) for v in ('total', 'cond') for g in (0, 1)}
cnt = {g: np.zeros(NU) for g in (0, 1)}
# WITHIN-GENE SECOND MOMENTS, pooled at cell level and split by plate group.
# The mean profile asks whether a perturbation SHIFTS the phenotype; this asks whether it
# WIDENS it. Nothing in the project has used dispersion, so a perturbation that increases
# cell-to-cell heterogeneity without moving the mean is invisible to every number so far.
gsum = {g: np.zeros((NG, NF)) for g in (0, 1)}
gsq = {g: np.zeros((NG, NF)) for g in (0, 1)}
gn = {g: np.zeros(NG) for g in (0, 1)}
t0 = time.time()
for w in C.wells():
    grp = int(GM[C.plates().index(C.plate_of(w))])
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, _a, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=R.shape[0]).astype(float)
    Rc = partial1(R, deg, tile)
    gp = (pat + lo).astype(np.int64)
    for v, X in (('total', R), ('cond', Rc)):
        acc[(v, grp)] += np.stack([np.bincount(gp, weights=X[:, c], minlength=NU)
                                   for c in range(NF)], 1)
    cnt[grp] += np.bincount(gp, minlength=NU)
    og = UG[gp]                                   # this cell's own gene
    gn[grp] += np.bincount(og, minlength=NG)
    for c in range(NF):
        gsum[grp][:, c] += np.bincount(og, weights=Rc[:, c], minlength=NG)
        gsq[grp][:, c] += np.bincount(og, weights=Rc[:, c] ** 2, minlength=NG)
    C.log(f'   split {w} grp={grp} [{time.time()-t0:.0f}s]')

out = {}
for v in ('total', 'cond'):
    for g in (0, 1):
        Ag = acc[(v, g)] / np.maximum(cnt[g], 1)[:, None]
        S2 = np.zeros((NG, NF)); n = np.zeros(NG)
        K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2)
        K.patch_to_gene_count(UG, cnt[g], n)
        out[f'auto_{v}_{g}'] = S2 / np.maximum(n, 1)[:, None]
        out[f'n_{v}_{g}'] = n
for g in (0, 1):
    n = np.maximum(gn[g], 1)[:, None]
    m = gsum[g] / n
    out[f'var_{g}'] = np.maximum(gsq[g] / n - m * m, 0.0)     # within-gene variance per feature
    out[f'nvar_{g}'] = gn[g]
np.savez('/mnt/SPATIAL/vnext/auto_split.npz', genes=genes, feats=np.array(FE), **out)
for v in ('total', 'cond'):
    a0, a1 = out[f'auto_{v}_0'], out[f'auto_{v}_1']
    print(f'{v}: split-half r = {np.corrcoef(a0.ravel(), a1.ravel())[0,1]:+.4f}')
print('wrote /mnt/SPATIAL/vnext/auto_split.npz')
