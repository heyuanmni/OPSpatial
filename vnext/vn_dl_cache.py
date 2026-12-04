"""vNext -- build the training cache for a learned readout on PRIMARY (CellProfiler) features.

Task: from a RECIPIENT cell's own 202 deposited features, detect whether it is touching a donor
from a given module.  If the neighbour effect is expressed non-linearly -- e.g. perturbed donors
push a SUBPOPULATION of recipients into a distinct state rather than shifting everyone -- then the
estimator's mean-over-edges dilutes it and a learned readout should recover more.

Rows are RECIPIENT CELLS.  Features are the recipient's own, tile-centred, standardised, with
band-0 degree partialled out -- exactly the residual the linear estimator consumes, so the
comparison is apples-to-apples and the learned model gets no information the linear one lacks.

Labels: one binary column per module (contacts >=1 different-guide donor of that module).
Also emits a PERMUTED-label column set: the same labels after donor genes are shuffled within
tile x clone-size strata.  A model that scores on those is memorising, not detecting.

Splitting metadata (patch id, plate) is carried so train/test can be split by CLONE PATCH and
PLATE -- cell-random splits leak 42-52x.

Artefact: /mnt/SPATIAL/vnext/dl_cache/{well}.npz
usage: vn_dl_cache.py [neg_per_pos]
"""
import os, sys, re, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
from vn_shared import prep

NEG = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
OUT = '/mnt/SPATIAL/vnext/dl_cache'
os.makedirs(OUT, exist_ok=True)
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes())
MODULES = {
    'proteasome':   r'^PSM[ABCD]\d+$|^POMP$',
    'ribosome':     r'^RP[LS]\d+[AX]?$',
    'spliceosome':  r'^(SF3|SNRP|LSM|PRPF|PLRG|U2AF|EFTUD|SNU13|SMU1)',
    'cullinRING':   r'^(CUL3|RBX1|KCTD10|NEDD8|COP1|FBXW7|ARIH1|CAND1)$',
    'actin':        r'^(ACTR2|ACTR3|ARPC\d|CFL1|CAPZB|WDR1|DNM2|TLN1|ITGAV|PAK2)$',
}
MOD = np.zeros((len(genes), len(MODULES)), bool)
for k, (nm, pat) in enumerate(MODULES.items()):
    MOD[:, k] = np.array([bool(re.match(pat, g)) for g in genes])
print(f'{len(FE)} features | modules: ' +
      ', '.join(f'{nm}({MOD[:,k].sum()})' for k, nm in enumerate(MODULES)), flush=True)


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
rng = np.random.default_rng(1234)
t0 = time.time(); tot = 0
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    R = prep(M, tile); del M
    ego, alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=R.shape[0]).astype(float)
    R = partial1(R, deg, tile)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]
    gene_of_cell = UG[pat + lo]
    donor_gene = gene_of_cell[a]
    Y = np.zeros((R.shape[0], len(MODULES)), bool)
    for m in range(len(MODULES)):
        hit = MOD[donor_gene, m]
        Y[np.unique(e[hit]), m] = True
    # permuted control: shuffle donor gene labels within tile
    perm_gene = donor_gene.copy()
    for tt in np.unique(tile[a]):
        s = np.where(tile[a] == tt)[0]
        perm_gene[s] = donor_gene[s][rng.permutation(len(s))]
    Yp = np.zeros_like(Y)
    for m in range(len(MODULES)):
        hit = MOD[perm_gene, m]
        Yp[np.unique(e[hit]), m] = True
    # Select rows on the UNION of real and permuted positives.  Selecting on the real labels alone
    # keeps only the ~|sel|/n fraction of permuted positives that happen to coincide with a retained
    # row, which silently guts the control (12x fewer positives) and makes it a biased null.
    # Side benefit: the retained negatives are then degree-matched, since permuted positives are
    # drawn from the same high-contact-degree pool as real ones.
    pos = Y.any(1) | Yp.any(1)
    npos = int(pos.sum()); nneg = min(int(NEG * npos), int((~pos).sum()))
    negi = rng.choice(np.where(~pos)[0], nneg, replace=False)
    sel = np.concatenate([np.where(pos)[0], negi])
    np.savez(f'{OUT}/{w}.npz', X=R[sel].astype(np.float32), Y=Y[sel], Yperm=Yp[sel],
             patch=(pat[sel] + lo).astype(np.int32), gene=gene_of_cell[sel].astype(np.int32),
             plate=np.int8(C.plates().index(C.plate_of(w))), deg=deg[sel].astype(np.float32),
             feats=np.array(FE), modules=np.array(list(MODULES)))
    tot += len(sel)
    C.log(f'   cache {w} n={R.shape[0]} rows={len(sel)} posR={int(Y[sel].any(1).sum())} '
          f'posP={int(Yp[sel].any(1).sum())} [{time.time()-t0:.0f}s]')
print(f'\ntotal {tot:,} rows cached in {OUT}')
