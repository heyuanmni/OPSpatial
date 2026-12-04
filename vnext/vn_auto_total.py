"""vNext -- the autonomous profile computed BOTH ways: total and geometry-conditioned.

fullfeat['auto'] is the mean of partial1(prep(M, tile), band-0 degree, tile) -- i.e. tile-centred
AND degree-partialled. Degree-partialling is correct for the NEIGHBOUR estimator, where contact
degree is a confounder (more contacts -> more exposure, and degree tracks local density). It is
not obviously correct for a gene's OWN phenotype, where degree is plausibly a MEDIATOR: the
perturbation changes how cells pack, and packing changes the measured morphology. Partialling a
mediator removes real autonomous signal.

So this recomputes the gene-level autonomous profile with the degree step OMITTED (A_total) beside
the current one (A_cond), through an otherwise identical path, so the concordance analysis can be
re-run against the total phenotype.

usage: vn_auto_total.py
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


Atot = np.zeros((NU, NF)); Acon = np.zeros((NU, NF)); Nown = np.zeros(NU)
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, _alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=R.shape[0]).astype(float)
    Rc = partial1(R, deg, tile)
    gp = (pat + lo).astype(np.int64)
    for dest, X in ((Atot, R), (Acon, Rc)):
        dest += np.stack([np.bincount(gp, weights=X[:, c], minlength=NU) for c in range(NF)], 1)
    Nown += np.bincount(gp, minlength=NU)
    C.log(f'   auto {w} [{time.time()-t0:.0f}s]')

out = {}
for nm, Aown in (('total', Atot), ('cond', Acon)):
    Ag = Aown / np.maximum(Nown, 1)[:, None]
    S2 = np.zeros((NG, NF)); ng = np.zeros(NG)
    K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2)
    K.patch_to_gene_count(UG, Nown, ng)
    out[nm] = S2 / np.maximum(ng, 1)[:, None]
np.savez('/mnt/SPATIAL/vnext/auto_total.npz', genes=genes, feats=np.array(FE),
         auto_total=out['total'], auto_cond=out['cond'], n_cells=Nown)
F = np.load('/mnt/SPATIAL/vnext/fullfeat.npz', allow_pickle=True)
r = np.corrcoef(out['cond'].ravel(), np.asarray(F['auto'], float).ravel())[0, 1]
print(f'\nreproduction check: my A_cond vs fullfeat["auto"]  r = {r:+.6f}')
rr = np.corrcoef(out['total'].ravel(), out['cond'].ravel())[0, 1]
print(f'A_total vs A_cond                                   r = {rr:+.6f}')
print('wrote /mnt/SPATIAL/vnext/auto_total.npz')
