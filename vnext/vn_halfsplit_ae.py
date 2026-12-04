"""vNext -- split-half gene signatures in the AUTOENCODER's non-linear basis.

The noise-whitened readout beats the PC readout by ~38% on the raw 202 features.  The question
that decides the learned arm is whether the autoencoder's non-linear basis adds anything ON TOP of
that, so the AE has to be evaluated the same way -- which needs its own split-half signatures, not
just a pooled one.

One forward pass per well (the AE is a single model trained on every cell without labels, so no
cross-fitting is required and no fold bases can misalign).  Emits S0/S1 in AE space, from which
both the plain AE signature (S0+S1)/2 and its whitened version follow.

usage: vn_halfsplit_ae.py
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep

GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
torch.set_num_threads(int(os.environ.get('NTHREAD', '10')))
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
plates = C.plates()


class AE(nn.Module):
    def __init__(self, nin, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nin, 512), nn.GELU(),
                                 nn.Linear(512, 256), nn.GELU(), nn.Linear(256, d))
        self.dec = nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                 nn.Linear(256, 512), nn.GELU(), nn.Linear(512, nin))


ck = torch.load('/mnt/SPATIAL/vnext/dl_enc2/ae2.pt', map_location='cpu', weights_only=False)
D = int(ck['dim'])
ae = AE(NF, D); ae.load_state_dict(ck['sd']); ae.eval()
mu_, sd_ = ck['mu'].astype(np.float64), ck['std'].astype(np.float64)
C.log(f'AE basis D={D}')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


U = [np.zeros((NU, 1, D), np.float32) for _ in range(2)]
W = [np.zeros(NU) for _ in range(2)]
t0 = time.time()
for w in C.wells():
    grp = int(GROUP[plates.index(C.plate_of(w))])
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, alt, band, _ = Q.edges(w)
    deg = np.bincount(ego[band == 0], minlength=R.shape[0]).astype(float)
    R = partial1(R, deg, tile)
    with torch.no_grad():
        Z = np.concatenate([ae.enc(torch.from_numpy(((R[i:i + 262144] - mu_) / sd_)
                                                    .astype(np.float32))).numpy()
                            for i in range(0, len(R), 262144)]).astype(np.float64)
    del R
    Z = partial1(prep(Z, tile), deg, tile)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(Z), U[grp], 1)
    W[grp] += np.bincount(gp, minlength=NU)
    del Z
    C.log(f'   aehalf[{grp}] {w} [{time.time()-t0:.0f}s]')

S = []
for h in range(2):
    U2 = np.ascontiguousarray(U[h].reshape(NU, D).astype(np.float64))
    Sg = np.zeros((NG, D)); n = np.zeros(NG)
    K.patch_to_gene(UG, U2, Sg); K.patch_to_gene_count(UG, W[h], n)
    S.append(Sg / np.maximum(n, 1)[:, None]); del U2
n0 = np.zeros(NG); n1 = np.zeros(NG)
K.patch_to_gene_count(UG, W[0], n0); K.patch_to_gene_count(UG, W[1], n1)
np.savez('/mnt/SPATIAL/vnext/halfsplit_ae.npz', genes=genes, S0=S[0], S1=S[1], n0=n0, n1=n1, dim=D)
C.log('wrote halfsplit_ae.npz')
