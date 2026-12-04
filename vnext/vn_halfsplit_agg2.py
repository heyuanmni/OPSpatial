"""vNext -- split-half signatures for the aggregation-aware arm, the last live learned candidate.

agg2 is the only supervised arm whose training metric cleared its own null (split-half reliability
1.696 real vs 1.021 permuted).  Whether that converts into retrieval is a separate question, and it
has to be asked the same way everything else was: split-half signatures, noise whitening, rank
swept, gene-disjoint scoring.

Gene-disjoint application is preserved: for each fold k the estimator consumes only edges whose
donor gene lies in fold k, scored by the model that never trained on it.

usage: vn_halfsplit_agg2.py [arm]
"""
import os, sys, time, glob
import numpy as np, pyarrow.parquet as pq
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep

ARM = sys.argv[1] if len(sys.argv) > 1 else 'agg2'
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
DC, HID = 16, 96
torch.set_num_threads(int(os.environ.get('NTHREAD', '10')))
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
plates = C.plates()
gfold = np.load('/mnt/SPATIAL/vnext/dl_cache2/_basis.npz', allow_pickle=True)['gfold'].astype(np.int64)


class Encoder(nn.Module):
    def __init__(self, groups, nout):
        super().__init__()
        self.groups = groups
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(), nn.Linear(HID, DC))
            for _, ix in groups])
        D = DC * len(groups)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
                                  nn.Linear(128, nout))

    def forward(self, x):
        return self.head(torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1))


M_ = {}
for f in sorted(glob.glob(f'/mnt/SPATIAL/vnext/dl_enc2/enc2_{ARM}_f*.pt')):
    ck = torch.load(f, map_location='cpu', weights_only=False)
    gr = [(n, np.asarray(ix)) for n, ix in ck['groups']]
    m = Encoder(gr, int(ck['nout'])); m.load_state_dict(ck['sd']); m.eval()
    M_[int(f.rsplit('_f', 1)[1].split('.')[0])] = (m, ck['mu'], ck['std'], int(ck['nout']))
assert M_, f'no encoders for {ARM}'
D = M_[sorted(M_)[0]][3]
C.log(f'{ARM}: {len(M_)} fold models, D={D}')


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
    Mx = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(Mx, tile); del Mx, t
    ego, alt, band, _ = Q.edges(w)
    n = R.shape[0]
    deg = np.bincount(ego[band == 0], minlength=n).astype(float)
    R = partial1(R, deg, tile)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    dgen = UG[gp]
    W[grp] += np.bincount(gp, minlength=NU)
    for f_, (m, mu, sd, _) in M_.items():
        sel = gfold[dgen] == f_
        if not sel.any():
            continue
        with torch.no_grad():
            P = np.concatenate([m(torch.from_numpy(((R[i:i + 262144] - mu) / sd).astype(np.float32))).numpy()
                                for i in range(0, len(R), 262144)]).astype(np.float64)
        P = partial1(prep(P, tile), deg, tile)
        Pe = np.zeros((n, D)); rec = np.unique(e[sel]); Pe[rec] = P[rec]
        K.edge_accumulate(e[sel], gp[sel], np.zeros(int(sel.sum()), np.int64),
                          np.ones(int(sel.sum())), np.ascontiguousarray(Pe), U[grp], 1)
        del P, Pe
    del R
    C.log(f'   {ARM}half[{grp}] {w} [{time.time()-t0:.0f}s]')

S = []
for h in range(2):
    U2 = np.ascontiguousarray(U[h].reshape(NU, D).astype(np.float64))
    Sg = np.zeros((NG, D)); nn_ = np.zeros(NG)
    K.patch_to_gene(UG, U2, Sg); K.patch_to_gene_count(UG, W[h], nn_)
    S.append(Sg / np.maximum(nn_, 1)[:, None]); del U2
n0 = np.zeros(NG); n1 = np.zeros(NG)
K.patch_to_gene_count(UG, W[0], n0); K.patch_to_gene_count(UG, W[1], n1)
np.savez(f'/mnt/SPATIAL/vnext/halfsplit_{ARM}.npz', genes=genes, S0=S[0], S1=S[1],
         n0=n0, n1=n1, dim=D)
C.log(f'wrote halfsplit_{ARM}.npz')
