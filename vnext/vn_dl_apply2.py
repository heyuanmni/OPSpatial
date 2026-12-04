"""vNext -- apply the curation-free learned readouts to every cell, in ONE pass over the wells.

Emits vn_fullfeat-shaped artefacts (genes x D `obs` spatial, genes x D `auto` autonomous) so each
arm drops into the existing mAP harness unchanged.

GENE-DISJOINT APPLICATION.  Gene g's signature is built ONLY from the fold model that never
trained on g: for each fold k the estimator consumes edges whose donor gene lies in fold k, scored
by model k.  The autonomous profile of g likewise uses model fold(g).  So no gene is ever scored
by a model that saw it.

Predictions are produced for EVERY cell in the well before tile-centring and degree-partialling,
not just the cells that fold k happens to need.  Centring on a fold-specific subpopulation would
give each fold its own column scaling, and since mAP compares genes ACROSS folds that would
distort exactly the quantity being measured.

usage: vn_dl_apply2.py [arms] [nperm]      arms: comma list of donor,perm,ae
"""
import os, sys, time, glob
import numpy as np, pyarrow.parquet as pq
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_fitness import patch_cells

ARMS = (sys.argv[1] if len(sys.argv) > 1 else 'donor,perm,ae').split(',')
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ENC = '/mnt/SPATIAL/vnext/dl_enc2'
CACHE2 = '/mnt/SPATIAL/vnext/dl_cache2'
DC, HID, NFOLD = 16, 96, 5
torch.set_num_threads(int(os.environ.get('NTHREAD', '30')))

META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)
B = np.load(f'{CACHE2}/_basis.npz', allow_pickle=True)
gfold = B['gfold'].astype(np.int64)
assert list(B['feats'].astype(str)) == FE, 'feature order drift'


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


class AE(nn.Module):
    """Must mirror vn_dl_ae2.py exactly: wide trunk, NO LayerNorm (which stripped per-cell scale
    and made the first version reconstruct 1.66x worse than PCA)."""
    def __init__(self, nin, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nin, 512), nn.GELU(),
                                 nn.Linear(512, 256), nn.GELU(), nn.Linear(256, d))
        self.dec = nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                 nn.Linear(256, 512), nn.GELU(), nn.Linear(512, nin))


def load_sup(arm):
    M = {}
    for f in sorted(glob.glob(f'{ENC}/enc2_{arm}_f*.pt')):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        gr = [(n, np.asarray(ix)) for n, ix in ck['groups']]
        m = Encoder(gr, int(ck['nout'])); m.load_state_dict(ck['sd']); m.eval()
        M[int(f.rsplit('_f', 1)[1].split('.')[0])] = (m, ck['mu'], ck['std'], int(ck['nout']))
    return M


def load_ae():
    ck = torch.load(f'{ENC}/ae2.pt', map_location='cpu', weights_only=False)
    m = AE(NF, int(ck['dim'])); m.load_state_dict(ck['sd']); m.eval()
    return m, ck['mu'], ck['std'], int(ck['dim'])


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def fwd(m, X, mu, sd, bs=262144):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(((X[i:i + bs] - mu) / sd).astype(np.float32))
            out.append((m.enc(x) if isinstance(m, AE) else m(x)).numpy())
    return np.concatenate(out).astype(np.float64)


SUP = {a: load_sup(a) for a in ARMS if a != 'ae'}
AEM = load_ae() if 'ae' in ARMS else None
DIM = {a: SUP[a][0][3] for a in SUP}
if AEM:
    DIM['ae'] = AEM[3]
C.log(f'arms {ARMS} dims {DIM}  ({sum(len(v) for v in SUP.values())} fold models)')

U = {a: np.zeros((NU, 1, DIM[a]), np.float32) for a in ARMS}
AW = {a: np.zeros((NU, DIM[a])) for a in ARMS}
W = np.zeros(NU); Nown = np.zeros(NU)
Gram = np.zeros((NF, NF)); ncell = 0
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
    M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    R = prep(M, tile); del M, t
    ego, alt, band, _ = Q.edges(w)
    n = R.shape[0]
    deg = np.bincount(ego[band == 0], minlength=n).astype(float)
    R = partial1(R, deg, tile)
    Gram += R.T @ R; ncell += n

    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]
    gp = (pat[a] + lo).astype(np.int64)
    dgen = UG[gp]
    gp_own = (pat + lo).astype(np.int64)
    own_gene = UG[gp_own]
    W += np.bincount(gp, minlength=NU)
    Nown += np.bincount(gp_own, minlength=NU)

    for arm in ARMS:
        if arm == 'ae':
            m, mu, sd, d = AEM
            Z = partial1(prep(fwd(m, R, mu, sd), tile), deg, tile)
            K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                              np.ascontiguousarray(Z), U[arm], 1)
            AW[arm] += np.stack([np.bincount(gp_own, weights=Z[:, c], minlength=NU)
                                 for c in range(d)], 1)
            continue
        d = DIM[arm]
        P = np.zeros((n, d))          # each cell filled by the fold that did NOT train on its gene
        Pe = np.zeros((n, d))         # per-fold prediction used for that fold's edges
        for f_, (m, mu, sd, _) in SUP[arm].items():
            Pf = partial1(prep(fwd(m, R, mu, sd), tile), deg, tile)
            sel = gfold[dgen] == f_
            if sel.any():
                Pe[:] = 0.0
                rec = np.unique(e[sel]); Pe[rec] = Pf[rec]
                K.edge_accumulate(e[sel], gp[sel], np.zeros(int(sel.sum()), np.int64),
                                  np.ones(int(sel.sum())), np.ascontiguousarray(Pe), U[arm], 1)
            om = gfold[own_gene] == f_
            if om.any():
                P[om] = Pf[om]
            del Pf
        AW[arm] += np.stack([np.bincount(gp_own, weights=P[:, c], minlength=NU)
                             for c in range(d)], 1)
    del R
    C.log(f'   apply2 {w} [{time.time()-t0:.0f}s]')

pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')
for arm in ARMS:
    d = DIM[arm]
    U2 = np.ascontiguousarray(U[arm].reshape(NU, d).astype(np.float64))

    def stat(lab):
        S = np.zeros((NG, d)); nn_ = np.zeros(NG)
        K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, nn_)
        return S / np.maximum(nn_, 1)[:, None], nn_

    obs, nobs = stat(UG)
    Z = np.zeros_like(obs)
    if NPERM > 0:
        rng = np.random.default_rng(C.SEED_PERM_STRAT + 31337)
        acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
        for i in range(NPERM):
            key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
            o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
            e_, _ = stat(lp); acc += e_; acc2 += e_ * e_
        mu_ = acc / NPERM; sd_ = np.sqrt(np.maximum(acc2 / NPERM - mu_ * mu_, 1e-300))
        Z = (obs - mu_) / sd_
    Ag = AW[arm] / np.maximum(Nown, 1)[:, None]
    S2 = np.zeros((NG, d)); ng = np.zeros(NG)
    K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2); K.patch_to_gene_count(UG, Nown, ng)
    np.savez(f'/mnt/SPATIAL/vnext/dl2_sig_{arm}.npz', genes=genes, obs=obs, Z=Z, n=nobs,
             auto=S2 / np.maximum(ng, 1)[:, None], gfold=gfold, dim=d,
             gram=Gram / max(ncell - 1, 1), ncell=ncell)
    C.log(f'wrote dl2_sig_{arm}.npz (D={d})')
