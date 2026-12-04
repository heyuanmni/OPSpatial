"""vNext -- apply the learned readout to every cell and rebuild the gene-level spatial signature.

Emits exactly the same artefact shape as vn_fullfeat.npz (genes x D `obs` spatial, genes x D `auto`
autonomous, `Z` against the clone-size-stratified null), so the learned readout drops straight into
the existing A/S grid and mAP harness with nothing else changed.

Cross-fitting is honoured at application time: a cell on plate p is embedded by the encoder whose
held-out plate WAS p, so no cell is ever embedded by a model that trained on its own plate.

The embedding is re-centred per tile and re-degree-partialled AFTER the non-linearity, because a
non-linear map does not preserve either property -- without this the estimator would be handed an
outcome that carries exactly the density confound the linear arm has removed.

Also accumulates the cell-level 202x202 Gram so a MATCHED-DIMENSION PCA baseline can be built.
Because the estimator is linear in the outcome, the gene-level signature of R@V equals
(gene-level signature of R)@V exactly, so the PCA-80 arm is obtained from vn_fullfeat's existing
output by projection -- no second estimator pass, no approximation.

usage: vn_dl_apply.py <arm: real|perm> [nperm]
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

ARM = sys.argv[1] if len(sys.argv) > 1 else 'real'
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 200
ENC = '/mnt/SPATIAL/vnext/dl_enc'
DC, HID = 16, 96
META = {'sgRNA_0','plate','tile','well','label','cell_0','i_0','j_0','site','cell_1','i_1','j_1',
        'gene_symbol_0','group_0','class_predict_0','class_predict_1','nucleus_i','nucleus_j',
        'cell_i','cell_j'}
sch = pq.ParquetFile(f'{C.BYTILE}/{C.wells()[0]}.parquet').schema_arrow
FE = [n for n, t in zip(sch.names, [str(x) for x in sch.types])
      if ('double' in t or 'float' in t or 'int' in t) and n not in META and 'bounds' not in n]
NF = len(FE)
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)


class ChannelEncoder(nn.Module):
    def __init__(self, groups, nmod):
        super().__init__()
        self.groups = groups
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(), nn.Linear(HID, DC))
            for _, ix in groups])
        D = DC * len(groups)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
                                  nn.Linear(128, nmod))

    def embed(self, x):
        return torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1)


def load_encoders():
    out = {}
    for f in sorted(glob.glob(f'{ENC}/enc_{ARM}_p*.pt')):
        ck = torch.load(f, map_location='cpu', weights_only=False)
        gr = [(n, np.asarray(ix)) for n, ix in ck['groups']]
        m = ChannelEncoder(gr, 5); m.load_state_dict(ck['sd']); m.eval()
        p = int(f.rsplit('_p', 1)[1].split('.')[0])
        out[p] = (m, ck['mu'].astype(np.float64), ck['std'].astype(np.float64), gr)
    assert out, f'no encoders in {ENC} for arm {ARM}'
    return out


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


ENCS = load_encoders()
plates = C.plates()
gr0 = ENCS[sorted(ENCS)[0]][3]
D = DC * len(gr0)
DIMS = [f'{n}_{i:02d}' for n, _ in gr0 for i in range(DC)]
C.log(f'arm={ARM}  {len(ENCS)} fold encoders  embedding D={D}  ({", ".join(n for n,_ in gr0)})')

U = np.zeros((NU, 1, D), np.float32); W = np.zeros(NU)
Aown = np.zeros((NU, D)); Nown = np.zeros(NU)
Gram = np.zeros((NF, NF)); ncell = 0
t0 = time.time()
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
    Gram += R.T @ R; ncell += len(R)

    pi = plates.index(C.plate_of(w))
    m, mu, sd, _ = ENCS[pi]                    # the fold that HELD OUT this plate
    with torch.no_grad():
        E = np.concatenate([
            m.embed(torch.from_numpy(((R[i:i + 262144] - mu) / sd).astype(np.float32))).numpy()
            for i in range(0, len(R), 262144)]).astype(np.float64)
    del R
    E = partial1(prep(E, tile), deg, tile)     # non-linearity breaks both; restore them

    gp_own = (pat + lo).astype(np.int64)
    Aown += np.stack([np.bincount(gp_own, weights=E[:, c], minlength=NU) for c in range(D)], 1)
    Nown += np.bincount(gp_own, minlength=NU)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]; gp = (pat[a] + lo).astype(np.int64)
    K.edge_accumulate(e, gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(E), U, 1)
    W += np.bincount(gp, minlength=NU)
    C.log(f'   dlapply[{ARM}] {w} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, D).astype(np.float64)); del U
pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')


def stat(lab):
    S = np.zeros((NG, D)); n = np.zeros(NG)
    K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, n)
    return S / np.maximum(n, 1)[:, None], n


obs, nobs = stat(UG)
rng = np.random.default_rng(C.SEED_PERM_STRAT + 4242)
acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
for i in range(NPERM):
    key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
    e_, _ = stat(lp); acc += e_; acc2 += e_ * e_
    if (i + 1) % 50 == 0:
        C.log(f'   perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
mu_ = acc / NPERM; sd_ = np.sqrt(np.maximum(acc2 / NPERM - mu_ * mu_, 1e-300))
Z = (obs - mu_) / sd_

Ag = Aown / np.maximum(Nown, 1)[:, None]
S2 = np.zeros((NG, D)); ng = np.zeros(NG)
K.patch_to_gene(UG, np.ascontiguousarray(Ag), S2); K.patch_to_gene_count(UG, Nown, ng)
np.savez(f'/mnt/SPATIAL/vnext/dl_sig_{ARM}.npz', genes=genes, feats=np.array(DIMS),
         obs=obs, Z=Z, n=nobs, auto=S2 / np.maximum(ng, 1)[:, None],
         gram=Gram / max(ncell - 1, 1), ncell=ncell, raw_feats=np.array(FE))
C.log(f'wrote dl_sig_{ARM}.npz  (D={D}, {ncell:,} cells)')
