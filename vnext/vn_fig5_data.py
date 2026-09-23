"""vNext -- Figure 5 data: band-resolved neighbour effects and the receiver axis IN THE SHARED BASIS.

Why this exists.  Results §17.7 (distance decay), §17.9 (receiver axis) and §17.10 (dose) were first
computed from `joint/suff_hard_clone.npz` and `dl/*.npz`, whose 44 columns are the X40_total outcome
(40 PCs + 4 geometry channels), and were then labelled / projected with the 44 SHARED-basis features
(`funk_shared_z.npz`: 16 shape + 14 DAPI + 14 phalloidin).  Those two 44-column spaces are unrelated,
so the channel labels in §17.7 and the `R @ loser_axis` projection in §17.9-17.10 mixed bases.  This
script recomputes all three in the shared basis, with the same exact corrections as the rest of vNext:

  * outcome: the 44 shared features, winsorised, tile-demeaned, standardised (vn_shared.prep), then
    band-wise recipient degree (label-invariant) partialled out within tile -- EXACT;
  * exposure: cross-guide edges only (hard clone mask), three micron bands;
  * null: whole patches permuted within tile x clone-size stratum (as vn_channel_hits.py).

Outputs /mnt/SPATIAL/vnext/fig5_shared_bands.npz:
  obs, mu, sd  (NG, 3, 44)  per-gene band-resolved neighbour mean, and its stratified-null mean / sd
  n            (NG, 3)      cross-guide edges per gene and band
  receiver: GI, PU, RE, DE per recipient cell (float32/int) -- recipient gene, loser-surroundedness
            (band-weighted mean donor polarity), response (R . loser_axis), cross-guide degree

usage: vn_fig5_data.py [nperm]
"""
import os, sys, time
import numpy as np
sys.argv = [sys.argv[0]] + [a for a in sys.argv[1:] if a != '--phalloidin']
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_fitness import patch_cells
from vn_shared import SHARED, prep
import vn_replhits as VR

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 100
FEATS = [a for a, b in list(SHARED) + VR._PH]
NF = len(FEATS); NB = 3
BANDW = np.array([1.0, 0.5, 0.25])
OUT = f'{C.VN}/fig5_shared_bands.npz'


def partial_multi(R, D, code):
    """Tile-centre R and the (n, k) label-invariant covariates D, then project D out of R."""
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(M):
        return M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                              for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(D)
    G = Dc.T @ Dc + 1e-9 * np.eye(D.shape[1])
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def main():
    import pyarrow.parquet as pq
    zs = np.load(f'{C.VN}/funk_shared_z.npz', allow_pickle=True)
    assert [str(x) for x in zs['feats']] == FEATS
    hp = np.load(f'{C.VN}/hit_polarity.npz', allow_pickle=True)
    polarity = hp['polarity'].astype(np.float64); axis = hp['loser_axis'].astype(np.float64)
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    NU = len(UG); NG = len(C.genes())
    U = np.zeros((NU, NB, NF), np.float32); Wt = np.zeros((NU, NB))
    GI, PU, RE, DE = [], [], [], []
    t0 = time.time()
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FEATS)
        M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FEATS])[ci]
        tile = b['tile'].astype(np.int64); n = M.shape[0]
        R = prep(M, tile)
        ego, alt, band, bb = Q.edges(w)
        gid = bb['gid'].astype(np.int64); pat = bb['pat'].astype(np.int64)
        D = np.stack([np.bincount(ego[band == k], minlength=n) for k in range(NB)], 1).astype(np.float64)
        R = partial_multi(R, D, tile)
        lo, hi = C.well_slice(w)
        k = gid[ego] != gid[alt]
        e, a, bd = ego[k], alt[k], band[k].astype(np.int64)
        gp = (pat[a] + lo).astype(np.int64)
        K.edge_accumulate(e, gp, bd, np.ones(len(e)), np.ascontiguousarray(R), U, NB)
        Wt += np.bincount(gp * NB + bd, minlength=NU * NB).reshape(NU, NB)
        # receiver: loser-surroundedness and response, per recipient cell
        dg = UG[gp]; wgt = BANDW[bd]
        num = np.bincount(e, weights=wgt * polarity[dg], minlength=n)
        den = np.bincount(e, weights=wgt, minlength=n)
        deg = np.bincount(e, minlength=n)
        m = den > 0
        GI.append(UG[pat[m] + lo].astype(np.int32)); PU.append((num[m] / den[m]).astype(np.float32))
        RE.append((R[m] @ axis).astype(np.float32)); DE.append(deg[m].astype(np.int16))
        C.log(f'   fig5 {w} [{time.time()-t0:.0f}s]')
    pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
    Up = np.ascontiguousarray(U.reshape(NU, NB * NF).astype(np.float64)); del U
    cnt = np.zeros((NG, NB))
    for k in range(NB):
        c = np.zeros(NG); K.patch_to_gene_count(UG, np.ascontiguousarray(Wt[:, k]), c); cnt[:, k] = c
    def stat(lab):
        S = np.zeros((NG, NB * NF)); K.patch_to_gene(lab, Up, S)
        nn = np.zeros((NG, NB))
        for k in range(NB):
            c = np.zeros(NG); K.patch_to_gene_count(lab, np.ascontiguousarray(Wt[:, k]), c); nn[:, k] = c
        return S.reshape(NG, NB, NF) / np.maximum(nn, 1)[:, :, None]
    obs = stat(UG); base = np.argsort(strat, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 505)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
        e_ = stat(lp); acc += e_; acc2 += e_ * e_
        if (i + 1) % 10 == 0:
            C.log(f'   fig5 perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
    mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
    np.savez(OUT, obs=obs, mu=mu, sd=sd, n=cnt, feats=np.array(FEATS), genes=np.array(C.genes()),
             nperm=NPERM, GI=np.concatenate(GI), PU=np.concatenate(PU), RE=np.concatenate(RE),
             DE=np.concatenate(DE))
    C.log(f'wrote {OUT} [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
