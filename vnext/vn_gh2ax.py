"""vNext -- the genetic BYSTANDER effect: do DSB-generating knockouts raise gamma-H2AX in NEIGHBOURS?

An earlier (pre-vNext) pass found replication/repair knockouts (RRM1, RPA1, PCNA, POLE, MMS22L, CDC7,
ORC1) raising gamma-H2AX in adjacent cells, mimicking the radiation-induced bystander effect.  That
pass used the uncorrected estimator.  This re-runs it inside the vNext framework, with every
correction the main estimator carries, and adds the controls the bystander claim specifically needs.

Estimator (identical to vn_channel_hits / vn_replhits):
  * outcome   -- per-cell features, winsorised, tile-demeaned, standardised per well (vn_shared.prep)
  * exposure  -- directed (recipient, donor) edges in three micron bands, DIFFERENT-GUIDE only
  * density   -- band-wise neighbour degree (label-invariant) partialled out of the block-centred
                 outcome: exact under the permutation null
  * null      -- donor patch labels permuted as whole units within tile x clone-size strata
  * reference -- raw (grand-mean) and OR-cutting-control referenced, the reference subtracted from
                 the raw per-gene statistic INSIDE every draw, before standardisation

Arms (columns of the per-patch sufficient statistic):
  TOT   total effect: 10 gamma-H2AX features x 3 bands  +  58 channel features (DAPI/tubulin/
        phalloidin/shape) at contact band, used to bound clone/barcode contamination
  DNA   recipient DNA-content conditioned: outcome block-centred within tile x 20 DNA-content bins.
        Competition shifts neighbours' cell cycle (Results 4); S-phase cells carry more gamma-H2AX,
        so an unconditioned increase could be a cell-cycle shift rather than new damage.  NOT
        label-invariant, so this is a test of a different (conditional) estimand, still exact.
  G1    DNA-conditioned outcome, contact band, recipients restricted to the lowest 40% DNA content
        (G1-enriched): gamma-H2AX here is not replication-associated.

Also written: per-gene AUTONOMOUS means (own cells, same prep) and a per-cell cache (recipient gene,
key gamma-H2AX outcomes, contact different-guide neighbour genes) for the receiver-side analysis.

Artefacts: /mnt/SPATIAL/vnext/gh2ax/{stat.npz, cells_<well>.npz}
usage: vn_gh2ax.py [nperm]
"""
import os, sys, re, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_fitness import patch_cells
from vn_shared import prep
from vn_channel_hits import build_feats

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
OUT = f'{C.VN}/gh2ax' if hasattr(C, 'VN') else '/mnt/SPATIAL/vnext/gh2ax'
os.makedirs(OUT, exist_ok=True)

GH = ['nucleus_gh2ax_mean', 'nucleus_gh2ax_int', 'nucleus_gh2ax_median',
      'nucleus_gh2ax_upper_quartile', 'nucleus_gh2ax_max', 'nucleus_gh2ax_std',
      'cell_gh2ax_foci_count', 'cell_gh2ax_foci_area', 'cell_gh2ax_mean', 'cell_gh2ax_int']
CH = build_feats()                               # 58 channel-resolved features
FEATS = GH + CH
NGH, NF = len(GH), len(FEATS)
DNA_COL = 'nucleus_dapi_int'
NDNA = 20
G1_Q = 0.40
KEY = [GH.index('nucleus_gh2ax_mean'), GH.index('cell_gh2ax_foci_count'),
       GH.index('nucleus_gh2ax_int')]
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')


def centre(M, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    return M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                          for c in range(M.shape[1])], 1) / cnt[:, None])[code]


def partial_multi(R, D, code):
    """Block-centre R and the (n, k) label-invariant degree matrix D by `code`, partial D out."""
    Rc = centre(np.asarray(R, np.float64), code); Dc = centre(np.asarray(D, np.float64), code)
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def build():
    import pyarrow.parquet as pq
    I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
    Utot = np.zeros((NU, C.NB, NF), np.float32)
    Udna = np.zeros((NU, C.NB, NGH), np.float32)
    Ug1 = np.zeros((NU, 1, NGH), np.float32)
    W = np.zeros((NU, C.NB + 1))                 # band counts + G1-recipient contact count
    Aown = np.zeros((NU, NF)); Nown = np.zeros(NU)
    t0 = time.time()
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FEATS + [DNA_COL])
        M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FEATS])[ci]
        dna = np.nan_to_num(t.column(DNA_COL).to_numpy().astype(np.float64))[ci]
        tile = b['tile'].astype(np.int64); n = M.shape[0]
        R = prep(M, tile)
        ego, alt, band, bb = Q.edges(w)
        gid = bb['gid'].astype(np.int64); pat = bb['pat'].astype(np.int64)
        lo, hi = C.well_slice(w)
        D = np.stack([np.bincount(ego[band == k], minlength=n) for k in range(C.NB)], 1)
        Rt = partial_multi(R, D, tile)
        qs = np.quantile(dna, np.linspace(0, 1, NDNA + 1)[1:-1])
        dbin = np.digitize(dna, qs).astype(np.int64)
        Rd = partial_multi(R[:, :NGH], D, tile * NDNA + dbin)
        g1 = dna <= np.quantile(dna, G1_Q)
        # autonomous: own cells, same prep, no neighbour term
        gp_own = (pat + lo).astype(np.int64)
        Aown += np.stack([np.bincount(gp_own, weights=R[:, c], minlength=NU) for c in range(NF)], 1)
        Nown += np.bincount(gp_own, minlength=NU)
        # neighbour exposure, different-guide edges
        k = gid[ego] != gid[alt]
        e, a, bd = ego[k], alt[k], band[k]
        gp = (pat[a] + lo).astype(np.int64); one = np.ones(len(e))
        K.edge_accumulate(e, gp, bd, one, np.ascontiguousarray(Rt), Utot, C.NB)
        K.edge_accumulate(e, gp, bd, one, np.ascontiguousarray(Rd), Udna, C.NB)
        for kb in range(C.NB):
            W[:, kb] += np.bincount(gp[bd == kb], minlength=NU)
        m1 = (bd == 0) & g1[e]
        K.edge_accumulate(e[m1], gp[m1], np.zeros(int(m1.sum()), np.int64), np.ones(int(m1.sum())),
                          np.ascontiguousarray(Rd), Ug1, 1)
        W[:, C.NB] += np.bincount(gp[m1], minlength=NU)
        # per-cell cache for the receiver-side analysis (contact band, different guide)
        c0 = bd == 0
        o = np.argsort(e[c0], kind='stable')
        nbg = UG[gp[c0][o]].astype(np.int32)
        ptr = np.concatenate([[0], np.cumsum(np.bincount(e[c0], minlength=n))]).astype(np.int64)
        np.savez(f'{OUT}/cells_{w}.npz', gene=UG[gp_own].astype(np.int32),
                 yt=Rt[:, KEY].astype(np.float32), yd=Rd[:, KEY].astype(np.float32),
                 dbin=dbin.astype(np.int8), deg0=D[:, 0].astype(np.int16), tile=tile.astype(np.int32),
                 ptr=ptr, nbg=nbg)
        C.log(f'   gh2ax {w} n={n} edges={len(e)} [{time.time()-t0:.0f}s]')
    return Utot, Udna, Ug1, W, Aown, Nown


def main():
    t0 = time.time()
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    genes = np.array(C.genes()); NG = len(genes); NU = len(UG)
    names = ([f'TOT_b0_{f}' for f in FEATS] + [f'TOT_b1_{f}' for f in GH] + [f'TOT_b2_{f}' for f in GH]
             + [f'DNA_b{k}_{f}' for k in range(3) for f in GH] + [f'G1_b0_{f}' for f in GH])
    wcol = [0, 1, 2, 0, 1, 2, 3]
    SUFF = f'{OUT}/suff.npz'
    if '--from-suff' in sys.argv and os.path.exists(SUFF):
        s = np.load(SUFF, allow_pickle=True)
        U = np.ascontiguousarray(s['U'].astype(np.float64)); Wn = np.ascontiguousarray(s['W'])
        widx = s['widx']; Aown = s['Aown']; Nown = s['Nown']
        C.log(f'gh2ax: loaded sufficient statistics {U.shape} [{time.time()-t0:.0f}s]')
    else:
        Utot, Udna, Ug1, W, Aown, Nown = build()
        # columns: TOT band0 all 68 | TOT bands1,2 GH | DNA bands0..2 GH | G1 GH
        cols = [Utot[:, 0, :], Utot[:, 1, :NGH], Utot[:, 2, :NGH],
                Udna[:, 0, :], Udna[:, 1, :], Udna[:, 2, :], Ug1[:, 0, :]]
        widx = np.concatenate([[wcol[j]] * c.shape[1] for j, c in enumerate(cols)])
        U = np.ascontiguousarray(np.concatenate(cols, 1).astype(np.float64))
        del Utot, Udna, Ug1, cols
        Wn = np.ascontiguousarray(W)
        np.savez(SUFF, U=U.astype(np.float32), W=Wn, widx=widx, Aown=Aown, Nown=Nown,
                 names=np.array(names), feats=np.array(FEATS), gh=np.array(GH))
        C.log(f'gh2ax: wrote {SUFF} [{time.time()-t0:.0f}s]')
    ORG = np.array([bool(ORPAT.match(g)) for g in genes])
    C.log(f'gh2ax: U {U.shape}, {ORG.sum()} OR genes, build {time.time()-t0:.0f}s')

    def stat(lab):
        S = np.zeros((NG, U.shape[1])); n = np.zeros((NG, Wn.shape[1]))
        K.patch_to_gene(lab, U, S)
        for j in range(Wn.shape[1]):
            K.patch_to_gene_count(lab, Wn[:, j].copy(), n[:, j])
        E = S / np.maximum(n[:, widx], 1)
        Eor = E - E[ORG].mean(0, keepdims=True)
        return E, Eor, n

    obs, obs_or, nobs = stat(UG)
    pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
    base = np.argsort(strat, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 191)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs); aco = np.zeros_like(obs); aco2 = np.zeros_like(obs)
    # per-draw per-gene statistics: lets a SET-level statistic be tested against its own exact null,
    # which per-gene z cannot do (genes in a complex are correlated).
    draws = np.zeros((NPERM, NG, U.shape[1]), np.float32)
    draws_or = np.zeros((NPERM, NG, U.shape[1]), np.float32)
    t1 = time.time()
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
        e, eo, _ = stat(lp)
        acc += e; acc2 += e * e; aco += eo; aco2 += eo * eo
        draws[i] = e; draws_or[i] = eo
        if (i + 1) % 20 == 0:
            C.log(f'   gh2ax perm {i+1}/{NPERM} [{time.time()-t1:.0f}s]')
    mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
    muo = aco / NPERM; sdo = np.sqrt(np.maximum(aco2 / NPERM - muo * muo, 1e-300))
    # autonomous per-gene means
    Ag = np.zeros((NG, NF)); ng = np.zeros(NG)
    K.patch_to_gene(UG, np.ascontiguousarray(Aown), Ag); K.patch_to_gene_count(UG, Nown, ng)
    Ag /= np.maximum(ng, 1)[:, None]
    np.savez(f'{OUT}/stat.npz', genes=genes, names=np.array(names), feats=np.array(FEATS), gh=np.array(GH),
             obs=obs, mu=mu, sd=sd, z=(obs - mu) / sd, obs_or=obs_or, mu_or=muo, sd_or=sdo,
             z_or=(obs_or - muo) / sdo, n=nobs, auto=Ag, n_auto=ng, is_or=ORG, nperm=NPERM)
    np.savez(f'{OUT}/draws.npz', draws=draws, draws_or=draws_or, genes=genes, names=np.array(names))
    C.log(f'gh2ax: wrote {OUT}/stat.npz [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
