"""vNext -- CONTAMINATION SIMULATION.  Inject a known miscall rate and measure what it manufactures.

Everything said about barcode contamination so far has been an analytical bound: under S = eps*A + T
the neighbour-on-autonomous regression slope IS eps, so the smallest slope across features bounds it
(<= 0.0203 on nucleus features).  That argument is near-circular and rests on one unchecked
assumption -- that the minimum-slope feature has no genuine neighbour effect.

This replaces it with the same treatment the density artefact got: run the pipeline on an outcome
that contains NO neighbour signal, inject a KNOWN miscall rate, and count what appears.

OUTCOME (arm "synthetic"): Y_cell = A[gene(cell)] + N(0, 1).  Each cell's phenotype depends only on
its OWN gene, using that gene's REAL measured autonomous profile.  There is, by construction, zero
neighbour effect.  Anything the estimator reports is 100% artefact.

CORRUPTION: a fraction eps of cells get a unique bogus guide id, so the same-guide exclusion fails
for them.  They then enter their TRUE gene's neighbour statistic as recipients carrying that gene's
phenotype -- exactly the mirror mechanism.

Reported per eps: the apparent neighbour effect, the induced mirror slope (should equal eps if the
analytical model is right), and the SPREAD of slopes across features (a single miscall rate must
produce a homogeneous slope; the real data shows a 23-fold spread, which is the evidence a single
eps cannot explain the observed mirroring).

usage: vn_contamsim.py [nwells] [arm]      arm = synthetic | real
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import prep
from vn_channel_hits import build_feats

NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
ARM = sys.argv[2] if len(sys.argv) > 2 else 'synthetic'
EPS = [0.0, 0.01, 0.02, 0.05, 0.10]
FE = build_feats(); NF = len(FE)
S_ = np.load('/mnt/SPATIAL/vnext/gh2ax/stat.npz', allow_pickle=True)
feats = [str(x) for x in S_['feats']]; gh = set(str(x) for x in S_['gh'])
CH = [f for f in feats if f not in gh]
assert CH == FE
ac = np.array([feats.index(f) for f in CH])
genes = np.array(C.genes()); NG = len(genes)
isor = S_['is_or']
AUTO = S_['auto'][:, ac]; AUTO = AUTO - AUTO[isor].mean(0, keepdims=True)   # real per-gene profile


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


# ---- cache per-well inputs once; the eps sweep only changes the guide labels -------------------
wells = C.wells()[:NW]
cache = []
rng = np.random.default_rng(7)
t0 = time.time()
for w in wells:
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    gene_of = C.idx()['UG'].astype(np.int64)[pat + lo]
    ego, alt, band, _ = Q.edges(w)
    k0 = band == 0
    deg = np.bincount(ego[k0], minlength=len(gid)).astype(float)
    if ARM == 'synthetic':
        Y = AUTO[gene_of] + rng.normal(size=(len(gid), NF))
    else:
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=FE)
        Y = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in FE])[ci]
        Y = prep(Y, tile)
    R = partial1(Y, deg, tile)
    cache.append(dict(R=np.ascontiguousarray(R), ego=ego[k0], alt=alt[k0], gid=gid,
                      gp=(pat[alt[k0]] + lo).astype(np.int64), n=len(gid)))
    C.log(f'   cached {w} [{time.time()-t0:.0f}s]')

UG = C.idx()['UG'].astype(np.int64); NU = len(UG)
print(f'\nARM = {ARM};  {NW} wells;  outcome has '
      f'{"NO neighbour effect by construction" if ARM=="synthetic" else "the real neighbour effect"}\n')
print(f'{"eps":>6}{"|nbr effect|":>14}{"mirror slope":>14}{"slope spread":>14}{"max/min":>10}')
print('-' * 62)
rows = []
for eps in EPS:
    U = np.zeros((NU, 1, NF), np.float32); Wt = np.zeros(NU)
    for cc in cache:
        g = cc['gid'].copy()
        if eps > 0:
            bad = rng.random(cc['n']) < eps
            g[bad] = -(np.arange(bad.sum()) + 1)          # unique bogus ids -> exclusion fails
        keep = g[cc['ego']] != g[cc['alt']]
        e, gp = cc['ego'][keep], cc['gp'][keep]
        K.edge_accumulate(e, gp, np.zeros(int(keep.sum()), np.int64), np.ones(int(keep.sum())),
                          cc['R'], U, 1)
        Wt += np.bincount(gp, minlength=NU)
    S = np.zeros((NG, NF)); n = np.zeros(NG)
    K.patch_to_gene(UG, np.ascontiguousarray(U.reshape(NU, NF).astype(np.float64)), S)
    K.patch_to_gene_count(UG, Wt, n)
    E = S / np.maximum(n, 1)[:, None]
    E = E - E[isor].mean(0, keepdims=True)
    real = ~isor & (n > 200)
    sl = np.array([float(AUTO[real, f] @ E[real, f] / max(AUTO[real, f] @ AUTO[real, f], 1e-12))
                   for f in range(NF)])
    mag = float(np.sqrt((E[real] ** 2).mean()))
    rows.append((eps, mag, float(np.median(sl)), float(sl.max() - sl.min()),
                 float(sl.max() / max(sl.min(), 1e-9))))
    print(f'{eps:>6.2f}{mag:>14.4f}{np.median(sl):>14.4f}{sl.max()-sl.min():>14.4f}'
          f'{sl.max()/max(sl.min(),1e-9):>10.1f}')
np.savez(f'/mnt/SPATIAL/vnext/contamsim_{ARM}.npz', eps=np.array([r[0] for r in rows]),
         mag=np.array([r[1] for r in rows]), slope=np.array([r[2] for r in rows]),
         spread=np.array([r[3] for r in rows]), ratio=np.array([r[4] for r in rows]))
print(f'\nwrote contamsim_{ARM}.npz')
