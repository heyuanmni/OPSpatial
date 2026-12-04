"""vNext -- DIRECTIONAL test: do cells orient relative to a perturbed neighbour?

Every feature the estimator uses is a whole-cell scalar (mean, std, max, integrated), so rotational
averaging destroys any signal that is POLARISED inside the recipient -- which is exactly what a
contact-mediated mechanism should produce.  If directional information exists and we are throwing it
away, that is a feature-extraction limit, not a statistical one, and it is the argument for learned
features from raw pixels.

`cell_orientation` is the one directional quantity that survived the deposit intact: its
distribution is uniform (flatness 0.071), so it is a raw major-axis angle up to a linear rescale.

For every recipient i touching a different-guide donor j of gene g:
    theta_i  = recipient's major-axis angle (rescaled to [-pi/2, pi/2])
    phi_ij   = angle of the vector from i to j
    align    = cos(2*(theta_i - phi_ij))      +1 long axis points AT the donor, -1 perpendicular
Per gene: the mean alignment over its edges, against the clone-size-stratified permutation null.

usage: vn_polarity.py [nperm]
"""
import os, sys, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_fitness import patch_cells

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
genes = np.array(C.genes()); NG = len(genes)
I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64); NU = len(UG)
U = np.zeros((NU, 1, 2), np.float32)        # [alignment, perpendicular-control]
W = np.zeros(NU)
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
    t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(
        columns=['cell_orientation', 'cell_i', 'cell_j'])
    th = t.column('cell_orientation').to_numpy().astype(np.float64)[ci]
    yi = t.column('cell_i').to_numpy().astype(np.float64)[ci]
    xj = t.column('cell_j').to_numpy().astype(np.float64)[ci]
    ok = np.isfinite(th)
    th = np.where(ok, th, 0.0)
    th = th * (np.pi / 2) / max(np.nanmax(np.abs(th)), 1e-9)      # rescale to [-pi/2, pi/2]
    tile = b['tile'].astype(np.int64); gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    ego, alt, band, _ = Q.edges(w)
    k = (band == 0) & (gid[ego] != gid[alt]) & ok[ego]
    e, a = ego[k], alt[k]
    phi = np.arctan2(xj[a] - xj[e], yi[a] - yi[e])
    align = np.cos(2 * (th[e] - phi))
    # control: same recipient, a RANDOM direction -> must be null
    rng = np.random.default_rng(len(e))
    ctrl = np.cos(2 * (th[e] - rng.uniform(-np.pi, np.pi, len(e))))
    R = np.column_stack([align, ctrl])
    # block-centre within tile so any nematic order of the monolayer is removed
    ut, tl = np.unique(tile[e], return_inverse=True)
    cnt = np.maximum(np.bincount(tl, minlength=len(ut)), 1).astype(float)
    R = R - (np.stack([np.bincount(tl, weights=R[:, c], minlength=len(ut)) for c in range(2)], 1)
             / cnt[:, None])[tl]
    gp = (pat[a] + lo).astype(np.int64)
    K.edge_accumulate(np.arange(len(e)), gp, np.zeros(len(e), np.int64), np.ones(len(e)),
                      np.ascontiguousarray(R), U, 1)
    W += np.bincount(gp, minlength=NU)
    C.log(f'   polarity {w} edges={len(e)} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, 2).astype(np.float64))
pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')
def stat(lab):
    S = np.zeros((NG, 2)); n = np.zeros(NG)
    K.patch_to_gene(lab, U2, S); K.patch_to_gene_count(lab, W, n)
    return S / np.maximum(n, 1)[:, None], n
obs, nobs = stat(UG)
rng = np.random.default_rng(C.SEED_PERM_STRAT + 8080)
acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
for i in range(NPERM):
    key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
    e_, _ = stat(lp); acc += e_; acc2 += e_ * e_
    if (i + 1) % 50 == 0: C.log(f'   perm {i+1}/{NPERM}')
mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
Z = (obs - mu) / sd
import re
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes]); real = ~orm & ~ntc & (nobs > 200)
np.savez('/mnt/SPATIAL/vnext/polarity.npz', genes=genes, obs=obs, Z=Z, n=nobs, is_or=orm)
print(f'\n{real.sum()} testable genes, median {np.median(nobs[real]):.0f} edges/gene')
print(f'{"":<22}{"alignment":>14}{"random-dir control":>22}')
print(f'{"":<22}{"lambda":>7}{"max|z|":>7}{"lambda":>11}{"max|z|":>11}')
print(f'{"real genes":<22}{C.genomic_lambda(Z[real,0]):>7.3f}{np.abs(Z[real,0]).max():>7.2f}'
      f'{C.genomic_lambda(Z[real,1]):>11.3f}{np.abs(Z[real,1]).max():>11.2f}')
print(f'{"OR cutting controls":<22}{C.genomic_lambda(Z[orm,0]):>7.3f}{np.abs(Z[orm,0]).max():>7.2f}'
      f'{C.genomic_lambda(Z[orm,1]):>11.3f}{np.abs(Z[orm,1]).max():>11.2f}')
from scipy.stats import norm as _n
zb = float(_n.isf(0.05 / (2 * real.sum())))
print(f'\nBonferroni |z| > {zb:.2f}: {int((np.abs(Z[real,0])>zb).sum())} genes on ALIGNMENT, '
      f'{int((np.abs(Z[real,1])>zb).sum())} on the random-direction control')
o = np.argsort(-np.abs(Z[:, 0]) * real)
print(f'\n{"gene":<10}{"align z":>9}{"align":>9}{"ctrl z":>9}{"edges":>8}')
for i in o[:15]:
    print(f'{genes[i]:<10}{Z[i,0]:>+9.2f}{obs[i,0]:>+9.4f}{Z[i,1]:>+9.2f}{int(nobs[i]):>8}')
print('\nwrote polarity.npz')
