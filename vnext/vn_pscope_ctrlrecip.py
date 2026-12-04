"""vNext -- PERISCOPE HeLa under the Perturb-FISH design: recipients restricted to control guides.

Completes the 2x2 (our design / control-recipient design) x (Funk / PERISCOPE). PERISCOPE is where
the control-recipient design is actually viable: its genome-wide library contains 382 olfactory
receptor genes plus a non-targeting guide, carrying ~19% of contact edges, against 2.9% in Funk.

Original header follows.

vNext -- split-half signatures for PERISCOPE HeLa.

The noise-whitened readout beat PC truncation by ~36% on Funk. That was measured on the dataset the
whole framework was built against, so it is not evidence the method transfers. PERISCOPE HeLa is a
different library (genome-wide rather than essential-only), different chemistry (6-channel Cell
Painting rather than 4), different feature set, and a different timepoint. If the gain is a real
property of neighbour estimators it should reappear; if it was a Funk-specific artefact it will not.

Identical estimator to the Funk pass: contact band only, different-guide edges only, band-0 degree
partialled out of the site-centred residual, OR-referenced. Wells are split into two groups so
W = cov(S0-S1)/2 is pure estimator error.

usage: vn_pscope_halfsplit.py [dataset]
"""
import os, sys, re, glob, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K

DS = sys.argv[1] if len(sys.argv) > 1 else 'HeLa'
PREP = '/mnt/PERISCOPE/step19rich/prep'
OUT = '/mnt/PERISCOPE/vnext'
PX_UM = 0.3351
CONTACT = C.BANDS_UM[0][1]
CHANNELS = ['DAPI', 'Phalloidin', 'ConA', 'Mito', 'WGA']
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')


def chan_of(f):
    h = [c for c in CHANNELS if c.lower() in f.lower()]
    return h[0] if len(h) == 1 else ('cross' if len(h) > 1 else 'shape')


def prep(M, code):
    M = np.asarray(M, np.float64)
    lo = np.nanquantile(M, 1e-3, axis=0); hi = np.nanquantile(M, 1 - 1e-3, axis=0)
    M = np.clip(np.nan_to_num(M), lo, hi)
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    M = M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                       for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    sd = M.std(0); sd[sd <= 0] = 1.0
    return M / sd


def partial(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, np.float64).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


files = sorted(glob.glob(f'{PREP}/{DS}__*.npz'))
z0 = np.load(files[0], allow_pickle=True)
fn = [str(x) for x in z0['featnames']]
FE = [f for f in fn if f.split('_')[1] in ('Intensity', 'AreaShape') and chan_of(f) != 'cross']
col = [fn.index(f) for f in FE]
genes = np.load(f'{OUT}/perm_{DS}_marginal_block.npz', allow_pickle=True)['genes'].astype(str)
gidx = {g: i for i, g in enumerate(genes)}; NG = len(genes)
GROUP = np.array([i % 2 for i in range(len(files))])     # alternate wells into two groups
CTRLG = np.array([bool(ORPAT.match(g)) or g.lower().startswith('nontarget') for g in genes])
print(f'control-guide recipients: {int(CTRLG.sum())} genes', flush=True)
print(f'{DS}: {len(files)} wells, {len(FE)} features, {NG} genes | '
      f'groups {list(GROUP)}', flush=True)

S = [np.zeros((NG, len(FE))) for _ in range(2)]
W = [np.zeros(NG) for _ in range(2)]
t0 = time.time()
for wi, f in enumerate(files):
    grp = int(GROUP[wi])
    z = np.load(f, allow_pickle=True)
    M = np.asarray(z['feats'][:, col], np.float64)
    site = z['site'].astype(np.int64)
    _u, sc = np.unique(site, return_inverse=True); sc = sc.astype(np.int64)
    R = prep(M, sc); del M
    cand, cd = z['cand'], z['cdist']; n, Kc = cand.shape
    guide = z['guide'].astype(np.int64)
    gene_of_cell = np.array([gidx.get(g, -1) for g in z['gene'].astype(str)], np.int64)
    ego = np.repeat(np.arange(n, dtype=np.int64), Kc); alt = cand.ravel().astype(np.int64)
    d = cd.ravel().astype(np.float64) * PX_UM
    inb = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < CONTACT)
    deg = np.bincount(ego[inb], minlength=n).astype(np.float64)
    R = partial(R, deg, sc)
    m = inb & (guide[np.maximum(ego, 0)] != guide[np.maximum(alt, 0)])
    e, a = ego[m], alt[m]
    dg = gene_of_cell[a]
    rg = gene_of_cell[e]
    # Perturb-FISH design: the RECIPIENT must carry a control guide, so its own genotype cannot
    # correlate with the donor's and the clonal confound cannot arise.
    k = (dg >= 0) & (rg >= 0) & CTRLG[np.maximum(rg, 0)]
    e, dg = e[k], dg[k]
    Rr = R[e]
    for c in range(len(FE)):
        S[grp][:, c] += np.bincount(dg, weights=Rr[:, c], minlength=NG)
    W[grp] += np.bincount(dg, minlength=NG)
    del z, R, Rr
    print(f'   {os.path.basename(f)} grp={grp} edges={len(e):,} [{time.time()-t0:.0f}s]', flush=True)

S0 = S[0] / np.maximum(W[0], 1)[:, None]
S1 = S[1] / np.maximum(W[1], 1)[:, None]
ORG = np.array([bool(ORPAT.match(g)) for g in genes])
if ORG.sum() >= 5:
    S0 -= S0[ORG].mean(0, keepdims=True); S1 -= S1[ORG].mean(0, keepdims=True)
np.savez(f'{OUT}/ctrlrecip_{DS}.npz', genes=genes, feats=np.array(FE),
         S0=S0, S1=S1, n0=W[0], n1=W[1], is_or=ORG)
print(f'wrote {OUT}/ctrlrecip_{DS}.npz  median edges/gene {np.median(W[0]+W[1]):.0f}')
