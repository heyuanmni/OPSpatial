"""vNext -- cross-dataset replication in a COMMON feature basis.

The phenotype channels do not replicate across screens (section 11c.1), but they were never
measured in a comparable space: the 40 PCs are fitted separately per dataset, so channel k means
something different in each.  The four geometry channels ARE identical physical quantities, and
those do replicate.  The asymmetry is therefore confounded with measurement comparability, and the
claim "phenotype effects do not reproduce" cannot be made until that is removed.

This builds the common basis.  The two feature tables share NO feature names -- Funk uses
`nucleus_dapi_int`, PERISCOPE `Cells_AreaShape_Area` -- but 30 features are the same physical
quantity and are matched by hand below: 16 AreaShape measures and 14 DAPI intensity moments.

Each dataset is winsorised, block-demeaned (tile for Funk, site for PERISCOPE) and standardised in
that shared 30-dimensional space, the contact-band neighbour mean is taken per gene, and the two
are compared BOTH in magnitude and -- now meaningfully -- in DIRECTION, against a gene-label
permutation null.

usage:  vn_shared.py [nperm]
"""
import os, sys, glob, time, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K

# (Funk name, PERISCOPE name) -- same physical quantity, different convention.
SHARED = []
for fpre, ppre in (('cell', 'Cells'), ('nucleus', 'Nuclei')):
    for fs, ps in (('area', 'Area'), ('perimeter', 'Perimeter'), ('eccentricity', 'Eccentricity'),
                   ('solidity', 'Solidity'), ('compactness', 'Compactness'), ('extent', 'Extent'),
                   ('major_axis', 'MajorAxisLength'), ('minor_axis', 'MinorAxisLength')):
        SHARED.append((f'{fpre}_{fs}', f'{ppre}_AreaShape_{ps}'))
    for fs, ps in (('dapi_mean', 'MeanIntensity'), ('dapi_std', 'StdIntensity'),
                   ('dapi_max', 'MaxIntensity'), ('dapi_int', 'IntegratedIntensity'),
                   ('dapi_lower_quartile', 'LowerQuartileIntensity'),
                   ('dapi_upper_quartile', 'UpperQuartileIntensity'),
                   ('dapi_mad', 'MADIntensity')):
        SHARED.append((f'{fpre}_{fs}', f'{ppre}_Intensity_{ps}_DAPI_Painting'))
NSH = len(SHARED)


def prep(M, code):
    """Winsorise, block-demean, standardise."""
    M = np.asarray(M, np.float64)
    lo = np.nanquantile(M, 1e-3, axis=0); hi = np.nanquantile(M, 1 - 1e-3, axis=0)
    M = np.clip(np.nan_to_num(M), lo, hi)
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    M = M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                       for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    sd = M.std(0); sd[sd <= 0] = 1.0
    return M / sd


def funk_effect():
    """Per-gene contact-band neighbour mean in the shared basis, Funk."""
    import pyarrow.parquet as pq
    I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
    fcols = [a for a, b in SHARED]
    U = np.zeros((NU, 1, NSH), np.float32); Wt = np.zeros((NU, 1))
    t0 = time.time()
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=fcols)
        M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in fcols])[ci]
        R = prep(M, b['tile'].astype(np.int64))
        ego, alt, band, bb = Q.edges(w)
        gid = bb['gid'].astype(np.int64); pat = bb['pat'].astype(np.int64)
        lo, hi = C.well_slice(w)
        k = (gid[ego] != gid[alt]) & (band == 0)
        gp = (pat[alt[k]] + lo).astype(np.int64)
        K.edge_accumulate(ego[k], gp, np.zeros(k.sum(), np.int64), np.ones(k.sum()),
                          np.ascontiguousarray(R), U, 1)
        Wt[:, 0] += np.bincount(gp, minlength=NU)
        C.log(f'   funk {w} [{time.time()-t0:.0f}s]')
    return U.reshape(NU, NSH), Wt[:, 0], UG, I['BLOCK'].astype(np.int64), np.array(C.genes())


def pscope_effect(ds):
    pcols = [b for a, b in SHARED]
    files = sorted(glob.glob(f'/mnt/PERISCOPE/step19rich/prep/{ds}__*.npz'))
    genes = np.load(f'/mnt/PERISCOPE/vnext/perm_{ds}_marginal_block.npz',
                    allow_pickle=True)['genes'].astype(str)
    gidx = {g: i for i, g in enumerate(genes)}
    Us = []; Ws = []; LAB = []; BLK = []; poff = 0
    t0 = time.time()
    for f in files:
        z = np.load(f, allow_pickle=True)
        fn = [str(x) for x in z['featnames']]
        col = [fn.index(c) for c in pcols]
        M = np.asarray(z['feats'][:, col], np.float64)
        site = z['site'].astype(np.int64)
        us, sc = np.unique(site, return_inverse=True)
        R = prep(M, sc.astype(np.int64))
        cand, cd = z['cand'], z['cdist']; n, Kc = cand.shape
        guide = z['guide'].astype(np.int64); pat = z['patch'].astype(np.int64)
        npz_ = int(z['npatch'])
        ego = np.repeat(np.arange(n, dtype=np.int64), Kc); alt = cand.ravel().astype(np.int64)
        d = cd.ravel().astype(np.float64) * 0.3351
        m = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < C.BANDS_UM[0][1]) & \
            (guide[np.maximum(ego, 0)] != guide[np.maximum(alt, 0)])
        ego, alt = ego[m], alt[m]
        U = np.zeros((npz_, 1, NSH), np.float32)
        K.edge_accumulate(ego, pat[alt], np.zeros(len(ego), np.int64), np.ones(len(ego)),
                          np.ascontiguousarray(R), U, 1)
        lab = np.zeros(npz_, np.int64); blk = np.zeros(npz_, np.int64)
        lab[pat] = [gidx[g] for g in z['gene'].astype(str)]
        blk[pat] = site
        Us.append(U.reshape(npz_, NSH)); Ws.append(np.bincount(pat[alt], minlength=npz_).astype(float))
        LAB.append(lab); BLK.append(blk + poff); poff += int(site.max()) + 1
        C.log(f'   {ds} {os.path.basename(f)} [{time.time()-t0:.0f}s]')
    return (np.vstack(Us), np.concatenate(Ws), np.concatenate(LAB),
            np.concatenate(BLK), genes)


def per_gene(U, W, lab, ng):
    S = np.zeros((ng, U.shape[1])); n = np.zeros(ng)
    K.patch_to_gene(lab, np.ascontiguousarray(U.astype(np.float64)), S)
    K.patch_to_gene_count(lab, W, n)
    return S / np.maximum(n, 1)[:, None], n


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    C.log(f'[shared] {NSH} matched features across the two screens')
    Uf, Wf, labf, blkf, gf = funk_effect()
    Ef, nf = per_gene(Uf, Wf, labf, len(gf))
    out = {}
    for ds in ('HeLa', 'A549'):
        Up, Wp, labp, blkp, gp = pscope_effect(ds)
        Ep, npp = per_gene(Up, Wp, labp, len(gp))
        ip = {g: i for i, g in enumerate(gp)}
        sh = np.array([i for i, g in enumerate(gf) if nf[i] >= 50 and g in ip
                       and npp[ip[g]] >= 50 and not re.match(r'^OR\d+[A-Z]\d*$', g)
                       and 'nontargeting' not in g.lower()])
        jp = np.array([ip[gf[i]] for i in sh])
        A = Ef[sh] - Ef[sh].mean(0); B = Ep[jp] - Ep[jp].mean(0)
        na = np.maximum(np.linalg.norm(A, axis=1), 1e-12)
        nb = np.maximum(np.linalg.norm(B, axis=1), 1e-12)
        cos = np.einsum('ij,ij->i', A / na[:, None], B / nb[:, None])
        rng = np.random.default_rng(0)
        null = np.array([float(np.einsum('ij,ij->i', A / na[:, None],
                                         (B / nb[:, None])[rng.permutation(len(cos))]).mean())
                         for _ in range(nperm)])
        from scipy.stats import spearmanr
        out[ds] = dict(n_shared=int(len(sh)),
                       direction_cosine=float(cos.mean()),
                       null_mean=float(null.mean()), null_sd=float(null.std()),
                       z=float((cos.mean() - null.mean()) / max(null.std(), 1e-12)),
                       magnitude_spearman=float(spearmanr(na, nb).statistic))
        C.log(f"[shared] Funk vs {ds}: {len(sh)} genes   DIRECTION cosine "
              f"{cos.mean():+.4f} (null {null.mean():+.4f}+-{null.std():.4f} -> z "
              f"{out[ds]['z']:+.1f})   magnitude Spearman {out[ds]['magnitude_spearman']:+.4f}")
    C.jdump(dict(n_features=NSH, features=[list(x) for x in SHARED], nperm=nperm, results=out,
                 note=('Cross-dataset replication of the contact-band neighbour effect in a '
                       'COMMON 30-feature basis, so direction is meaningful. Compare with the '
                       'per-dataset-PC result in section 11c.1, where phenotype channels were not '
                       'comparable across screens.')),
            f'{C.VN}/shared_basis_replication.json')
    C.log('[shared] wrote shared_basis_replication.json')


if __name__ == '__main__':
    main()
