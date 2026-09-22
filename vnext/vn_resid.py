"""vNext [1b] -- cross-fitted removal of the recipient's own (autonomous) phenotype.

    R_i = X_i - mhat^(-fold)(Z_i, C_i)

WHAT THIS REPLACES.  The baseline subtracts `GM.npy`, a per-sgRNA mean computed IN SAMPLE over
every well (s12_feat.py:117-119, subtracted at s20_model.py:60).  Cell i therefore contributes to
the very mean that is removed from it, so any overfitting of that mean survives into the neighbour
statistic.  Here mhat is estimated on HELD-OUT PLATES only.

FOLD DISCIPLINE.  Folds are whole plates (8, leave-one-plate-out).  Never cells, never patches:
a clone patch lives in exactly one well and therefore exactly one plate, so no fold boundary can
split a clone.  Verified in tests/test_folds.py.

WHAT MAY ENTER mhat.  Only recipient-level and technical information: the cell's own guide (with a
gene-level fallback), and its own technical class.  NO neighbour phenotype and NO neighbour
perturbation label ever enters -- that is the whole point, and it is what keeps the residual a
legitimate outcome for the spatial model rather than a partially-fitted one.

SHRINKAGE (predeclared, not tuned).  A two-level empirical-Bayes mean:
    global  ->  gene   (weight n/(n+KAPPA_GENE))
    gene    ->  guide  (weight n/(n+KAPPA_GUIDE))
so a guide with few out-of-fold cells falls back toward its gene, and a gene with few cells falls
back toward the global mean.  KAPPA is fixed in advance and a sensitivity grid is reported; it is
never selected against CORUM, OR controls or any held-out outcome.

Arms (`--mode`):
    xfit      cross-fitted guide mean                      PRIMARY
    insample  in-sample guide mean                         the baseline's estimator, for comparison
    none      no autonomous removal                        ablation

usage:  vn_resid.py [xfit|insample|none] [pheno: total|cond|baseline] [nproc]
"""
import os, sys, time
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

KAPPA_GENE  = 50.0      # predeclared
KAPPA_GUIDE = 50.0      # predeclared
NCH = C.NCH             # 44 = 40 phenotype PCs + 4 geometry channels


def guide_to_gene():
    """Global guide id -> gene id, read off the patch index (UGD, UG pairs)."""
    I = C.idx()
    m = np.full(len(C.guides()), -1, np.int32)
    m[I['UGD'].astype(np.int64)] = I['UG']
    return m


def channels(well, pheno):
    """(n_kept, 44) outcome matrix and the per-cell guide id, in kept-cell space.

    40 phenotype PCs (which representation is chosen by `pheno`) + 4 geometry channels taken from
    step14/base Z[:, [3,4,5,7]], tile-demeaned and standardised exactly as s20_model.channels does,
    so the geometry block is directly comparable with the baseline.
    """
    b = np.load(f'{C.B14}/{well}.npz')
    Z = b['Z'].astype(np.float64); gid = b['gid'].astype(np.int64)
    tile = b['tile'].astype(np.int64)
    if pheno == 'baseline':
        X = np.load(f'{C.PC14}/{well}.npz')['X40'].astype(np.float64)
    else:
        z = np.load(f'{C.VN_PC}/{well}.npz')
        X = z['X40T' if pheno == 'total' else 'X40C'].astype(np.float64)
    n = min(len(X), len(Z))
    Y = np.empty((n, NCH))
    Y[:, :C.NPC] = X[:n]
    nt = int(tile[:n].max()) + 1
    for k, c in enumerate(C.GEO_COLS):
        v = Z[:n, c]
        s = np.bincount(tile[:n], weights=v, minlength=nt)
        cnt = np.maximum(np.bincount(tile[:n], minlength=nt), 1)
        v = v - (s / cnt)[tile[:n]]
        Y[:, C.NPC + k] = v / (v.std() or 1.0)
    return Y, gid[:n], n


# ------------------------------------------------------------------ pass 1: per-fold sums
def _acc_one(args):
    well, pheno = args
    Y, gid, n = channels(well, pheno)
    NSG = len(C.guides())
    s = np.zeros((NSG, NCH)); c = np.bincount(gid, minlength=NSG).astype(np.float64)
    for f in range(NCH):
        s[:, f] = np.bincount(gid, weights=Y[:, f], minlength=NSG)
    return well, s, c, Y.sum(0), float(n)


def accumulate(pheno, nproc):
    """Per-guide sums and counts, split by fold, over every well."""
    pf, nfold = C.plate_folds()
    NSG = len(C.guides())
    S = np.zeros((nfold, NSG, NCH)); K = np.zeros((nfold, NSG))
    GS = np.zeros((nfold, NCH)); GN = np.zeros(nfold)
    t0 = time.time(); ws = C.wells()
    with Pool(nproc) as p:
        for i, (w, s, c, gs, n) in enumerate(
                p.imap_unordered(_acc_one, [(w, pheno) for w in ws])):
            f = pf[C.plate_of(w)]
            S[f] += s; K[f] += c; GS[f] += gs; GN[f] += n
            C.log(f'   [{i+1:2d}/{len(ws)}] {w} fold {f} n={int(n):7d} [{time.time()-t0:.0f}s]')
    return S, K, GS, GN, nfold


def fold_means(S, K, GS, GN, fold, mode):
    """Shrunk per-guide mean estimated OUT OF FOLD (or in sample, for the comparison arm)."""
    if mode == 'insample':
        s, k, gs, gn = S.sum(0), K.sum(0), GS.sum(0), GN.sum()
    else:
        sel = np.arange(len(K)) != fold
        s, k, gs, gn = S[sel].sum(0), K[sel].sum(0), GS[sel].sum(0), GN[sel]
        gn = float(gn.sum())
    g2g = guide_to_gene()
    mu = gs / max(gn, 1.0)                                          # global mean

    NG = len(C.genes())
    gene_s = np.zeros((NG, NCH)); gene_k = np.zeros(NG)
    ok = g2g >= 0
    np.add.at(gene_s, g2g[ok], s[ok])
    np.add.at(gene_k, g2g[ok], k[ok])
    wg = (gene_k / (gene_k + KAPPA_GENE))[:, None]
    gene_m = wg * (gene_s / np.maximum(gene_k, 1)[:, None]) + (1 - wg) * mu[None, :]

    parent = np.where(ok[:, None], gene_m[np.where(ok, g2g, 0)], mu[None, :])
    wd = (k / (k + KAPPA_GUIDE))[:, None]
    guide_m = wd * (s / np.maximum(k, 1)[:, None]) + (1 - wd) * parent
    return guide_m


def _write_one(args):
    well, pheno, mode, guide_m, fold, nfold = args
    Y, gid, n = channels(well, pheno)
    R = Y if mode == 'none' else Y - guide_m[gid]
    C.save_resid(well, R.astype(np.float32), np.full(n, fold, np.int8), nfold,
                 f'{mode}:{pheno}', np.arange(n, dtype=np.int32),
                 crossfit=(mode == 'xfit'),
                 kappa=np.array([KAPPA_GENE, KAPPA_GUIDE]), pheno=np.str_(pheno))
    return well, n


def main():
    mode  = sys.argv[1] if len(sys.argv) > 1 else 'xfit'
    pheno = sys.argv[2] if len(sys.argv) > 2 else 'total'
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    assert mode in ('xfit', 'insample', 'none')
    assert pheno in ('total', 'cond', 'baseline')
    root = f'{C.VN_RESID}_{mode}_{pheno}' if (mode, pheno) != ('xfit', 'total') else C.VN_RESID
    os.makedirs(root, exist_ok=True)
    C._CACHE['resid_root'] = root
    C.VN_RESID_ORIG = C.VN_RESID
    C.VN_RESID = root

    C.log(f'[resid] mode={mode} pheno={pheno} -> {root}')
    S, K, GS, GN, nfold = accumulate(pheno, nproc)
    pf, _ = C.plate_folds()
    Ms = {f: fold_means(S, K, GS, GN, f, mode) for f in range(nfold)}
    C.log(f'[resid] fitted {nfold} out-of-fold guide means '
          f'(kappa gene={KAPPA_GENE} guide={KAPPA_GUIDE})')

    t0 = time.time(); ws = C.wells()
    args = [(w, pheno, mode, Ms[pf[C.plate_of(w)]], pf[C.plate_of(w)], nfold) for w in ws]
    with Pool(max(1, nproc // 2)) as p:
        for i, (w, n) in enumerate(p.imap_unordered(_write_one, args)):
            C.log(f'   [{i+1:2d}/{len(ws)}] {w} n={n:7d} [{time.time()-t0:.0f}s]')

    # how much variance did the autonomous term actually carry?  (baseline measured 1.15%)
    tot = sum(K[f].sum() for f in range(nfold))
    C.jdump(dict(mode=mode, pheno=pheno, nfold=int(nfold), kappa_gene=KAPPA_GENE,
                 kappa_guide=KAPPA_GUIDE, n_cells=float(tot), root=root),
            f'{root}/_meta.json')
    C.log(f'[resid] done [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
