"""Fitness-stratified permutation null.

The problem, seen three times: lambda_OR is inflated on every geometry-linked channel -- old block D
(4.24), beta_geom (2.27), delta_geom (1.54).  The cause is not the statistic.  In a library of 5,072
FITNESS-CONFERRING genes the average clone carries a growth defect, while the olfactory-receptor
cutting controls grow normally; every geometry channel (spacing, degree, touching) is
proliferation-sensitive, so OR genes genuinely sit off the baseline.  Confirmed across datasets:
both genome-wide PERISCOPE screens, where most genes are non-essential, give lambda_D = 1.77 / 1.67
against Funk's 4.24.

Genomic control is a stopgap that deflates real signal along with the bias.  The fix is to make the
NULL fitness-matched: permute patch -> gene labels within strata of (BLOCK, fitness quartile of the
gene owning the patch), so a gene's patches are replaced by patches from genes of similar fitness.
Fitness proxy = total cells per gene, which is exactly what drives the inflation.

Reuses the cached sufficient statistics; only the permutation changes.
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s20_model as M

OUT = '/mnt/SPATIAL/step20'
NQ = 4


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    idx = np.load(M.IDXP, allow_pickle=True)
    UG = idx['UG'].astype(np.int32); BLOCK = idx['BLOCK']
    NU = len(UG); NG = int(UG.max()) + 1
    z = np.load(f'{OUT}/suff20.npz'); S = {k: z[k] for k in z.files}
    print(f'patches {NU:,} genes {NG} nperm {nperm}', flush=True)

    # fitness proxy: total own-cells per gene, from the accumulated per-patch counts
    cells = np.bincount(UG.astype(np.int64), weights=S['on'], minlength=NG)
    ok = cells > 0
    q = np.zeros(NG, np.int64)
    q[ok] = np.digitize(np.log1p(cells[ok]),
                        np.quantile(np.log1p(cells[ok]), [.25, .5, .75]))
    pq = q[UG.astype(np.int64)]                      # fitness quartile of each patch's gene
    strat = BLOCK.astype(np.int64) * NQ + pq         # stratum = tile x fitness quartile
    u, cnt = np.unique(strat, return_counts=True)
    print(f'strata {len(u):,}  patches/stratum: median {np.median(cnt):.0f} '
          f'p10 {np.percentile(cnt,10):.0f}  singleton strata {(cnt==1).sum():,} '
          f'({100*(cnt==1).mean():.2f}%)', flush=True)

    base = np.argsort(strat, kind='stable')
    E, n = M.encode(S, UG.astype(np.int64), NG)
    acc = np.zeros_like(E); acc2 = np.zeros_like(E)
    rng = np.random.default_rng(20100); t0 = time.time()
    for i in range(nperm):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        UGp = np.empty_like(UG); UGp[base] = UG[o]
        Ep, _ = M.encode(S, UGp.astype(np.int64), NG)
        acc += Ep; acc2 += Ep * Ep
        if (i + 1) % 10 == 0:
            print(f'   perm {i+1}/{nperm} [{time.time()-t0:.0f}s]', flush=True)
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    np.savez(f'{OUT}/model20_strat.npz', E=E, Z=(E - mu) / sd, mu=mu, sd=sd, n_band=n,
             nperm=nperm, NCH=M.NCH, NPC=M.NPC, NB=M.NB, cells=cells, quart=q)
    print('wrote', f'{OUT}/model20_strat.npz', flush=True)


if __name__ == '__main__':
    main()
