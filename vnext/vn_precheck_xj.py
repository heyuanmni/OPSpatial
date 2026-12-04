"""vNext pre-check 1 -- can the M3 `x_j` token be a primary arm, or does it leak?

The plan's most likely route to a confidently wrong answer is: M3 wins, cleanly and reproducibly,
because including the neighbour's measured phenotype x_j lets it read the CENTRE cell's own
phenotype back out of its neighbours' pixels. Optical/segmentation bleedover puts a scaled copy of
the centre cell into each neighbour's mask (measured beta 0.09-0.29 per feature), which is ~250x
the 2e-4 sender effect being estimated. The `VNEXT_CLONE_EXCLUSION.md` argument transfers verbatim:
the confound links the neighbour INPUT to the centre's TRUE label while the target keeps that label,
so R2(real) - R2(perm) retains it rather than cancelling it.

Test, identical in form to vn_leak_probe.py's estimator:

    traceR2( mean_j x_j  ->  A[g_i] )

GATE: > 0.01 disqualifies the x_j token as a primary arm (bleed-quantification only).

Also computes the nucleus-only fallback (pre-check 2): adjacent nuclei never touch, so nuclear
features are spatially protected; cell-minus-nucleus is then the bleed estimate.

usage: vn_precheck_xj.py [nwells]
"""
import os, sys, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VN = '/mnt/SPATIAL/vnext'
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
B = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)
APC = np.asarray(B['APC'][:, :20], np.float64)          # OR-referenced gene profiles, 20 PC
V20 = np.asarray(B['V'][:, :20], np.float64)            # 202 -> 20 PC loadings
feats = np.load('/tmp/claude-23908/-home-unix-hni/a063661d-b6df-4530-bfe7-95611f9dbbb2/'
                'scratchpad/feats202.npy', allow_pickle=True).astype(str)
NUC = np.array([f.startswith('nucleus_') for f in feats])
CEL = ~NUC
print(f'{len(feats)} features | nucleus {NUC.sum()} | cell {CEL.sum()}\n', flush=True)


def traceR2(Y, D):
    """fraction of Y's total variance linearly explained by D -- vn_leak_probe.py:38 verbatim"""
    Y = Y - Y.mean(0); D = D - D.mean(0)
    G = D.T @ D; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G)/G.shape[0], 1e-12)
    P = D @ np.linalg.solve(G, D.T @ Y)
    return float((P**2).sum() / max((Y**2).sum(), 1e-30))


def nbr_mean(X, ego, alt, n, cols):
    """mean over neighbours of x_j, restricted to `cols` features"""
    cnt = np.bincount(ego, minlength=n).astype(np.float64)
    out = np.empty((n, cols.sum()))
    Xs = X[:, cols]
    for c in range(Xs.shape[1]):
        out[:, c] = np.bincount(ego, weights=Xs[alt, c].astype(np.float64), minlength=n)
    return out / np.maximum(cnt, 1)[:, None], cnt


CONDS = ('exclude', 'include')
acc = {(c, s): [] for c in CONDS for s in ('all202', 'pc20', 'nucleus', 'cell')}
t0 = time.time()
wells = sorted(glob.glob(f'{VN}/full_cache/2020*.npz'))[:NW]
for f in wells:
    z = np.load(f)
    X = np.asarray(z['X'], np.float64); n = X.shape[0]
    ego = z['ego'].astype(np.int64); alt = z['alt'].astype(np.int64)
    diff = z['diff'].astype(bool); own = z['own_gene'].astype(np.int64)
    res = {}
    for cond in CONDS:
        k = diff if cond == 'exclude' else np.ones(len(ego), bool)
        mAll, cnt = nbr_mean(X, ego[k], alt[k], n, np.ones(len(feats), bool))
        res[cond] = (mAll, cnt)
    u = (res['exclude'][1] > 0) & (res['include'][1] > 0)      # same cells for both
    A = APC[own[u]]
    for cond in CONDS:
        M = res[cond][0][u]
        acc[(cond, 'all202')].append(traceR2(M, A))
        acc[(cond, 'pc20')].append(traceR2(M @ V20, A))
        acc[(cond, 'nucleus')].append(traceR2(M[:, NUC], A))
        acc[(cond, 'cell')].append(traceR2(M[:, CEL], A))
    print(f'   {os.path.basename(f)[:-4]}  n={int(u.sum()):,}  '
          f'ex={acc[("exclude","all202")][-1]:.4f} in={acc[("include","all202")][-1]:.4f} '
          f'[{time.time()-t0:.0f}s]', flush=True)

print(f'\nLEAK of the NEIGHBOUR PHENOTYPE mean_j x_j onto the centre\'s own A[g_i]')
print(f'(mean over {len(wells)} wells)\n')
print(f'{"feature set":16s}{"exclude":>10}{"include":>10}')
print('-' * 36)
for s in ('all202', 'pc20', 'nucleus', 'cell'):
    print(f'{s:16s}{np.mean(acc[("exclude",s)]):>10.4f}{np.mean(acc[("include",s)]):>10.4f}')
ex = np.mean(acc[('exclude', 'all202')])
print(f'\nGATE (x_j as a PRIMARY arm requires exclude-condition leak <= 0.01): '
      f'{ex:.4f} -> {"PASS" if ex <= 0.01 else "FAIL - bleed-quantification arm only"}')
nu, ce = np.mean(acc[('exclude', 'nucleus')]), np.mean(acc[('exclude', 'cell')])
print(f'nucleus-only fallback: {nu:.4f}   whole-cell: {ce:.4f}   '
      f'bleed estimate (cell - nucleus): {ce-nu:+.4f}')
np.savez(f'{VN}/precheck_xj.npz', **{f'{c}_{s}': np.array(acc[(c, s)])
                                     for c in CONDS for s in ('all202','pc20','nucleus','cell')})
print(f'\nwrote {VN}/precheck_xj.npz')
