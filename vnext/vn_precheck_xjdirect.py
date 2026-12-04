"""vNext pre-check 1b -- the channel that actually threatens the primary estimator.

Pre-check 1 asked whether mean_j x_j reveals the centre's GENOTYPE, and it does not (0.0003).
But that is not how an x_j token would cheat. Optical bleedover puts a scaled copy of the centre
CELL inside each neighbour's mask, so mean_j x_j can predict x_i directly -- inflating held-out R2
with no gene information whatsoever, which is exactly what the paired ddR2 primary measures.

    traceR2( mean_j x_j  ->  x_i )        the direct bleedover / shared-environment channel

Scale references computed on the same cells:
    traceR2( A[g_i]      ->  x_i )        the autonomous effect (~0.008 expected)
    traceR2( rho_i       ->  x_i )        density, which dominates held-out variance

If the direct channel is comparable to or larger than the autonomous effect, an x_j-token arm wins
the ddR2 comparison for a reason that has nothing to do with sender biology.
"""
import os, sys, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VN = '/mnt/SPATIAL/vnext'
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 8
B = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)
APC = np.asarray(B['APC'][:, :20], np.float64)


def traceR2(Y, D):
    Y = Y - Y.mean(0); D = D - D.mean(0)
    G = D.T @ D; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G)/G.shape[0], 1e-12)
    P = D @ np.linalg.solve(G, D.T @ Y)
    return float((P**2).sum() / max((Y**2).sum(), 1e-30))


rows = {k: [] for k in ('xj_exclude', 'xj_include', 'auto', 'density', 'xj_ex_plus_auto')}
t0 = time.time()
wells = sorted(glob.glob(f'{VN}/full_cache/2020*.npz'))[:NW]
for f in wells:
    z = np.load(f)
    X = np.asarray(z['X'], np.float64); n, F = X.shape
    ego = z['ego'].astype(np.int64); alt = z['alt'].astype(np.int64)
    diff = z['diff'].astype(bool); own = z['own_gene'].astype(np.int64)
    deg = np.asarray(z['deg'], np.float64)
    M = {}
    for cond, k in (('exclude', diff), ('include', np.ones(len(ego), bool))):
        cnt = np.bincount(ego[k], minlength=n).astype(np.float64)
        out = np.empty((n, F))
        for c in range(F):
            out[:, c] = np.bincount(ego[k], weights=X[alt[k], c], minlength=n)
        M[cond] = (out / np.maximum(cnt, 1)[:, None], cnt)
    u = (M['exclude'][1] > 0) & (M['include'][1] > 0)
    Y = X[u]; A = APC[own[u]]
    rho = np.column_stack([deg[u], M['include'][1][u], np.log1p(M['include'][1][u])])
    rows['xj_exclude'].append(traceR2(Y, M['exclude'][0][u]))
    rows['xj_include'].append(traceR2(Y, M['include'][0][u]))
    rows['auto'].append(traceR2(Y, A))
    rows['density'].append(traceR2(Y, rho))
    rows['xj_ex_plus_auto'].append(traceR2(Y, np.column_stack([M['exclude'][0][u], A])))
    print(f'   {os.path.basename(f)[:-4]}  n={int(u.sum()):,}  '
          f'xj_ex={rows["xj_exclude"][-1]:.4f}  auto={rows["auto"][-1]:.4f} '
          f'[{time.time()-t0:.0f}s]', flush=True)

print(f'\nWhat predicts the centre cell x_i?   traceR2, mean over {len(wells)} wells\n')
print(f'{"predictor":34s}{"traceR2":>10}{"x autonomous":>14}')
print('-' * 58)
a = np.mean(rows['auto'])
for k, lab in (('auto', 'A[g_i]  (autonomous effect)'),
               ('density', 'rho  (degree, count, log-count)'),
               ('xj_exclude', 'mean_j x_j  EXCLUDE same-guide'),
               ('xj_include', 'mean_j x_j  INCLUDE same-guide'),
               ('xj_ex_plus_auto', 'mean_j x_j (excl) + A[g_i]')):
    v = np.mean(rows[k])
    print(f'{lab:34s}{v:>10.4f}{v/max(a,1e-12):>13.1f}x')
xj = np.mean(rows['xj_exclude'])
print(f'\nThe x_j token would hand the model a channel {xj/max(a,1e-12):.1f}x the autonomous effect')
print(f'and {xj/2e-4:.0f}x the 2e-4 sender effect it is meant to estimate.')
np.savez(f'{VN}/precheck_xjdirect.npz', **{k: np.array(v) for k, v in rows.items()})
print(f'\nwrote {VN}/precheck_xjdirect.npz')
