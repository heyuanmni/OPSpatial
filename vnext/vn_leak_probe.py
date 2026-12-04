"""vNext -- measure the clonal leak DIRECTLY, without training anything.

The leak is one specific thing: how much of the CENTRE cell's own genotype A[g_i] is present in
the neighbourhood input expo_i.  Exclusion and the permutation null are two different ways of
removing it, and this measures both on the same footing.

For each condition, regress expo_i (20-d) on A[g_i] (20-d) across cells and report the trace-R2.

  ex_real    different-guide edges, real labels      leak removed by EXCLUSION
  in_real    all edges, real labels                  leak present (43% clone-mates)
  in_edge    all edges, edge-shuffled labels         does the edge-level null carry the leak?
  in_clone   all edges, clone-permuted labels        does the whole-clone null carry the leak?
  ex_clone   different-guide (permuted labels), clone-permuted

SENDER = R2(real) - R2(perm) is unbiased only if the permuted arm carries the SAME leak as the
real one.  So the quantity that decides whether exclusion is needed is the DIFFERENCE in leak
between an arm and its own control:

  leak(in_real) - leak(in_edge)   >> 0  -> edge-level null does not cancel it -> exclusion needed
  leak(in_real) - leak(in_clone)  ~= 0  -> whole-clone null cancels it        -> exclusion redundant

usage: vn_leak_probe.py [spec] [nwells]
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/sr_cache_{SPEC}'
NPC = 20
APC = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)['APC'][:, :NPC]
I = C.idx(); UG = I['UG'].astype(np.int64)


def traceR2(Y, D):
    """fraction of Y's total variance linearly explained by D, both mean-centred"""
    Y = Y - Y.mean(0); D = D - D.mean(0)
    G_ = D.T @ D; G_[np.diag_indices_from(G_)] += 1e-9 * max(np.trace(G_)/G_.shape[0], 1e-12)
    P = D @ np.linalg.solve(G_, D.T @ Y)
    return float((P**2).sum() / max((Y**2).sum(), 1e-30))


CONDS = ('ex_real', 'ex_edge', 'ex_clone', 'in_real', 'in_edge', 'in_clone')
tot = {k: [] for k in CONDS}
t0 = time.time()
for w in C.wells()[:NW]:
    z = np.load(f'{CACHE}/{w}.npz')
    sc = np.load(f'{CACHE}/sameclone_{w}.npz')
    cp = np.load(f'{CACHE}/cloneperm_{w}.npz')
    b = np.load(f'{C.B14}/{w}.npz'); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own = UG[pat + lo]
    n = z['X'].shape[0]
    # rebuild the different-guide edge-shuffle exposure exactly as the trainer does
    ego = z['ego'].astype(np.int64); dpr = z['dperm'].astype(np.int64)
    cnt = np.bincount(ego, minlength=n).astype(float)
    ee = np.zeros((n, NPC))
    for c in range(NPC):
        ee[:, c] = np.bincount(ego, weights=APC[dpr, c], minlength=n)
    ee /= np.maximum(cnt, 1)[:, None]
    E = dict(ex_real=z['expo'], ex_edge=ee, ex_clone=cp['expo_ex_clone'],
             in_real=sc['expo_sc'], in_edge=sc['expo_sc_perm'], in_clone=cp['expo_in_clone'])
    ND = dict(ex_real=z['ndon'], ex_edge=cnt, ex_clone=cp['ndon_ex_clone'],
              in_real=sc['ndon_sc'], in_edge=sc['ndon_sc'], in_clone=cp['ndon_in_clone'])
    u = np.ones(n, bool)
    for k in CONDS:
        u &= (np.asarray(ND[k]) > 0)
    A = APC[own[u]]
    for k in CONDS:
        tot[k].append(traceR2(np.asarray(E[k], np.float64)[u], A))
    print(f'   {w}  n={u.sum():,}  ' + '  '.join(f'{k}={tot[k][-1]:.4f}' for k in CONDS)
          + f'  [{time.time()-t0:.0f}s]', flush=True)

print(f'\nLEAK: variance of the neighbourhood input explained by the CENTRE cell\'s own A[g_i]')
print(f'(mean over {NW} wells)\n')
print(f'{"condition":12s}{"leak R2":>10}')
print('-' * 22)
for k in CONDS:
    print(f'{k:12s}{np.mean(tot[k]):>10.4f}')
print(f'\n{"contrast":38s}{"leak difference":>17}')
print('-' * 55)
for a, b_ in (('in_real', 'in_edge'), ('in_real', 'in_clone'),
              ('ex_real', 'ex_edge'), ('ex_real', 'ex_clone')):
    d = np.mean(tot[a]) - np.mean(tot[b_])
    print(f'{a + "  vs its control  " + b_:38s}{d:>+17.4f}')
np.savez(f'{VN}/leak_probe.npz', **{k: np.array(v) for k, v in tot.items()})
print(f'\nwrote {VN}/leak_probe.npz')
