"""vNext -- exposure WITH same-guide (clone-mate) edges kept: a positive control for the confound.

Every result in this project excludes same-guide contacts. This builds the exposure that would be
obtained without that exclusion, to measure what the exclusion is actually buying.

Expected to inflate the sender effect massively and for a trivial reason: a clone-mate carries the
SAME guide, so its "neighbour profile" A[g_j] is the cell's OWN gene's profile. The model then
predicts x_i partly from A[g_i] relabelled as a neighbour feature -- autonomous signal wearing a
neighbour's coat. About 43% of contacts are same-guide here (degree 3.22 -> 1.82 on exclusion).

The point of running it is what it says about the NULL. Permuting donor labels within tile breaks
the clone correspondence, so the permuted arm does NOT carry the leak. If the permutation null were
sufficient on its own, sender would be unchanged; if it inflates, that proves the edge exclusion --
not the permutation -- is what controls the clonal confound.

usage: vn_sameclone_expo.py <spec>
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
VN = '/mnt/SPATIAL/vnext'
CACHE = f'{VN}/sr_cache_{SPEC}'
NPC = 20
APC = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)['APC'][:, :NPC]
I = C.idx(); UG = I['UG'].astype(np.int64)
rng = np.random.default_rng(17)
t0 = time.time()
frac = []
for w in C.wells():
    o = f'{CACHE}/sameclone_{w}.npz'
    if os.path.exists(o):
        continue
    b = np.load(f'{C.B14}/{w}.npz')
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    tile = b['tile'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own = UG[pat + lo]
    e, a, d, n = G.build(w, SPEC)                # ALL edges, no same-guide exclusion
    frac.append(float((gid[e] == gid[a]).mean()))
    dg = own[a]
    cnt = np.bincount(e, minlength=n).astype(np.float64)
    ex = np.zeros((n, NPC))
    for c in range(NPC):
        ex[:, c] = np.bincount(e, weights=APC[dg, c], minlength=n)
    ex /= np.maximum(cnt, 1)[:, None]
    dp = dg.copy()
    for tt in np.unique(tile[e]):
        s = np.where(tile[e] == tt)[0]
        if len(s) > 1:
            dp[s] = dg[s][rng.permutation(len(s))]
    exp_ = np.zeros((n, NPC))
    for c in range(NPC):
        exp_[:, c] = np.bincount(e, weights=APC[dp, c], minlength=n)
    exp_ /= np.maximum(cnt, 1)[:, None]
    np.savez(o, expo_sc=ex.astype(np.float16), expo_sc_perm=exp_.astype(np.float16),
             ndon_sc=cnt.astype(np.float32))
    print(f'   sameclone {w} same-guide frac={frac[-1]*100:.1f}% [{time.time()-t0:.0f}s]', flush=True)
print(f'\nmean same-guide fraction of contacts: {100*np.mean(frac):.1f}%')
