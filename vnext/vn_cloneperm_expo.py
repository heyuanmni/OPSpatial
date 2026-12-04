"""vNext -- exposures under the CLONE-PRESERVING null, for both edge policies.

The question: is the same-guide edge exclusion doing work the permutation null cannot do on its own?

That depends entirely on WHICH null. Two are in play and they differ in exactly the way that matters:

  edge-level shuffle   donor gene labels shuffled across edges within a tile. A clone-mate's slot
                       gets a random gene, so the permuted arm does NOT carry the clonal leak.
                       Under this null the leak is present in the real arm only, and exclusion is
                       load-bearing by construction.

  whole-clone (patch)  the patch -> (guide, gene) assignment is permuted within tile x clone-size
                       strata, so every cell of a clone keeps ONE label and clone structure is
                       preserved. A clone-mate still shares the centre's permuted label, so the
                       leak appears in BOTH arms and cancels in the difference. This is the
                       project's principled null (vn_q.py null B) and the one that can, in
                       principle, make exclusion redundant.

This builds the two exposures the cache is missing -- the clone-permuted controls under each edge
policy -- so the 2x2 (exclude/include) x (edge-null/clone-null) can be run with everything else
held fixed.

Exclusion is re-applied using the PERMUTED labels in the permuted arm: the exclusion is part of
the estimator, so the null must run the same estimator on permuted labels, not reuse the real
edge set.

usage: vn_cloneperm_expo.py [spec]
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
I = C.idx()
UG = I['UG'].astype(np.int64)      # patch -> gene
UGD = I['UGD'].astype(np.int64)    # patch -> guide
BLOCK = I['BLOCK'].astype(np.int64)  # patch -> tile x clone-size stratum
t0 = time.time()


def mean_expo(ego, donor_gene, n):
    cnt = np.bincount(ego, minlength=n).astype(np.float64)
    ex = np.zeros((n, NPC))
    for c in range(NPC):
        ex[:, c] = np.bincount(ego, weights=APC[donor_gene, c], minlength=n)
    return ex / np.maximum(cnt, 1)[:, None], cnt


for w in C.wells():
    o = f'{CACHE}/cloneperm_{w}.npz'
    if os.path.exists(o):
        continue
    b = np.load(f'{C.B14}/{w}.npz')
    pat = b['pat'].astype(np.int64)
    lo, hi = C.well_slice(w)
    nu = hi - lo
    gene = UG[pat + lo]; guide = UGD[pat + lo]
    e, a, _d, n = G.build(w, SPEC)                      # ALL edges

    # whole-patch permutation within stratum, exactly as vn_q.py null B
    rng = np.random.default_rng(C.SEED_PERM_STRAT + abs(hash(w)) % 10000)
    BL = BLOCK[lo:hi]
    base = np.argsort(BL, kind='stable')
    k2 = BL * (1 << 22) + (rng.random(nu) * (1 << 22)).astype(np.int64)
    ordr = np.argsort(k2, kind='stable')
    pgene_p = np.empty(nu, np.int64); pgene_p[base] = UG[lo:hi][ordr]
    pguide_p = np.empty(nu, np.int64); pguide_p[base] = UGD[lo:hi][ordr]
    pgene = pgene_p[pat]; pguide = pguide_p[pat]

    # INCLUDE policy: every edge, clone-permuted donor labels
    in_clone, nd_in = mean_expo(e, pgene[a], n)
    # EXCLUDE policy: exclusion re-applied on the PERMUTED labels
    kx = pguide[e] != pguide[a]
    ex_clone, nd_ex = mean_expo(e[kx], pgene[a][kx], n)

    np.savez(o, expo_in_clone=in_clone.astype(np.float16),
             expo_ex_clone=ex_clone.astype(np.float16),
             ndon_in_clone=nd_in.astype(np.float32),
             ndon_ex_clone=nd_ex.astype(np.float32))
    print(f'   cloneperm {w}  real same-guide frac={float((b["gid"][e]==b["gid"][a]).mean())*100:.1f}%  '
          f'permuted same-guide frac={float((pguide[e]==pguide[a]).mean())*100:.1f}%  '
          f'deg in={nd_in.mean():.2f} ex={nd_ex.mean():.2f} [{time.time()-t0:.0f}s]', flush=True)
print(f'\nwrote cloneperm_*.npz into {CACHE}')
