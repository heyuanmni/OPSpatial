"""Step 19 part 1 - (ego, alter) pairs, CLUSTER-ROBUST rather than cluster-collapsed.

Difference from Step 18's pair layer, and it is the whole point:

  Step 18 deduplicated to the closest cell per (ego, alter PATCH).  That solves non-independence
  inside the ESTIMATOR, but it throws cells away: an ego touched by 3 cells of genotype X kept 1,
  discarding a real local-dose effect.  In Funk that was nearly a no-op (dose >= 2 occurs on 0.0149%
  of exposed cells) but in PERISCOPE ~50% of contact edges are clonal, so it would discard a lot.

  Step 19 keeps EVERY pair.  Clonality is handled entirely in the NULL: the patch label is carried
  through but used only to decide what gets swapped during permutation (whole clusters), never to
  merge or drop a measurement.  Local dose survives as data.

Exclusion kept: same-GUIDE neighbours are dropped, because an ego and an alter sharing a guide
confounds the neighbour effect with the ego's own cell-autonomous effect.  That is a property of the
pair and is unrelated to cell division, so it stays on for post-mitotic samples too.

Bands are in MICRONS, not pixels, so the same config transfers across datasets.
Writes /mnt/SPATIAL/step19/pairs/<well>.npz only.
"""
import sys, os, time
import numpy as np
from multiprocessing import Pool

B14 = '/mnt/SPATIAL/step14/base'
IDXP = '/mnt/SPATIAL/step12/unit/idx__wellp.npz'
OUT = '/mnt/SPATIAL/step19/pairs'
PX_UM = 0.2125                      # Funk phenotype pixel size
# The candidate list in s14_base.py is capped at RMAX = 150 px = 31.875 um, so bands must fit
# INSIDE that.  An earlier definition put band 2 at 31.88-47.81 um -- entirely past the cap, and it
# came back with exactly zero pairs.  Range is not lost: Step 10 measured the neighbour effect at
# full strength 0-16 um, 35% at 16-27 um and 7% at 27-43 um, so 0-31.9 um spans the decay.
BANDS_UM = [(0.0, 15.94), (15.94, 23.90), (23.90, 31.87)]   # contact / near / far, 75/112/150 px
RMAX_UM = BANDS_UM[-1][1]

_IDX = np.load(IDXP, allow_pickle=True)
WELLS = [str(w) for w in _IDX['wells']]
OFF = _IDX['off']


def build(w):
    i = WELLS.index(w); lo = int(OFF[i])
    b = np.load(f'{B14}/{w}.npz')
    cand, cdist, pat, gid = b['cand'], b['cdist'], b['pat'], b['gid']
    n, K = cand.shape
    ego = np.repeat(np.arange(n, dtype=np.int64), K)
    alt = cand.ravel().astype(np.int64)
    d = cdist.ravel().astype(np.float64) * PX_UM
    m = (alt >= 0) & np.isfinite(d) & (d <= RMAX_UM)
    ego, alt, d = ego[m], alt[m], d[m]
    m = gid[ego] != gid[alt]                       # same-GUIDE exclusion (not patch)
    ego, alt, d = ego[m], alt[m], d[m]
    band = np.full(len(d), -1, np.int8)
    for k, (a, z) in enumerate(BANDS_UM):
        band[(d >= a) & (d < z)] = k
    keep = band >= 0
    ego, alt, d, band = ego[keep], alt[keep], d[keep], band[keep]
    np.savez(f'{OUT}/{w}.npz',
             ego=ego.astype(np.int32), alt=alt.astype(np.int32),
             d_um=d.astype(np.float32), band=band,
             apatch=(pat[alt].astype(np.int64) + lo).astype(np.int64),   # GLOBAL patch id of alter
             nunit=np.int64(int(OFF[i + 1]) - lo))
    return w, len(ego), int((band == 0).sum())


if __name__ == '__main__':
    todo = [w for w in WELLS if not os.path.exists(f'{OUT}/{w}.npz')]
    print(f'{len(todo)} wells; bands (um) {BANDS_UM}', flush=True)
    t0 = time.time(); tot = 0; totc = 0
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 12) as p:
        for k, (w, npair, nc) in enumerate(p.imap_unordered(build, todo)):
            tot += npair; totc += nc
            print(f'  [{k+1:2d}/{len(todo)}] {w} {npair:9d} pairs ({nc:8d} contact) '
                  f'[{time.time()-t0:.0f}s]', flush=True)
    print(f'done: {tot:,} pairs ({totc:,} contact) [{time.time()-t0:.0f}s]')
