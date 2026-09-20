"""Step 14 stage 1 -- per-well encoder base.

Builds, per well, everything the learned encoders need and nothing they must not see:

  cand[ n_kept, KC ]   the KC nearest KEPT cells within 150 px, ascending in distance
  cdist[ n_kept, KC ]  their distances (px).  -1 / inf padding when fewer than KC exist.
  Z[ n_kept, NZ ]      LABEL-FREE structural node features
  gid[ n_kept ]        sgRNA index          (used ONLY to build the C1-C4 masks)
  pat[ n_kept ]        patch-keyed clone unit (s12_patch merge)

The four clone-handling schemes are all cheap filters on `cand`, because deleting nodes from a
kNN graph and re-running kNN on the survivors is exactly "take the nearest survivors":

  C1  adjacency = first K of cand, then DELETE clone-mate edges      (hole left, hop2 leaks)
  C2  adjacency = first K of cand, clone-mates of the ROOT masked at EVERY hop (hole left)
  C3  adjacency = first K of cand AFTER removing the root's clone-mates (hole CLOSED)
  C4  adjacency = first K of cand AFTER removing a MATCHED random non-clonal pseudo-patch,
      defined as the non-clone-mates occupying the SAME distance RANKS that the root's real
      clone-mates occupy.  Matches size, distance-rank profile and contiguity exactly.

usage: s14_base.py <nproc>
"""
import os, sys, time, json
import numpy as np
from scipy.spatial import cKDTree
from multiprocessing import Pool

D12 = '/mnt/SPATIAL/step12'; F = D12 + '/feat'; PT = D12 + '/patch'
OUT = '/mnt/SPATIAL/step14/base'
RMAX = 150.; SPX = 0.2125; KC = 24        # candidate list depth
RAD = (30., 75., 150.)                    # density radii, px


def work(w):
    t0 = time.time()
    z = np.load(os.path.join(F, w + '.npz'))
    q = np.load(os.path.join(PT, w + '.npz'))
    keep = z['keep']; idx = np.flatnonzero(keep); n = len(idx)
    X = z['X_um'].astype(np.float64)[idx] / SPX      # work in px throughout
    Y = z['Y_um'].astype(np.float64)[idx] / SPX
    P = np.column_stack((X, Y))
    tree = cKDTree(P)
    # ---- candidate list: KC+1 nearest (self first), capped at RMAX -----------------
    dd, ii = tree.query(P, k=KC + 1, distance_upper_bound=RMAX, workers=-1)
    dd = dd[:, 1:]; ii = ii[:, 1:]                   # drop self
    bad = ~np.isfinite(dd) | (ii >= n)
    ii[bad] = -1; dd[bad] = np.inf
    # ---- structural, label-free node features --------------------------------------
    NZ = 3 + 2 + 1 + 1 + 1
    Z = np.zeros((n, NZ), np.float32)
    for k, r in enumerate(RAD):
        Z[:, k] = np.log1p((dd <= r).sum(1))          # local density at 3 radii
    Z[:, 3] = np.where(np.isfinite(dd[:, 0]), dd[:, 0], RMAX)      # 1st nb distance
    Z[:, 4] = np.where(np.isfinite(dd[:, 1]), dd[:, 1], RMAX)      # 2nd nb distance
    Z[:, 5] = z['pct_touch'][idx]
    tc = z['tile_code'][idx]
    # radial position within tile (tile-demeaned centre), a covariate Step 3 conditions on
    ut, inv = np.unique(tc, return_inverse=True)
    cx = np.bincount(inv, weights=X) / np.bincount(inv)
    cy = np.bincount(inv, weights=Y) / np.bincount(inv)
    Z[:, 6] = np.hypot(X - cx[inv], Y - cy[inv])
    Z[:, 7] = np.isfinite(dd).sum(1)                  # degree within 150 px (capped at KC)
    gid = z['guide'][idx].astype(np.int32)
    pat = q['lab'].astype(np.int64)[z['uoc'].astype(np.int64)[idx]].astype(np.int32)
    np.savez(os.path.join(OUT, w + '.npz'), cand=ii.astype(np.int32),
             cdist=np.where(np.isfinite(dd), dd, -1.).astype(np.float32),
             Z=Z, gid=gid, pat=pat, tile=tc.astype(np.int32),
             cellidx=idx.astype(np.int32), ncell=len(keep))
    return w, n, float(np.isfinite(dd).sum(1).mean()), time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    npc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ws = sorted(x[:-4] for x in os.listdir(F) if x.endswith('.npz'))
    t0 = time.time(); tot = 0; degs = []
    with Pool(npc) as p:
        for w, n, deg, s in p.imap_unordered(work, ws):
            tot += n; degs.append(deg)
            print('  %s kept %d meandeg150(cap%d) %.2f %.0fs [%.0fs]'
                  % (w, n, KC, deg, s, time.time() - t0), flush=True)
    print('DONE kept cells %d  mean capped degree %.3f  [%.0fs]'
          % (tot, float(np.mean(degs)), time.time() - t0), flush=True)
