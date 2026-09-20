"""Step 12 -- the Step 11 trap, fixed.

On the tile-local graph the clone unit (tile, sgRNA) IS a clone patch: a tile boundary
physically truncates the patch, so the two are the same object.  On the STITCHED well graph
that stops being true -- one contiguous clone straddling a seam is ONE patch but TWO tile-keyed
units.  Keeping the tile key there (a) counts one physical clone as two 'independent'
aggregation units and (b) permutes its two halves independently, so the null stops reproducing
the observed clonal clumping.

The fix is a MERGE, never a split: the deposited within-tile unit definition is left exactly as
it is, and two tile-keyed units of the SAME sgRNA in DIFFERENT tiles are joined when any of
their cells lie within the contact radius (75 px = 15.9375 um) of each other in Step 11's
stitched frame.  A merged unit is a connected component of that unit-level graph.  Its
permutation block is the tile holding the most of its cells, so labels still permute within
tile and the design-conditional null is preserved.

writes  patch/<well>.npz : lab (old tile-unit -> merged unit) and merged-unit metadata
usage:  s12_patch.py [nproc]
"""
import os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from multiprocessing import Pool
D = '/mnt/SPATIAL/step12'; F = D + '/feat'; OUT = D + '/patch'
RC = 75.; SPX = 0.2125; RLINK = RC * SPX          # 15.9375 um


def work(w):
    t0 = time.time()
    z = np.load(os.path.join(F, w + '.npz'))
    X = z['X_um'].astype(np.float64); Y = z['Y_um'].astype(np.float64)
    keep = z['keep']; guide = z['guide'].astype(np.int64); n = len(guide)
    uoc = z['uoc'].astype(np.int64)
    ut_old = z['unit_tile'].astype(np.int32); ug_old = z['unit_guide'].astype(np.int32)
    ugene_old = z['unit_gene'].astype(np.int32); nu = len(ut_old)
    idx = np.flatnonzero(keep)
    pr = cKDTree(np.column_stack((X[idx], Y[idx]))).query_pairs(RLINK, output_type='ndarray')
    a = idx[pr[:, 0]]; b = idx[pr[:, 1]]
    m = (guide[a] == guide[b]) & (uoc[a] != uoc[b])      # same sgRNA, different tile-unit
    ua = uoc[a[m]]; ub = uoc[b[m]]
    G = coo_matrix((np.ones(len(ua), np.int8), (ua, ub)), shape=(nu, nu))
    nmerged, lab = connected_components(G, directed=False)
    cnt_old = np.bincount(uoc, minlength=nu)
    sz = np.bincount(lab, weights=cnt_old, minlength=nmerged)
    o = np.argsort(lab, kind='stable')
    f = np.flatnonzero(np.concatenate([[True], lab[o][1:] != lab[o][:-1]]))
    rep = o[f]; order = lab[o][f]
    mg = np.empty(nmerged, np.int32); mgene = np.empty(nmerged, np.int32)
    mg[order] = ug_old[rep]; mgene[order] = ugene_old[rep]
    # block tile = tile of the LARGEST constituent tile-unit
    bt = np.zeros(nmerged, np.int32)
    ordr = np.argsort(cnt_old, kind='stable')            # ascending: last write wins = largest
    bt[lab[ordr]] = ut_old[ordr]
    nmemb = np.bincount(lab, minlength=nmerged)
    # integrity: every member of a merged unit must carry the same sgRNA
    bad = int((np.bincount(lab, weights=(ug_old != mg[lab]).astype(float),
                           minlength=nmerged) > 0).sum())
    np.savez(os.path.join(OUT, w + '.npz'), lab=lab.astype(np.int32), merged_guide=mg,
             merged_gene=mgene, merged_tile=bt, ncells=sz.astype(np.int32),
             nmemb=nmemb.astype(np.int32))
    return w, dict(ncells=n, nkeep=int(keep.sum()), nunit_tile=nu, nmerged=nmerged,
                   merged_clones=int((nmemb > 1).sum()), units_absorbed=int(nu - nmerged),
                   cells_in_merged=int(sz[nmemb > 1].sum()), bad=bad, secs=time.time() - t0)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    npc = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ws = sorted(x[:-4] for x in os.listdir(F) if x.endswith('.npz'))
    tot = {}; t0 = time.time()
    with Pool(npc) as p:
        for w, r in p.imap_unordered(work, ws):
            for k, v in r.items():
                if k != 'secs': tot[k] = tot.get(k, 0) + v
            print('  %s tile-units %d -> merged %d (absorbed %d; %d multi-tile clones) bad %d %.0fs [%.0fs]'
                  % (w, r['nunit_tile'], r['nmerged'], r['units_absorbed'], r['merged_clones'],
                     r['bad'], r['secs'], time.time() - t0), flush=True)
    print('TOTAL', tot)
    print('tile-keyed units %d -> patch-keyed units %d  (%.3f%% absorbed)' % (
        tot['nunit_tile'], tot['nmerged'], 100 * tot['units_absorbed'] / tot['nunit_tile']))
    print('multi-tile clones %d (%.3f%% of patches) holding %d cells (%.3f%% of kept)' % (
        tot['merged_clones'], 100 * tot['merged_clones'] / tot['nmerged'],
        tot['cells_in_merged'], 100 * tot['cells_in_merged'] / tot['nkeep']))
    print('integrity: merged units containing more than one sgRNA =', tot['bad'])
