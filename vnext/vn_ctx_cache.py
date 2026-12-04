"""vNext -- denser CONTEXT graph for the hop model arms.

The band-0 contact graph has mean degree 1.61 and leaves 15.7% of cells with no neighbour at all,
because band 0 is a 0-16 um centroid cut and HeLa cells are 20-30 um across. A graph model given
that as context has nothing to aggregate, so a 1-hop vs 2-hop comparison on it would be null for
reasons that have nothing to do with biology.

The context a model conditions on need not equal the causal contact definition. Here the DONOR edge
stays strictly band-0 different-guide (the estimand is unchanged), while the CONTEXT is drawn from
bands 0-1 (0-32 um), where the distance titration still showed signal. Hop-1 and hop-2 tables are
built on that denser graph.

Artefact: /mnt/SPATIAL/vnext/full_cache/ctx_{well}.npz  -> nb1, nb2 padded (n, K) int32
usage: vn_ctx_cache.py [K]
"""
import os, sys, glob, time
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q

KC = int(sys.argv[1]) if len(sys.argv) > 1 else 12
VN = '/mnt/SPATIAL/vnext'
rng = np.random.default_rng(23)
t0 = time.time()
for w in C.wells():
    out = f'{VN}/full_cache/ctx_{w}.npz'
    if os.path.exists(out):
        continue
    b = np.load(f'{C.B14}/{w}.npz')
    n = len(b['tile'])
    ego, alt, band, _ = Q.edges(w)
    k = band <= 1                                  # 0-32 um context
    e, a = ego[k].astype(np.int32), alt[k].astype(np.int32)
    A = sp.csr_matrix((np.ones(len(e), np.int8), (e, a)), shape=(n, n))
    A = (A + A.T).astype(bool).tocsr(); A.setdiag(False); A.eliminate_zeros()
    A2 = (A @ A).astype(bool)
    H2 = (A2.astype(np.int8) - A2.multiply(A).astype(np.int8)).tocsr()
    H2.data = (H2.data > 0).astype(np.int8); H2.eliminate_zeros()
    H2 = H2.astype(bool).tocsr(); H2.setdiag(False); H2.eliminate_zeros()

    def pad(H):
        t = np.full((n, KC), -1, np.int32)
        ip, ix = H.indptr, H.indices
        for i in range(n):
            s, en = ip[i], ip[i + 1]
            if en > s:
                v = ix[s:en]
                t[i, :min(KC, en - s)] = (v[:KC] if en - s <= KC
                                          else rng.choice(v, KC, replace=False)).astype(np.int32)
        return t

    nb1, nb2 = pad(A), pad(H2)
    np.savez(out, nb1=nb1, nb2=nb2)
    print(f'   ctx {w} n={n:,} deg1={np.mean((nb1>=0).sum(1)):.1f} '
          f'deg2={np.mean((nb2>=0).sum(1)):.1f} [{time.time()-t0:.0f}s]', flush=True)
    del b, A, A2, H2, nb1, nb2
print('done')
