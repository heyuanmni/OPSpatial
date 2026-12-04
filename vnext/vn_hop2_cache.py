"""vNext -- padded hop-2 neighbour tables, so a 2-hop model arm can be trained.

hop-2 = cells at graph distance exactly 2 in the band-0 contact graph (a neighbour's neighbour that
is not itself a neighbour). Stored as a padded (n, K2) int32 table with -1 padding, matching the
hop-1 table the trainer builds from ego/alt.

Artefact: /mnt/SPATIAL/vnext/full_cache/hop2_{well}.npz
usage: vn_hop2_cache.py [K2]
"""
import sys, glob, os, time
import numpy as np
import scipy.sparse as sp

K2 = int(sys.argv[1]) if len(sys.argv) > 1 else 8
VN = '/mnt/SPATIAL/vnext'
files = [f for f in sorted(glob.glob(f'{VN}/full_cache/*.npz'))
         if not os.path.basename(f).startswith('hop2_')]
rng = np.random.default_rng(11)
t0 = time.time()
for f in files:
    out = f'{VN}/full_cache/hop2_{os.path.basename(f)}'
    if os.path.exists(out):
        continue
    z = np.load(f)
    ego = z['ego'].astype(np.int32); alt = z['alt'].astype(np.int32)
    n = z['X'].shape[0]
    A = sp.csr_matrix((np.ones(len(ego), np.int8), (ego, alt)), shape=(n, n))
    A = (A + A.T).astype(bool).tocsr(); A.setdiag(False); A.eliminate_zeros()
    A2 = (A @ A).astype(bool)
    H2 = (A2.astype(np.int8) - A2.multiply(A).astype(np.int8)).tocsr()
    H2.data = (H2.data > 0).astype(np.int8); H2.eliminate_zeros()
    H2 = H2.astype(bool).tocsr(); H2.setdiag(False); H2.eliminate_zeros()
    nb2 = np.full((n, K2), -1, np.int32)
    indptr, indices = H2.indptr, H2.indices
    for i in range(n):
        a, b = indptr[i], indptr[i + 1]
        if b > a:
            v = indices[a:b]
            nb2[i, :min(K2, b - a)] = (v[:K2] if b - a <= K2
                                       else rng.choice(v, K2, replace=False)).astype(np.int32)
    np.savez(out, nb2=nb2)
    del z, A, A2, H2
    print(f'   hop2 {os.path.basename(f)} n={n:,} mean_deg2={np.mean((nb2>=0).sum(1)):.1f} '
          f'[{time.time()-t0:.0f}s]', flush=True)
print('done')
