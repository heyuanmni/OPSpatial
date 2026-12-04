"""vNext pre-check 4 -- is question (ii) identified, and is the Bramoulle lever available?

Two cheap diagnostics that gate work before it is built.

A. TRIAD CENSUS. Bramoulle, Djebbari & Fortin (2009): contextual peer effects are identified
   through INTRANSITIVE triads -- peers of peers who are not peers. If our spatial graph is
   near-fully transitive (a packed monolayer could be), that identification lever is unavailable
   and the sender effect rests entirely on randomisation. Reported as 1 - global clustering
   coefficient.

B. RHO VARIANCE DECOMPOSITION. Question (ii) is effect MODIFICATION estimated from within-gene,
   within-tile variation in density. If rho's variance is mostly BETWEEN genes or BETWEEN tiles,
   there is nothing left to fit and M2's FiLM term is unidentified. Decompose:
       total = between-gene + within-gene-between-tile + within-gene-within-tile

usage: vn_precheck_triad.py [nwells]
"""
import os, sys, time, glob
import numpy as np
import scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VN = '/mnt/SPATIAL/vnext'
NW = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tri, rhov = [], []
t0 = time.time()
wells = sorted(glob.glob(f'{VN}/full_cache/2020*.npz'))[:NW]
for f in wells:
    z = np.load(f)
    n = z['X'].shape[0]
    ego = z['ego'].astype(np.int64); alt = z['alt'].astype(np.int64)
    diff = z['diff'].astype(bool)
    own = z['own_gene'].astype(np.int64); tile = z['tile'].astype(np.int64)
    deg = np.asarray(z['deg'], np.float64)

    # ---- A. triad census on the DIFFERENT-GUIDE graph (the one the estimator uses) ----
    e, a = ego[diff], alt[diff]
    A = sp.csr_matrix((np.ones(len(e), np.float32), (e, a)), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float32)                 # symmetrise, unweighted
    d = np.asarray(A.sum(1)).ravel()
    # closed triples = trace(A^3); connected triples = sum_v C(d_v, 2)
    A2 = (A @ A).multiply(A)
    closed = A2.sum()                                       # = trace(A^3)
    conn = (d * (d - 1)).sum()
    C = closed / max(conn, 1.0)
    tri.append((C, float(d.mean()), float((d == 0).mean())))

    # ---- B. rho variance decomposition ----
    for nm, r in (('degree', deg), ):
        gt = own * 100000 + tile                            # gene x tile cell
        tot = r.var()
        gm = np.bincount(own, weights=r, minlength=own.max()+1) / np.maximum(np.bincount(own, minlength=own.max()+1), 1)
        between_gene = np.var(gm[own])
        # within-gene, between-tile: variance of gene x tile means around gene means
        u, inv = np.unique(gt, return_inverse=True)
        gtm = np.bincount(inv, weights=r) / np.bincount(inv)
        within_gene_between_tile = np.var(gtm[inv] - gm[own])
        within_within = np.var(r - gtm[inv])
        rhov.append((tot, between_gene, within_gene_between_tile, within_within))
    print(f'   {os.path.basename(f)[:-4]}  C={C:.4f} deg={d.mean():.2f} '
          f'[{time.time()-t0:.0f}s]', flush=True)

C, dm, iso = np.mean([t[0] for t in tri]), np.mean([t[1] for t in tri]), np.mean([t[2] for t in tri])
print(f'\nA. TRIAD CENSUS (different-guide graph, {len(wells)} wells)')
print(f'   mean degree                     {dm:.2f}')
print(f'   isolated cells                  {100*iso:.1f}%')
print(f'   global clustering coefficient C {C:.4f}')
print(f'   INTRANSITIVITY  (1 - C)         {1-C:.4f}')
print(f'   -> Bramoulle identification lever is '
      f'{"AVAILABLE" if 1-C > 0.5 else "WEAK" if 1-C > 0.2 else "UNAVAILABLE"}')

R = np.array(rhov); tot, bg, wgbt, wgwt = R.mean(0)
print(f'\nB. RHO (contact degree) VARIANCE DECOMPOSITION')
print(f'{"component":34s}{"variance":>11}{"share":>9}')
print('-' * 54)
for nm, v in (('between gene', bg), ('within gene, between tile', wgbt),
              ('within gene, within tile', wgwt)):
    print(f'{nm:34s}{v:>11.4f}{100*v/max(tot,1e-12):>8.1f}%')
print(f'{"total":34s}{tot:>11.4f}{100.0:>8.1f}%')
print(f'\n   -> question (ii) is identified from the last row: '
      f'{100*wgwt/max(tot,1e-12):.1f}% of rho variance is usable')
np.savez(f'{VN}/precheck_triad.npz', triad=np.array(tri), rhovar=R)
print(f'\nwrote {VN}/precheck_triad.npz')
