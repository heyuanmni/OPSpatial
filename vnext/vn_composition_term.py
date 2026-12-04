"""vNext -- the composition term the estimator's residual leaves in.

The per-cell residual is tile-centred, standardised and degree-partialled, but the recipient's OWN
autonomous effect A[g_i] is never removed. So for donor gene g the estimator computes

    S_current[g] = mean_{i in recipients(g)} R_i
                 = S_corrected[g]  +  C[g],     C[g] = mean_{i in recipients(g)} A[g_i]

C[g] is the mean autonomous profile of the cells that happen to neighbour a g-perturbed cell. It is
assumed ~0 by randomisation of guide assignment. This measures it, and -- the part that matters --
whether it correlates with A[g], because a C[g] aligned with A[g] would manufacture exactly the
self-vs-neighbour concordance being reported.

Uses the estimator's own graph (band-0 contact, different-guide) and its own patch->gene
aggregation, so the number is the bias in the reported S, not an analogue of it.

usage: vn_composition_term.py
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K

VN = '/mnt/SPATIAL/vnext'
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = F['genes'].astype(str); A = np.asarray(F['auto'], np.float64)
NG, NF = A.shape
I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
U = np.zeros((NU, 1, NF), np.float32); W = np.zeros(NU)
t0 = time.time()
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz')
    gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
    lo, _ = C.well_slice(w)
    own_gene = UG[pat + lo]                      # recipient's own gene
    ego, alt, band, _ = Q.edges(w)
    k = (band == 0) & (gid[ego] != gid[alt])
    e, a = ego[k], alt[k]
    gp = (pat[a] + lo).astype(np.int64)          # DONOR patch, exactly as the estimator keys it
    # accumulate the RECIPIENT's autonomous profile against the DONOR patch
    Aego = np.ascontiguousarray(A[own_gene[e]])
    K.edge_accumulate(np.arange(len(e), dtype=np.int64), gp,
                      np.zeros(len(e), np.int64), np.ones(len(e)), Aego, U, 1)
    W += np.bincount(gp, minlength=NU)
    C.log(f'   comp {w} edges={len(e):,} [{time.time()-t0:.0f}s]')

U2 = np.ascontiguousarray(U.reshape(NU, NF).astype(np.float64)); del U
Cg = np.zeros((NG, NF)); n = np.zeros(NG)
K.patch_to_gene(UG, U2, Cg); K.patch_to_gene_count(UG, W, n)
Cg = Cg / np.maximum(n, 1)[:, None]
np.savez(f'{VN}/composition_term.npz', genes=genes, Cterm=Cg, n=n)
print(f'\nwrote {VN}/composition_term.npz', flush=True)
