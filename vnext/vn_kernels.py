"""numba kernels for sparse Gram / cross-product accumulation.

Serial by design: the Gram is a 15,150 x 15,150 float64 array (1.84 GB), so per-thread private
copies are not affordable and float64 atomics are not worth the complexity.  Measured cost on the
Funk graph is ~2e10 scatter-adds for the block-centring term, which runs in well under a minute.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def csr_gram_upper(indptr, indices, data, w, G):
    """G[upper] += sum_i w_i * outer(e_i, e_i).  Symmetrise afterwards with `symmetrise`."""
    n = len(indptr) - 1
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        wi = w[i]
        if wi == 0.0 or e <= s:
            continue
        for a in range(s, e):
            ca = indices[a]
            va = data[a] * wi
            for b in range(a, e):
                cb = indices[b]
                # route into the upper triangle explicitly: do NOT assume the row's column
                # indices are ascending, or entries silently land in the lower triangle and are
                # then overwritten by `symmetrise`.
                if ca <= cb:
                    G[ca, cb] += va * data[b]
                else:
                    G[cb, ca] += va * data[b]


@njit(cache=True, fastmath=True)
def csr_cross(indptr, indices, data, w, Y, out):
    """out += sum_i w_i * e_i Y_i^T   -- (P, nch)."""
    n = len(indptr) - 1
    nch = Y.shape[1]
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        wi = w[i]
        if wi == 0.0 or e <= s:
            continue
        for a in range(s, e):
            ca = indices[a]
            va = data[a] * wi
            for c in range(nch):
                out[ca, c] += va * Y[i, c]


@njit(cache=True, fastmath=True)
def csr_dense_cross(indptr, indices, data, w, D, out):
    """out += sum_i w_i * e_i D_i^T for a small dense block D (the degree nuisance)."""
    n = len(indptr) - 1
    nd = D.shape[1]
    for i in range(n):
        s, e = indptr[i], indptr[i + 1]
        wi = w[i]
        if wi == 0.0 or e <= s:
            continue
        for a in range(s, e):
            ca = indices[a]
            va = data[a] * wi
            for c in range(nd):
                out[ca, c] += va * D[i, c]


@njit(cache=True, fastmath=True)
def edge_accumulate(ego, pcol, band, q, Rc, U, nb):
    """U[patch, band, ch] += sum over edges of q * Rc[ego, ch]   (the permutation statistic).

    Rc is the BLOCK-CENTRED residual, which is why no exposure-side centring correction is needed:
    within-block residuals sum to zero, so Etilde^T Rtilde == E^T Rtilde exactly.
    """
    nch = Rc.shape[1]
    for k in range(len(ego)):
        p = pcol[k]; b = band[k]; qq = q[k]; i = ego[k]
        for c in range(nch):
            U[p, b, c] += qq * Rc[i, c]


@njit(cache=True)
def symmetrise(G):
    P = G.shape[0]
    for a in range(P):
        for b in range(a + 1, P):
            v = G[a, b]
            G[b, a] = v
    return G


@njit(cache=True, fastmath=True)
def patch_to_gene(lab, U, S):
    """S[gene, k] = sum over patches carrying that gene of U[patch, k].

    This is what makes a permutation draw cheap: the per-patch sufficient statistics are fixed,
    and a draw is a re-aggregation rather than a second pass over 2e8 edges.  U is read
    sequentially (~6 GB) and S is small enough to stay in cache.
    """
    n, k = U.shape
    for p in range(n):
        g = lab[p]
        for c in range(k):
            S[g, c] += U[p, c]


@njit(cache=True, fastmath=True)
def patch_to_gene_count(lab, w, out):
    n = len(lab)
    for p in range(n):
        out[lab[p]] += w[p]
