"""vNext -- N-hop titration of the neighbour effect.

Physical distance bands confound range with cell size and local density. Graph hops are the unit a
message-passing model actually uses: hop-1 is direct contact, hop-2 is a neighbour's neighbour, and
so on. This measures the estimator at each hop separately.

Raw effect magnitude cannot be compared across hops: hop-k edge counts grow roughly as degree^k, so
|effect| falls as 1/sqrt(n) even under a pure null. Each hop is therefore summarised by the
signal-to-noise diagnostic instead -- split the wells into two independent groups, form

    W = cov(S0 - S1)/2      pure estimator error at that hop
    B = cov(M) - W/2        gene-to-gene signal at that hop

and report the leading generalised eigenvalue of (B, W), which is scale-free and n-corrected.
lambda_1 >> 0 means real structure at that hop; lambda_1 ~ 0 means the hop carries noise only.

Same-guide exclusion is applied at EVERY hop, not just hop 1: clones are spatially contiguous, so a
2-hop neighbour is MORE likely to be a clone-mate than a random cell, not less.

usage: vn_nhop.py [max_hop] [n_wells]
"""
import sys, glob, re, json, time
import numpy as np
import scipy.sparse as sp

K = int(sys.argv[1]) if len(sys.argv) > 1 else 4
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 12
VN = '/mnt/SPATIAL/vnext'
B = np.load(f'{VN}/dl_cache2/_basis.npz', allow_pickle=True)
genes = B['genes'].astype(str); NG = len(genes); NF = len(B['feats'])
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
files = sorted(glob.glob(f'{VN}/full_cache/*.npz'))
# balanced across plate groups so the split-half is not confounded with which wells were used
GRP_ALL = []
for f in files:
    z = np.load(f); GRP_ALL.append(int(np.array([0,0,0,0,1,1,1,1])[int(z['plate'])])); del z
GRP_ALL = np.array(GRP_ALL)
sel = np.r_[np.where(GRP_ALL == 0)[0][:NW // 2], np.where(GRP_ALL == 1)[0][:NW // 2]]
print(f'hops 1..{K} | {len(sel)} wells ({(GRP_ALL[sel]==0).sum()} + {(GRP_ALL[sel]==1).sum()})',
      flush=True)

S = {k: [np.zeros((NG, NF)) for _ in range(2)] for k in range(1, K + 1)}
W = {k: [np.zeros(NG) for _ in range(2)] for k in range(1, K + 1)}
t0 = time.time()
for wi in sel:
    f = files[wi]; grp = int(GRP_ALL[wi])
    z = np.load(f)
    X = z['X'].astype(np.float32); n = X.shape[0]
    ego = z['ego'].astype(np.int32); alt = z['alt'].astype(np.int32)
    own = z['own_gene'].astype(np.int64); gid = z['gid'].astype(np.int64)
    A = sp.csr_matrix((np.ones(len(ego), np.int8), (ego, alt)), shape=(n, n))
    A = (A + A.T).astype(bool).tocsr()
    A.setdiag(False); A.eliminate_zeros()
    deg = np.diff(A.indptr).mean()
    reach = A.copy(); cur = A.copy()
    for k in range(1, K + 1):
        if k == 1:
            Hk = A
        else:
            nxt = (cur @ A).astype(bool)
            Hk = (nxt.astype(np.int8) - nxt.multiply(reach).astype(np.int8)).tocsr()
            Hk.data = (Hk.data > 0).astype(np.int8); Hk.eliminate_zeros(); Hk = Hk.astype(bool)
            Hk.setdiag(False); Hk.eliminate_zeros()
            reach = (reach + Hk).astype(bool); cur = Hk
        Hc = Hk.tocoo()
        e, a = Hc.row.astype(np.int64), Hc.col.astype(np.int64)
        m = gid[e] != gid[a]                       # same-guide excluded at EVERY hop
        e, a = e[m], a[m]
        dg = own[a]
        R = X[e].astype(np.float64)
        for c in range(NF):
            S[k][grp][:, c] += np.bincount(dg, weights=R[:, c], minlength=NG)
        W[k][grp] += np.bincount(dg, minlength=NG)
        del Hc, R
        if k == 1:
            print(f'   {f.split("/")[-1]} grp={grp} n={n:,} deg={deg:.1f} '
                  f'hop1 edges={len(e):,} [{time.time()-t0:.0f}s]', flush=True)
    del z, X, A, reach, cur
print()


def whiten_lam(M, D, mask, sh=0.10):
    Wn = np.cov(D[mask].T) / 2.0
    Wn = (1 - sh) * Wn + sh * np.eye(Wn.shape[0]) * np.trace(Wn) / Wn.shape[0]
    Bt = np.cov(M[mask].T) - Wn / 2.0
    ev, Ev = np.linalg.eigh(Wn); ev = np.maximum(ev, 1e-12)
    Wi = Ev @ np.diag(ev ** -0.5) @ Ev.T
    Bw = Wi @ Bt @ Wi; Bw = 0.5 * (Bw + Bw.T)
    return np.sort(np.linalg.eigvalsh(Bw))[::-1]


res = {}
print(f'{"hop":<5}{"edges/gene":>12}{"reliability":>13}{"lambda_1":>11}{"#eig>0":>9}')
print('-' * 52)
for k in range(1, K + 1):
    s0 = S[k][0] / np.maximum(W[k][0], 1)[:, None]
    s1 = S[k][1] / np.maximum(W[k][1], 1)[:, None]
    s0 -= s0[orm].mean(0, keepdims=True); s1 -= s1[orm].mean(0, keepdims=True)
    nk = W[k][0] + W[k][1]
    ok = ~orm & (W[k][0] > 30) & (W[k][1] > 30)
    M = 0.5 * (s0 + s1); D = s0 - s1
    def u(Ax):
        return Ax / np.maximum(np.linalg.norm(Ax, axis=1, keepdims=True), 1e-12)
    rel = float((u(s0[ok]) * u(s1[ok])).sum(1).mean())
    lam = whiten_lam(M, D, ok)
    res[k] = dict(edges_per_gene=float(np.median(nk[ok])), reliability=rel,
                  lam1=float(lam[0]), n_pos=int((lam > 0).sum()), n_genes=int(ok.sum()))
    print(f'{k:<5}{np.median(nk[ok]):>12.0f}{rel:>13.4f}{lam[0]:>11.3f}{(lam>0).sum():>9}')
    np.savez(f'{VN}/nhop_{k}.npz', S0=s0, S1=s1, n0=W[k][0], n1=W[k][1], genes=genes)
print(f'\nrelative to hop 1:  ' +
      '  '.join(f'hop{k} lam1={res[k]["lam1"]/max(res[1]["lam1"],1e-9):.3f}x' for k in range(1, K+1)))
json.dump(res, open(f'{VN}/nhop.json', 'w'), indent=1, default=float)
print(f'wrote {VN}/nhop.json')
