"""vNext -- apply the full-data models to every edge and build split-half gene signatures.

Edge-level, because the joint arm's prediction depends on WHICH donor the edge points at (the
donor-gene context mask), so there is no single per-cell readout for it.

Gene-disjoint application: an edge is scored by the fold model whose held-out fold contains its
donor gene, so no gene's signature is ever produced by a model that trained on it.

Emits S0/S1 by plate group, exactly like vn_halfsplit.py, so the learned readout can be pushed
through the same noise-whitening and compared on equal terms with the linear one.

usage: vn_full_apply.py <arm> [cache] [encdir]
"""
import os, sys, glob, time
import numpy as np
import torch, torch.nn as nn
ARM = sys.argv[1] if len(sys.argv) > 1 else 'cell'
CACHE = sys.argv[2] if len(sys.argv) > 2 else '/mnt/SPATIAL/vnext/full_cache'
ENC = sys.argv[3] if len(sys.argv) > 3 else '/mnt/SPATIAL/vnext/dl_enc_full'
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
DC, HID = 16, 96
BASIS = sys.argv[4] if len(sys.argv) > 4 else '/data/opspatial_dl/dl_cache2/_basis.npz'
B = np.load(BASIS, allow_pickle=True)
genes = B['genes'].astype(str); NG = len(genes)
gfold = B['gfold'].astype(np.int64)
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def _log(*a):
    print(*a, flush=True)


class Enc(nn.Module):
    def __init__(self, groups, nout, joint, K):
        super().__init__()
        self.groups = groups; self.joint = joint; self.K = K
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(), nn.Linear(HID, DC))
            for _, ix in groups])
        D = DC * len(groups)
        if joint:
            self.phi = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, DC * 2))
            D = D + DC * 2
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256), nn.GELU(),
                                  nn.Linear(256, nout))

    def trunk(self, x):
        return torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1)

    def forward(self, x, ctx=None, cmask=None):
        h = self.trunk(x)
        if self.joint:
            b, k, _ = ctx.shape
            m = self.phi(self.trunk(ctx.reshape(b * k, -1))).reshape(b, k, -1)
            w = cmask.unsqueeze(-1).float()
            h = torch.cat([h, (m * w).sum(1) / w.sum(1).clamp(min=1.0)], 1)
        return self.head(h)


M_ = {}
for f in sorted(glob.glob(f'{ENC}/full_{ARM}_f*.pt')):
    ck = torch.load(f, map_location='cpu', weights_only=False)
    gr = [(n, torch.from_numpy(np.asarray(ix))) for n, ix in ck['groups']]
    m = Enc(gr, int(ck['nout']), bool(ck['joint']), int(ck['K']))
    m.load_state_dict(ck['sd']); m.eval(); m.to(dev)
    M_[int(f.rsplit('_f', 1)[1].split('.')[0])] = (m, ck['mu'], ck['std'], int(ck['nout']),
                                                   bool(ck['joint']), int(ck['K']))
assert M_, f'no encoders for {ARM} in {ENC}'
D = M_[sorted(M_)[0]][3]; JOINT = M_[sorted(M_)[0]][4]; K = M_[sorted(M_)[0]][5]
_log(f'{ARM}: {len(M_)} fold models, D={D}, joint={JOINT}, K={K}')


def partial1(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(X):
        return X - (np.stack([np.bincount(code, weights=X[:, c], minlength=nc)
                              for c in range(X.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, float).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


S = [np.zeros((NG, D)) for _ in range(2)]
W = [np.zeros(NG) for _ in range(2)]
t0 = time.time()
for f in sorted(glob.glob(f'{CACHE}/*.npz')):
    z = np.load(f)
    grp = int(GROUP[int(z['plate'])])
    X = z['X'].astype(np.float32); n = X.shape[0]
    ego = z['ego'].astype(np.int64); alt = z['alt'].astype(np.int64); diff = z['diff']
    own = z['own_gene'].astype(np.int64); tile = z['tile'].astype(np.int64)
    deg = z['deg'].astype(np.float64)
    # padded context table from the full band-0 adjacency
    nb = np.full((n, K), -1, np.int64)
    o = np.argsort(ego, kind='stable'); es, as_ = ego[o], alt[o]
    if len(es):
        first = np.flatnonzero(np.r_[True, es[1:] != es[:-1]])
        rk = np.arange(len(es)) - np.repeat(first, np.diff(np.r_[first, len(es)]))
        mk = rk < K
        nb[es[mk], rk[mk]] = as_[mk]
    e, a = ego[diff], alt[diff]
    dg = own[a]
    P = np.zeros((len(e), D), np.float64)
    for k_, (m, mu, sd, _, joint, _K) in M_.items():
        sel = np.where(gfold[dg] == k_)[0]
        if not len(sel):
            continue
        for s0 in range(0, len(sel), 131072):
            ix = sel[s0:s0 + 131072]
            xi = torch.from_numpy((X[e[ix]] - mu) / sd).to(dev)
            if joint:
                nbi = nb[e[ix]]
                ok = (nbi >= 0) & (own[np.maximum(nbi, 0)] != dg[ix][:, None])
                ctx = torch.from_numpy((X[np.maximum(nbi, 0)] - mu) / sd).to(dev)
                with torch.no_grad():
                    P[ix] = m(xi, ctx, torch.from_numpy(ok).to(dev)).cpu().numpy()
            else:
                with torch.no_grad():
                    P[ix] = m(xi).cpu().numpy()
    # The non-linearity destroys tile-centring and degree-orthogonality, so both are restored
    # before aggregating.  This is done AT EDGE LEVEL, using each edge's recipient tile and
    # recipient degree as the covariates: collapsing to a per-recipient mean first would average
    # away the per-donor specificity that is the whole point of the joint arm.
    sdv = P.std(0); sdv[sdv <= 0] = 1.0
    P = partial1(P / sdv, deg[e], tile[e])
    for c in range(D):
        S[grp][:, c] += np.bincount(dg, weights=P[:, c], minlength=NG)
    W[grp] += np.bincount(dg, minlength=NG)
    del z, X, P
    _log(f'   apply[{ARM}] {os.path.basename(f)} grp={grp} edges={len(e)} [{time.time()-t0:.0f}s]')

S0 = S[0] / np.maximum(W[0], 1)[:, None]
S1 = S[1] / np.maximum(W[1], 1)[:, None]
np.savez(f'{os.environ.get("OUTDIR","/data/opspatial_dl")}/halfsplit_full_{ARM}.npz', genes=genes, S0=S0, S1=S1,
         n0=W[0], n1=W[1], dim=D)
_log(f'wrote halfsplit_full_{ARM}.npz  median edges/gene {np.median(W[0]):.0f}/{np.median(W[1]):.0f}')
