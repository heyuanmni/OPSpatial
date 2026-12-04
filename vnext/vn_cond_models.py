"""vNext -- the ladder: M0/M1/M2/M3 behind one forward(batch) -> mu.

All four predict the same conditional mean of a cell's 192-feature residual given its own
perturbation, its neighbourhood composition and local density. They differ ONLY in how the
neighbourhood exposure mapping is specified (Aronow & Samii):

  M0  no gene information at all -- mu = b + C.rho.  The baseline deep models fail to beat for
      unseen genes in Ahlmann-Eltze et al. (Nat Methods 2025).  If the others do not separate
      from this, the comparison is over.
  M1  FIXED exposure: unweighted agg over neighbours, plus a rank-r bilinear receiver x sender
      interaction.  This is NCEM's linear model with X_TS (L^2 = 25.5M columns at L=5,050)
      replaced by a rank-r factorisation -- forced, not optional.  r=0 collapses to additive.
  M2  STRUCTURED exposure: density conditions multiplicatively via FiLM; the neighbour term is
      gated by a receiver-dependent sigmoid (SpilloverNet's per-neighbour gate).
  M3  LEARNED exposure: attention over neighbour tokens [V[g_j], phi(d_ij)].  Depth 1 -- hop-2
      retains -0.002% after projecting out hop-1, and shallow GNNs suffice when interference
      decays with distance.

Neighbour tokens carry NO phenotype x_j: measured, mean_j x_j predicts x_i at traceR2 0.172,
25x the autonomous effect and 861x the sender effect being estimated.

OR is the reference level: every gene embedding is returned relative to the OR-control mean, so
contrasts are OR-referenced by construction rather than by post-hoc subtraction.

Identifiability, pre-registered: (P.Q)W is invariant to diagonal rescaling, sign flips and latent
permutation, so P/Q/W are NEVER averaged or compared across folds or seeds -- only the fitted
function in the fixed feature basis is.
"""
import torch, torch.nn as nn, torch.nn.functional as Fn


class CondModel(nn.Module):
    def __init__(self, arch, NG, NF, NR, or_idx, r=32, d=64, agg='mean', hid=128):
        super().__init__()
        assert arch in ('M0', 'M0n', 'M1', 'M1n', 'M1d', 'M2', 'M3')
        assert agg in ('mean', 'sum')
        self.arch, self.agg, self.r = arch, agg, r
        self.register_buffer('or_idx', torch.as_tensor(or_idx, dtype=torch.long))
        self.b = nn.Parameter(torch.zeros(NF))
        # M2 is the only arm with a NONLINEAR density path, so its advantage over M1 confounds
        # "nonlinear density" with "gene x density interaction". M0n and M1n are the controls that
        # separate them: M0n = nonlinear density, no gene info; M1n = gene info + nonlinear density,
        # no interaction. Then M2 - M1n isolates the interaction and M0n - M0 the nonlinearity.
        self.nl = arch in ('M0n', 'M1n', 'M1d', 'M2')
        if self.nl:
            self.Crho = nn.Sequential(nn.Linear(NR, hid), nn.GELU(),
                                      nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, NF))
            nn.init.zeros_(self.Crho[-1].weight); nn.init.zeros_(self.Crho[-1].bias)
        else:
            self.Crho = nn.Linear(NR, NF, bias=False)
            nn.init.zeros_(self.Crho.weight)
        if arch in ('M0', 'M0n'):
            return
        # M1d: DIRECT full-rank gene effects. Uout = Linear(d -> NF) confines Uout(U[g]) to a
        # rank-d subspace SHARED by all 5,050 genes, so with d=64 the model cannot represent
        # arbitrary per-gene means at all -- it converges to the best rank-64 approximation, not
        # to the group mean. PCA's closed form has no such constraint. Setting d = NF and dropping
        # the projection makes the MSE optimum exactly the per-gene mean residual, which is the
        # quantity PCA computes, so the two become comparable rather than structurally different.
        self.direct = (arch == 'M1d')
        de = NF if self.direct else d
        self.U = nn.Embedding(NG, de); self.V = nn.Embedding(NG, de)
        nn.init.zeros_(self.U.weight); nn.init.zeros_(self.V.weight)
        if self.direct:
            self.Uout = self.Vout = nn.Identity()
        else:
            nn.init.normal_(self.U.weight, std=0.01); nn.init.normal_(self.V.weight, std=0.01)
            self.Uout = nn.Linear(d, NF, bias=False); self.Vout = nn.Linear(d, NF, bias=False)
            nn.init.zeros_(self.Uout.weight); nn.init.zeros_(self.Vout.weight)
        if arch in ('M1', 'M1d') and r > 0:
            self.P = nn.Embedding(NG, r); self.Q = nn.Embedding(NG, r)
            nn.init.normal_(self.P.weight, std=0.01); nn.init.normal_(self.Q.weight, std=0.01)
            self.W = nn.Linear(r, NF, bias=False); nn.init.zeros_(self.W.weight)
        if arch == 'M2':
            self.film = nn.Sequential(nn.Linear(NR, hid), nn.GELU(), nn.Linear(hid, 2 * d))
            nn.init.zeros_(self.film[-1].weight); nn.init.zeros_(self.film[-1].bias)
            self.gate = nn.Sequential(nn.Linear(d + NR, hid), nn.GELU(), nn.Linear(hid, d))
        if arch == 'M3':
            self.phi = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, d))
            self.q = nn.Linear(d + NR, d); self.k = nn.Linear(d, d)
            self.scale = d ** -0.5

    def _ref(self, emb, g):
        """OR-referenced: every embedding relative to the OR-control mean."""
        return emb(g) - emb(self.or_idx).mean(0, keepdim=True)

    def forward(self, g, rho, nbr_g, nbr_d, bidx, nb_count):
        """g (B,) own gene; rho (B,NR); nbr_g (E,) neighbour genes; nbr_d (E,) distance um;
           bidx (E,) which batch row each edge belongs to; nb_count (B,) neighbours per row."""
        B = g.shape[0]
        mu = self.b + self.Crho(rho)
        if self.arch in ('M0', 'M0n'):
            return mu
        u = self._ref(self.U, g)                                   # (B,d) self
        den = nb_count.clamp(min=1).unsqueeze(1).float() if self.agg == 'mean' else 1.0
        v = self._ref(self.V, nbr_g)                               # (E,d) sender
        if self.arch == 'M3':
            tok = v + self.phi(nbr_d.unsqueeze(1))
            qq = self.q(torch.cat([u, rho], 1))[bidx]              # (E,d)
            logit = (qq * self.k(tok)).sum(1) * self.scale
            logit = logit - logit.max().detach()
            w = logit.exp()
            Z = torch.zeros(B, device=g.device).index_add_(0, bidx, w).clamp(min=1e-9)
            a = (w / Z[bidx]).unsqueeze(1)
            e = torch.zeros(B, tok.shape[1], device=g.device).index_add_(0, bidx, a * tok)
            if self.agg == 'sum':                                  # attention x multiplicity
                e = e * nb_count.unsqueeze(1).float()
            return mu + self.Uout(u) + self.Vout(e)
        e = torch.zeros(B, v.shape[1], device=g.device).index_add_(0, bidx, v) / den
        if self.arch in ('M1', 'M1n', 'M1d'):
            mu = mu + self.Uout(u) + self.Vout(e)
            if self.r > 0:
                p = self._ref(self.P, g)[bidx]                     # (E,r)
                q = self._ref(self.Q, nbr_g)                       # (E,r)
                inter = torch.zeros(B, self.r, device=g.device).index_add_(0, bidx, p * q) / den
                mu = mu + self.W(inter)
            return mu
        # M2: FiLM on density, receiver-dependent gate on the neighbour term
        gb = self.film(rho); gam, bet = gb.chunk(2, 1)
        h = (1 + gam) * u + bet
        gt = torch.sigmoid(self.gate(torch.cat([u, rho], 1)))
        return mu + self.Uout(h) + self.Vout(gt * e)


def build_batch(sel, indptr, indices, edist, device):
    """Gather variable-length neighbour lists for a batch of cells (CSR segment gather)."""
    st = indptr[sel]; deg = indptr[sel + 1] - st
    tot = int(deg.sum())
    if tot == 0:
        z = torch.zeros(0, dtype=torch.long, device=device)
        return z, torch.zeros(0, device=device), z, deg
    bidx = torch.repeat_interleave(torch.arange(len(sel), device=device), deg)
    offs = torch.cat([torch.zeros(1, dtype=deg.dtype, device=device), deg.cumsum(0)[:-1]])
    pos = torch.arange(tot, device=device) - offs.repeat_interleave(deg) + st.repeat_interleave(deg)
    return indices[pos], edist[pos], bidx, deg
