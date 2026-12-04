"""Downstream invariance-constrained interaction model (frozen encoder input).

R_hat_i = tile_center( (1/deg_i) * sum_{j in N(i)} band_w[band_ij] * tau[gene_j] )
  - degree normalisation  -> density-invariant (exact; degree is label-invariant)
  - same-guide edges pre-masked in the data -> clonality shortcut blocked (hard)
  - tile centring of R and R_hat -> field-of-view invariant
  - gradient-reversed adversarial head predicts recipient's OWN gene from the aggregate -> the
    neighbour representation is pushed to carry no recipient-genotype info (soft backstop)
tau[g] (NG x d) is the learned SPATIAL EMBEDDING scored by mAP.
Permutation-contrastive term: donor labels permuted within clone-size strata must fit worse.
"""
import numpy as np, torch, torch.nn as nn
from torch.autograd import Function

class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None
def grad_reverse(x, lam=1.0): return GradReverse.apply(x, lam)

class Interaction(nn.Module):
    def __init__(self, NG, d=44, nband=3, adv=True):
        super().__init__()
        self.tau = nn.Embedding(NG, d); nn.init.normal_(self.tau.weight, 0, 1e-3)
        self.band_w = nn.Parameter(torch.tensor([1.0, 0.5, 0.25][:nband]))
        self.adv = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, NG)) if adv else None
        self.d = d; self.NG = NG

    def aggregate(self, ego, nb_gene, band, deg, ncell, tile=None, R=None, perm_gene=None):
        g = perm_gene if perm_gene is not None else nb_gene
        contrib = self.tau(g) * self.band_w[band].unsqueeze(1)          # (E,d)
        Rhat = torch.zeros(ncell, self.d, device=contrib.device)
        Rhat.index_add_(0, ego, contrib)
        Rhat = Rhat / deg.clamp(min=1).unsqueeze(1)                     # degree-normalise (invariance)
        if tile is not None:                                            # field-of-view centring
            Rhat = Rhat - _tile_mean(Rhat, tile)
        return Rhat

    def forward(self, batch):
        ncell = batch['ncell']; ego = batch['ego']; kept = batch['kept']
        Rhat = self.aggregate(ego, batch['nb_gene'], batch['band'], batch['deg'], ncell,
                              tile=batch.get('tile'))
        R = batch['R']
        if batch.get('tile') is not None: R = R - _tile_mean(R, batch['tile'])
        loss_fit = nn.functional.huber_loss(Rhat[kept], R[kept])
        out = {'loss_fit': loss_fit}
        if self.adv is not None:                                        # clonality/genotype adversary
            logits = self.adv(grad_reverse(Rhat[kept], 1.0))
            out['loss_adv'] = nn.functional.cross_entropy(logits, batch['gene_i'][kept])
        if batch.get('perm_gene') is not None:                          # permutation-contrastive
            Rp = self.aggregate(ego, batch['perm_gene'], batch['band'], batch['deg'], ncell,
                               tile=batch.get('tile'))
            err_real = ((Rhat[kept]-R[kept])**2).mean()
            err_perm = ((Rp[kept]-R[kept])**2).mean()
            out['loss_perm'] = torch.relu(err_real - err_perm + 0.0)     # real must fit >= as well
        return out

def _tile_mean(X, tile):
    nt = int(tile.max()) + 1
    s = torch.zeros(nt, X.shape[1], device=X.device).index_add_(0, tile, X)
    c = torch.zeros(nt, device=X.device).index_add_(0, tile, torch.ones_like(tile, dtype=X.dtype)).clamp(min=1)
    return (s / c.unsqueeze(1))[tile]

def load_well_batch(path, device='cpu'):
    z = np.load(path)
    ncell = int(z['R'].shape[0])
    ego = np.repeat(np.arange(ncell), z['degree_i'])                    # from CSR ptr
    return dict(ncell=ncell,
                R=torch.tensor(z['R'], device=device),
                ego=torch.tensor(ego, dtype=torch.long, device=device),
                nb_gene=torch.tensor(z['nb_gene'], dtype=torch.long, device=device),
                band=torch.tensor(z['nb_band'].astype(np.int64), device=device),
                deg=torch.tensor(z['degree_i'].astype(np.float32), device=device),
                kept=torch.tensor(z['kept'], device=device),
                gene_i=torch.tensor(z['gene_i'].astype(np.int64), device=device),
                tile=torch.tensor(z['tile_i'].astype(np.int64), device=device),
                clone_i=torch.tensor(z['clone_i'].astype(np.int64), device=device))
