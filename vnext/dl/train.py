"""Train the invariance-constrained interaction model; return tau (the per-gene spatial embedding).

cfg toggles each built-in invariance so the ablation grid can turn them on/off:
  mask_sameguide (data-level; if False we RE-ADD same-guide edges -> leakage test)
  degree_norm, tile_center, adv (recipient-gene adversary), perm (permutation-contrastive)
Encoder is frozen (R is the input). Adversary is subsampled for cost.
"""
import os, sys, time, glob
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import vn_common as C
from model import Interaction, load_well_batch, _tile_mean
DL = f'{C.VN}/dl'
CSBINS = np.array([2, 3, 5, 9, 17])

def strat_perm(clone_ego, rng):
    s = np.digitize(clone_ego, CSBINS); perm = np.arange(len(s))
    for v in np.unique(s):
        m = np.where(s == v)[0]; perm[m] = m[rng.permutation(len(m))]
    return perm

def train_model(cfg, wells, device='cpu', epochs=20, lr=5e-3, adv_sub=8192, seed=0, log=True):
    NG = len(C.genes())
    m = Interaction(NG, d=44, nband=3, adv=cfg.get('adv', True)).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    rng = np.random.default_rng(seed); t0 = time.time()
    # cache batches lazily per epoch (stream from disk)
    for ep in range(epochs):
        order = rng.permutation(len(wells)); tot = 0.0
        for wi in order:
            b = load_well_batch(f'{DL}/{wells[wi]}.npz', device)
            ncell = b['ncell']; ego = b['ego']; kept = b['kept']
            tile = b['tile'] if cfg.get('tile_center', True) else None
            g = b['nb_gene']
            contrib = m.tau(g) * m.band_w[b['band']].unsqueeze(1)
            Rhat = torch.zeros(ncell, 44, device=device).index_add_(0, ego, contrib)
            if cfg.get('degree_norm', True): Rhat = Rhat / b['deg'].clamp(min=1).unsqueeze(1)
            R = b['R']
            if tile is not None: Rhat = Rhat - _tile_mean(Rhat, tile); R = R - _tile_mean(R, tile)
            loss = torch.nn.functional.huber_loss(Rhat[kept], R[kept])
            if cfg.get('adv', True):
                ki = torch.where(kept)[0]; sub = ki[torch.randint(len(ki), (min(adv_sub, len(ki)),), device=device)]
                from model import grad_reverse
                logits = m.adv(grad_reverse(Rhat[sub], 1.0))
                loss = loss + 0.3 * torch.nn.functional.cross_entropy(logits, b['gene_i'][sub])
            if cfg.get('perm', True):
                pe = strat_perm(b['clone_i'][ego].cpu().numpy(), rng)
                gp = g[torch.tensor(pe, device=device)]
                cp = m.tau(gp) * m.band_w[b['band']].unsqueeze(1)
                Rp = torch.zeros(ncell, 44, device=device).index_add_(0, ego, cp)
                if cfg.get('degree_norm', True): Rp = Rp / b['deg'].clamp(min=1).unsqueeze(1)
                if tile is not None: Rp = Rp - _tile_mean(Rp, tile)
                err_r = ((Rhat[kept]-R[kept])**2).mean(); err_p = ((Rp[kept]-R[kept])**2).mean()
                loss = loss + 0.5 * torch.relu(err_r - err_p)
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss)
        if log and (ep % 5 == 0 or ep == epochs-1):
            C.log(f'    ep {ep:2d} loss {tot/len(wells):.4f} [{time.time()-t0:.0f}s]')
    return m.tau.weight.detach().cpu().numpy()

if __name__ == '__main__':
    wells = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{DL}/*.npz'))]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    C.log(f'[train] {len(wells)} wells, device={dev}')
    tau = train_model(dict(degree_norm=True, tile_center=True, adv=True, perm=True), wells, dev, epochs=20)
    np.save(f'{DL}/tau_full.npy', tau); C.log('[train] saved tau_full.npy')
