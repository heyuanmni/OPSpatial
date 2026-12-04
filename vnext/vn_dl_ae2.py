"""vNext -- unsupervised non-linear basis, done properly.

The first attempt reconstructed 1.66x WORSE than PCA-80, which cannot be a property of
autoencoders (one can represent any linear map, so it should match PCA at worst).  The cause was
LayerNorm in the encoder path: it removes each cell's mean and scale, and the decoder then has to
guess back the very magnitudes reconstruction is scored on.

This version drops the normalisation, widens the trunk, trains longer, and carries a LINEAR
autoencoder as a sanity check -- a linear AE must land on PCA's reconstruction error, so if it
does not, the optimiser is at fault and no conclusion about non-linearity is safe.

usage: vn_dl_ae2.py <cache_dir> <out_dir> [dim] [epochs] [device]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/dl_cache2'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out2'
DIM = int(sys.argv[3]) if len(sys.argv) > 3 else 80
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 80
DEV = sys.argv[5] if len(sys.argv) > 5 else 'cuda:0'
BS, SEED = 16384, 20260915
os.makedirs(OUT, exist_ok=True)
assert DEV.startswith('cuda'), 'refusing to train on CPU'
torch.manual_seed(SEED)


class AE(nn.Module):
    def __init__(self, nin, d, linear=False):
        super().__init__()
        if linear:
            self.enc = nn.Linear(nin, d, bias=True)
            self.dec = nn.Linear(d, nin, bias=True)
        else:
            self.enc = nn.Sequential(nn.Linear(nin, 512), nn.GELU(),
                                     nn.Linear(512, 256), nn.GELU(), nn.Linear(256, d))
            self.dec = nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                     nn.Linear(256, 512), nn.GELU(), nn.Linear(512, nin))

    def forward(self, x):
        z = self.enc(x)
        return z, self.dec(z)


def train(Xt, nin, linear, epochs, lr, tag):
    m = AE(nin, DIM, linear).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.0)
    nstep = epochs * max(1, len(Xt) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=nstep, pct_start=0.1)
    g = torch.Generator(device=DEV); g.manual_seed(SEED)
    lf = nn.MSELoss(); step = 0; t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), device=DEV, generator=g)
        for i in range(0, len(Xt) - BS + 1, BS):
            b = perm[i:i + BS]
            opt.zero_grad(set_to_none=True)
            _z, xh = m(Xt[b]); loss = lf(xh, Xt[b]); loss.backward(); opt.step()
            if step < nstep - 1:
                sch.step()
            step += 1
        if (ep + 1) % 20 == 0:
            print(f'   [{tag}] epoch {ep+1}/{epochs} loss {float(loss):.5f} '
                  f'[{time.time()-t0:.0f}s]', flush=True)
    m.eval()
    with torch.no_grad():
        mse = torch.cat([((m(Xt[i:i + 131072])[1] - Xt[i:i + 131072]) ** 2).mean(1)
                         for i in range(0, len(Xt), 131072)]).mean().item()
    return m, float(mse)


def main():
    fs = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
          if not os.path.basename(f).startswith('_')]
    X = np.concatenate([np.load(f)['X'] for f in fs])
    mu = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0
    Xs = ((X - mu) / sd).astype(np.float32)
    nin = X.shape[1]
    ev = np.linalg.eigvalsh(np.cov(Xs.T.astype(np.float64)))[::-1]
    pca = float(ev[DIM:].sum() / nin)
    print(f'{len(X):,} rows x {nin} feats | PCA-{DIM} recon MSE {pca:.5f}', flush=True)
    Xt = torch.from_numpy(Xs).to(DEV); del Xs

    lin, mlin = train(Xt, nin, True, max(20, EPOCHS // 3), 3e-3, 'linear')
    print(f'   LINEAR AE  MSE {mlin:.5f}  ratio to PCA {mlin/pca:.3f}  '
          f'(must be ~1.00 or the optimiser is the problem)', flush=True)
    nl, mnl = train(Xt, nin, False, EPOCHS, 1e-3, 'nonlin')
    print(f'   NONLIN AE  MSE {mnl:.5f}  ratio to PCA {mnl/pca:.3f}', flush=True)

    torch.save({'sd': nl.state_dict(), 'mu': mu, 'std': sd, 'dim': DIM, 'arch': 'wide_nonorm'},
               f'{OUT}/ae2.pt')
    json.dump(dict(pca_mse=pca, linear_ae_mse=mlin, nonlinear_ae_mse=mnl,
                   linear_ratio=mlin / pca, nonlinear_ratio=mnl / pca, dim=DIM, epochs=EPOCHS),
              open(f'{OUT}/ae2_metrics.json', 'w'), indent=1)
    print(f'wrote {OUT}/ae2.pt')


if __name__ == '__main__':
    main()
