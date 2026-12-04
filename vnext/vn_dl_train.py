"""vNext -- learned readout on PRIMARY (CellProfiler) features.  Runs on the A100 box.

NOT an image encoder.  The input is exactly the residual the linear estimator consumes: the
recipient cell's own 202 deposited features, tile-centred, standardised, band-0 degree partialled
out.  The model gets no information the linear estimator lacks; the only question is whether a
non-linear readout squeezes more out of the SAME numbers.

Architecture is CHANNEL-FACTORED on purpose.  Each stain gets its own encoder block and the
embedding is the concatenation of the blocks, so dims [0:16) are DAPI-only, [16:32) tubulin-only,
and so on.  That keeps the per-channel analysis (DAPI PC run, phalloidin PC run) available on the
learned readout exactly as it is on the raw features -- a monolithic 202->80 encoder would destroy
it by mixing stains in every unit.

Two arms, identical in every other respect:
  REAL   labels Y      -- does the recipient touch a different-guide donor of module m
  PERM   labels Yperm  -- same after donor genes are shuffled within tile x clone-size strata
The permuted arm carries the same class balance, the same contact-degree structure and the same
clonal geometry, so REAL minus PERM is the part that cannot be explained by any of those.

Cross-fitting is by PLATE (8 folds).  Patches nest inside wells inside plates, so a plate split is
also a clone-patch split; cell-random splits leak 42-52x.  Standardisation is fit on the training
plates of each fold and frozen before touching the held-out plate.

usage: vn_dl_train.py <cache_dir> <out_dir> [epochs]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/cache'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 30
DC = 16           # embedding dims per channel
HID = 96          # hidden width per channel block
BS = 16384
LR = 3e-4
WD = 1e-4
SEED = 20260915
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
assert dev == 'cuda', 'refusing to train on CPU'
torch.manual_seed(SEED)


def chan_of(f):
    l = f.lower()
    for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax'):
        if c in l:
            return c
    return 'shape'


def load():
    fs = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
          if not os.path.basename(f).startswith('_')]   # _modmap.npz is not a well
    z0 = np.load(fs[0], allow_pickle=True)
    FE = [str(x) for x in z0['feats']]; MODS = [str(x) for x in z0['modules']]
    X, Y, Yp, PL, PA, DG, GN = [], [], [], [], [], [], []
    for f in fs:
        z = np.load(f, allow_pickle=True)
        X.append(z['X']); Y.append(z['Y']); Yp.append(z['Yperm'])
        PL.append(np.full(len(z['X']), int(z['plate']), np.int8))
        PA.append(z['patch']); DG.append(z['deg']); GN.append(z['gene'])
    MOD = np.load(f'{CACHE}/_modmap.npz', allow_pickle=True)['MOD']
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(Yp),
            np.concatenate(PL), np.concatenate(PA), np.concatenate(DG),
            np.concatenate(GN), MOD, FE, MODS)


class ChannelEncoder(nn.Module):
    """One block per stain; embedding = concat of blocks, so channels stay separable."""
    def __init__(self, groups, nmod):
        super().__init__()
        self.groups = groups                       # list of (name, index array)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(),
                          nn.Linear(HID, DC))
            for _, ix in groups])
        D = DC * len(groups)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
                                  nn.Linear(128, nmod))

    def embed(self, x):
        return torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1)

    def forward(self, x):
        return self.head(self.embed(x))


def ap_auc(y, s):
    """Average precision and ROC AUC from raw scores."""
    y = np.asarray(y).astype(bool); s = np.asarray(s, np.float64)
    P = int(y.sum()); N = len(y) - P
    if P == 0 or N == 0:
        return float('nan'), float('nan')
    o = np.argsort(-s); ys = y[o].astype(np.float64)
    prec = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ap = float((prec * ys).sum() / P)
    asc = np.argsort(s, kind='stable')
    rank = np.empty(len(s), np.float64); rank[asc] = np.arange(1, len(s) + 1)
    auc = float((rank[y].sum() - P * (P + 1) / 2) / (P * N))
    return ap, auc


def run_arm(X, L, PL, DG, OWN, groups, MODS, arm):
    nmod = L.shape[1]
    oof = np.full((len(X), nmod), np.nan, np.float32)
    plates = np.unique(PL)
    for p in plates:
        te = PL == p; tr = ~te
        mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1.0     # frozen on train plates
        Xtr = torch.from_numpy((X[tr] - mu) / sd).to(dev)
        Xte = torch.from_numpy((X[te] - mu) / sd).to(dev)
        Ytr = torch.from_numpy(L[tr].astype(np.float32)).to(dev)
        pw = ((~L[tr]).sum(0) / np.maximum(L[tr].sum(0), 1)).astype(np.float32)
        m = ChannelEncoder(groups, nmod).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        nstep = EPOCHS * max(1, len(Xtr) // BS)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nstep, pct_start=0.15)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(pw).to(dev))
        g = torch.Generator(device=dev); g.manual_seed(SEED + int(p))
        step = 0
        m.train()
        for ep in range(EPOCHS):
            perm = torch.randperm(len(Xtr), device=dev, generator=g)
            for i in range(0, len(Xtr) - BS + 1, BS):
                b = perm[i:i + BS]
                opt.zero_grad(set_to_none=True)
                loss = lossf(m(Xtr[b]), Ytr[b])
                loss.backward(); opt.step()
                if step < nstep - 1:
                    sch.step()
                step += 1
        m.eval()
        with torch.no_grad():
            oof[te] = torch.cat([m(Xte[i:i + 65536]) for i in range(0, len(Xte), 65536)]).cpu().numpy()
        torch.save({'sd': m.state_dict(), 'mu': mu, 'std': sd,
                    'groups': [(n, ix.tolist()) for n, ix in groups]},
                   f'{OUT}/enc_{arm}_p{int(p)}.pt')
        print(f'   [{arm}] plate {int(p)} done  n_tr={tr.sum():,} n_te={te.sum():,} '
              f'loss={float(loss):.4f}', flush=True)
    res = {}
    for k, nm in enumerate(MODS):
        ok = np.isfinite(oof[:, k])
        ap, auc = ap_auc(L[ok, k], oof[ok, k])
        base = L[ok, k].mean()
        # PRIMARY: drop recipients that are themselves in this module, so the model cannot score
        # by reading the recipient's OWN perturbation instead of its neighbour's
        oo = ok & ~OWN[:, k]
        ap2, auc2 = ap_auc(L[oo, k], oof[oo, k]); base2 = L[oo, k].mean()
        res[nm] = dict(ap=ap, auc=auc, prevalence=float(base), ap_lift=float(ap / base),
                       ap_xmod=ap2, auc_xmod=auc2, prevalence_xmod=float(base2),
                       ap_lift_xmod=float(ap2 / base2), n_own_dropped=int((ok & OWN[:, k]).sum()))
    return oof, res


def deg_baseline(L, PL, DG, MODS):
    """How much of the label is predictable from contact degree alone."""
    out = {}
    for k, nm in enumerate(MODS):
        ap, auc = ap_auc(L[:, k], DG.astype(np.float64))
        out[nm] = dict(ap=ap, auc=auc, prevalence=float(L[:, k].mean()))
    return out


def main():
    t0 = time.time()
    X, Y, Yp, PL, PA, DG, GN, MOD, FE, MODS = load()
    OWN = MOD[GN.astype(np.int64)]
    ch = np.array([chan_of(f) for f in FE])
    groups = [(c, np.where(ch == c)[0]) for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax', 'shape')]
    groups = [(c, ix) for c, ix in groups if len(ix) >= 4]
    print(f'{len(X):,} rows x {X.shape[1]} feats | plates {np.unique(PL)} | '
          f'channels ' + ', '.join(f'{c}({len(ix)})' for c, ix in groups), flush=True)
    print('prevalence real ' + ', '.join(f'{m}={Y[:,k].mean():.3f}' for k, m in enumerate(MODS)))
    print('prevalence perm ' + ', '.join(f'{m}={Yp[:,k].mean():.3f}' for k, m in enumerate(MODS)),
          flush=True)

    res = {'n': int(len(X)), 'feats': FE, 'modules': MODS, 'epochs': EPOCHS,
           'dc': DC, 'degree_only': deg_baseline(Y, PL, DG, MODS)}
    print('\n--- degree-only baseline (what contact count alone buys) ---')
    for m in MODS:
        d = res['degree_only'][m]
        print(f'   {m:12s} AP={d["ap"]:.4f} (prev {d["prevalence"]:.4f}) AUC={d["auc"]:.4f}')

    for arm, L in (('real', Y), ('perm', Yp)):
        print(f'\n=== arm {arm} ===', flush=True)
        oof, r = run_arm(X, L, PL, DG, OWN, groups, MODS, arm)
        np.save(f'{OUT}/oof_{arm}.npy', oof)
        res[arm] = r
        for m in MODS:
            d = r[m]
            print(f'   {m:12s} all: AP={d["ap"]:.4f} lift {d["ap_lift"]:.2f}x AUC={d["auc"]:.4f}  |  '
                  f'own-module excluded ({d["n_own_dropped"]:,} rows): AP={d["ap_xmod"]:.4f} '
                  f'lift {d["ap_lift_xmod"]:.2f}x AUC={d["auc_xmod"]:.4f}')

    print('\n=== REAL vs PERM, own-module recipients excluded ===')
    print('    (degree, class balance and clonal geometry are matched by construction;')
    print('     own-genotype leakage is removed by the exclusion -- so any gap is neighbour signal)')
    for m in MODS:
        a, b = res['real'][m], res['perm'][m]
        print(f'   {m:12s} AUC {a["auc_xmod"]:.4f} vs {b["auc_xmod"]:.4f}  '
              f'delta {a["auc_xmod"]-b["auc_xmod"]:+.4f}   '
              f'AP lift {a["ap_lift_xmod"]:.2f}x vs {b["ap_lift_xmod"]:.2f}x')
    json.dump(res, open(f'{OUT}/train_metrics.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/train_metrics.json  [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
