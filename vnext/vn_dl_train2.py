"""vNext -- learned readout, curation-free supervision, gene-disjoint folds.  A100 box.

Two learned arms plus the linear control they have to beat:

  donor   channel-factored MLP: recipient's own 202 features -> the 20-PC autonomous profile of
          the donor it is touching.  Supervision comes from the screen's design, not from a gene
          list, so nothing about CORUM enters training and the recipe ports to any pooled screen.
  perm    identical, with donor genes shuffled within tile.  Same rows, same degree structure,
          same clonal geometry.
  agg     same network and same fixed output basis, but trained with an AGGREGATION-AWARE loss:
          MSE anchors the basis, and an InfoNCE term requires that two disjoint samples of a
          gene's recipients -- drawn from DIFFERENT PLATES -- aggregate to matching readouts while
          differing from other genes'.  That is the property mAP actually measures, and the
          cross-plate split stops the model from satisfying it with a batch signature.
  ae      autoencoder 202 -> 80 -> 202, no labels at all, one model on every cell.  The direct
          non-linear analogue of PCA-80: if a learned basis beats PCA purely as compression, this
          is the arm that shows it, and it cannot leak anything because it never sees a label.

GENE-DISJOINT FOLDS.  Model k trains only on rows whose donors avoid gene-fold k entirely, and is
scored only on rows whose donors lie wholly inside fold k.  So every reported number is on genes
the model never saw.

The readout shipped downstream is the 20-d PREDICTION, not a hidden layer.  That matters: the five
fold models are independently initialised, so their hidden spaces are mutually unaligned and
averaging them across genes would mix incomparable bases.  Predictions live in one fixed basis --
the autonomous PCs -- by construction.

usage: vn_dl_train2.py <cache_dir> <out_dir> [epochs]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/dl_cache2'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out2'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 25
DC, HID, BS, LR, WD = 16, 96, 16384, 3e-4, 1e-4
NFOLD, AEDIM = 5, 80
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
          if not os.path.basename(f).startswith('_')]
    B = np.load(f'{CACHE}/_basis.npz', allow_pickle=True)
    K = {k: [] for k in ('X', 'T', 'Tperm', 'ndon', 'fmask', 'deg', 'gene', 'patch',
                         'dgene', 'dgene_perm')}
    PL = []
    for f in fs:
        z = np.load(f, allow_pickle=True)
        for k in K:
            K[k].append(z[k])
        PL.append(np.full(len(z['X']), int(z['plate']), np.int8))
    out = {k: np.concatenate(v) for k, v in K.items()}
    out['plate'] = np.concatenate(PL)
    return out, B


class Encoder(nn.Module):
    """Channel-factored trunk; `groups` may be one channel or all of them."""
    def __init__(self, groups, nout):
        super().__init__()
        self.groups = groups
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(), nn.Linear(HID, DC))
            for _, ix in groups])
        D = DC * len(groups)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
                                  nn.Linear(128, nout))

    def embed(self, x):
        return torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1)

    def forward(self, x):
        return self.head(self.embed(x))


class AE(nn.Module):
    def __init__(self, nin, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nin, 256), nn.GELU(), nn.LayerNorm(256),
                                 nn.Linear(256, 160), nn.GELU(), nn.Linear(160, d))
        self.dec = nn.Sequential(nn.Linear(d, 160), nn.GELU(), nn.Linear(160, 256), nn.GELU(),
                                 nn.Linear(256, nin))

    def forward(self, x):
        z = self.enc(x)
        return z, self.dec(z)


def fit(Xtr, Ytr, groups, nout, seed, epochs):
    m = Encoder(groups, nout).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    nstep = epochs * max(1, len(Xtr) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nstep, pct_start=0.15)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    lossf = nn.MSELoss()
    step = 0; m.train()
    for _ in range(epochs):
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
    return m, float(loss.detach())


def predict(m, X, bs=131072):
    with torch.no_grad():
        return torch.cat([m(X[i:i + bs]) for i in range(0, len(X), bs)])


def score(P, Y):
    """Out-of-fold agreement between predicted and true donor profile."""
    P = P.astype(np.float64); Y = Y.astype(np.float64)
    pf, yf = P.ravel(), Y.ravel()
    r = float(np.corrcoef(pf, yf)[0, 1]) if pf.std() > 0 else 0.0
    # per-row cosine, the quantity that actually matters for the aggregated signature
    pn = np.linalg.norm(P, axis=1); yn = np.linalg.norm(Y, axis=1)
    ok = (pn > 0) & (yn > 0)
    cosm = float(((P[ok] * Y[ok]).sum(1) / (pn[ok] * yn[ok])).mean()) if ok.any() else 0.0
    ss = float(1.0 - ((P - Y) ** 2).sum() / max(((Y - Y.mean(0)) ** 2).sum(), 1e-30))
    return dict(pearson_flat=r, mean_row_cosine=cosm, r2=ss, n=int(len(P)))


def build_gene_index(dgene, plate, eligible, npl=8, pool=32, seed=0):
    """(gene, plate) -> up to `pool` eligible row ids, plus a validity mask."""
    rows, gs = [], []
    for c in range(dgene.shape[1]):
        m = (dgene[:, c] >= 0) & eligible
        rows.append(np.where(m)[0]); gs.append(dgene[m, c])
    rows = np.concatenate(rows); gs = np.concatenate(gs).astype(np.int64)
    pl = plate[rows].astype(np.int64)
    key = gs * npl + pl
    o = np.argsort(key, kind='stable'); key, rows = key[o], rows[o]
    uk, start = np.unique(key, return_index=True)
    end = np.r_[start[1:], len(key)]
    ng = int(gs.max()) + 1
    IDX = np.zeros((ng, npl, pool), np.int64); OK = np.zeros((ng, npl), bool)
    rng = np.random.default_rng(seed)
    for k, a, b in zip(uk, start, end):
        g, p = divmod(int(k), npl)
        r = rows[a:b]
        if len(r) < 4:
            continue
        IDX[g, p] = r[rng.integers(0, len(r), pool)] if len(r) < pool else \
            rng.choice(r, pool, replace=False)
        OK[g, p] = True
    return IDX, OK


def fit_agg(Xtr_t, Ytr_t, Xall_t, IDX, OK, groups, nout, seed, epochs, nsteps,
            ngene=256, half=16, tau=0.1, lam=1.0):
    """MSE anchors the output basis; InfoNCE sharpens the gene-level aggregate."""
    m = Encoder(groups, nout).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nsteps, pct_start=0.15)
    g = torch.Generator(device=dev); g.manual_seed(seed)
    lossf = nn.MSELoss(); ce = nn.CrossEntropyLoss()
    gok = np.where(OK.sum(1) >= 2)[0]
    IDXt = torch.from_numpy(IDX).to(dev); OKt = torch.from_numpy(OK).to(dev)
    gokt = torch.from_numpy(gok).to(dev)
    m.train(); last = (0.0, 0.0)
    for step in range(nsteps):
        opt.zero_grad(set_to_none=True)
        b = torch.randint(0, len(Xtr_t), (BS,), device=dev, generator=g)
        lm = lossf(m(Xtr_t[b]), Ytr_t[b])
        gi = gokt[torch.randint(0, len(gokt), (ngene,), device=dev, generator=g)]
        # two DISTINCT plates per gene: rank valid plates by noise, take the top two
        r = torch.rand(ngene, OKt.shape[1], device=dev, generator=g)
        r = r.masked_fill(~OKt[gi], -1.0)
        p2 = r.topk(2, dim=1).indices                                  # (ngene, 2)
        sel = torch.randint(0, IDXt.shape[2], (ngene, 2, half), device=dev, generator=g)
        rid = torch.gather(IDXt[gi.unsqueeze(1), p2], 2, sel)           # (ngene, 2, half)
        out = m(Xall_t[rid.reshape(-1)]).reshape(ngene, 2, half, nout)
        uv = out.mean(2)                                                # (ngene, 2, nout)
        u = nn.functional.normalize(uv[:, 0], dim=1)
        v = nn.functional.normalize(uv[:, 1], dim=1)
        lg = u @ v.t() / tau
        tgt = torch.arange(ngene, device=dev)
        lc = 0.5 * (ce(lg, tgt) + ce(lg.t(), tgt))
        (lm + lam * lc).backward(); opt.step()
        if step < nsteps - 1:
            sch.step()
        last = (float(lm.detach()), float(lc.detach()))
    m.eval()
    return m, last


def main():
    t0 = time.time()
    D, B = load()
    FE = [str(x) for x in B['feats']]
    ch = np.array([chan_of(f) for f in FE])
    groups = [(c, np.where(ch == c)[0]) for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax', 'shape')]
    groups = [(c, ix) for c, ix in groups if len(ix) >= 4]
    X = D['X']; fmask = D['fmask']; NPC = D['T'].shape[1]
    print(f'{len(X):,} rows x {X.shape[1]} feats -> {NPC} target PCs | '
          f'channels ' + ', '.join(f'{c}({len(ix)})' for c, ix in groups), flush=True)
    print(f'median donors per recipient: {np.median(D["ndon"]):.0f}  '
          f'rows with a single donor: {100*np.mean([bin(int(v)).count("1")==1 for v in fmask[:100000]]):.0f}%',
          flush=True)

    res = {'n': int(len(X)), 'npc': int(NPC), 'epochs': EPOCHS,
           'target_ve': float(B['ve']), 'folds': NFOLD}

    # The autoencoder arm lives in vn_dl_ae2.py: the version that ran here used LayerNorm
    # in the encoder, which strips each cell's scale and made it reconstruct WORSE than
    # PCA-80 (ratio 1.66).  That is an optimiser artefact, not a fact about non-linearity.

    # ---------- supervised donor-profile arms, gene-disjoint ----------
    for arm, Tkey in (('donor', 'T'), ('agg', 'T'), ('perm', 'Tperm')):
        print(f'\n=== arm {arm} (gene-disjoint, {NFOLD} folds) ===', flush=True)
        Y = D[Tkey]
        oof = np.full((len(X), NPC), np.nan, np.float32)
        per = {}
        for k in range(NFOLD):
            bit = np.uint8(1 << k)
            tr = (fmask & bit) == 0            # donors avoid fold k entirely
            te = fmask == bit                  # donors lie wholly inside fold k
            mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1.0
            Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(dev)
            Ytr = torch.from_numpy(Y[tr].astype(np.float32)).to(dev)
            if arm == 'agg':
                Xall = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(dev)
                IDX, OKm = build_gene_index(D['dgene'], D['plate'], tr, seed=SEED + k)
                nst = EPOCHS * max(1, len(Xtr) // BS)
                m, (l1, l2) = fit_agg(Xtr, Ytr, Xall, IDX, OKm, groups, NPC,
                                      SEED + k, EPOCHS, nst)
                ls = l1; print(f'      agg fold {k}: mse {l1:.4f} infonce {l2:.4f}', flush=True)
                del Xall
            else:
                m, ls = fit(Xtr, Ytr, groups, NPC, SEED + k, EPOCHS)
            del Xtr, Ytr; torch.cuda.empty_cache()
            Xte = torch.from_numpy(((X[te] - mu) / sd).astype(np.float32)).to(dev)
            oof[te] = predict(m, Xte).cpu().numpy()
            del Xte; torch.cuda.empty_cache()
            per[k] = score(oof[te], Y[te])
            torch.save({'sd': m.state_dict(), 'mu': mu, 'std': sd,
                        'groups': [(n, ix.tolist()) for n, ix in groups], 'nout': int(NPC)},
                       f'{OUT}/enc2_{arm}_f{k}.pt')
            print(f'   fold {k}: train {tr.sum():,} / held-out {te.sum():,}  loss {ls:.4f}  '
                  f'row-cos {per[k]["mean_row_cosine"]:+.5f}  r {per[k]["pearson_flat"]:+.5f}',
                  flush=True)
        ok = np.isfinite(oof[:, 0])
        res[arm] = dict(overall=score(oof[ok], Y[ok]), per_fold=per)
        np.save(f'{OUT}/oof2_{arm}.npy', oof)
        o = res[arm]['overall']
        print(f'   ALL held-out: row-cos {o["mean_row_cosine"]:+.5f}  '
              f'r {o["pearson_flat"]:+.5f}  R2 {o["r2"]:+.6f}  n={o["n"]:,}')

    b = res['perm']['overall']
    print('\n=== held-out genes only, each learned arm against the permuted null ===')
    for arm in ('donor', 'agg'):
        a = res[arm]['overall']
        print(f'   {arm:6s} row-cos {a["mean_row_cosine"]:+.5f} vs perm {b["mean_row_cosine"]:+.5f}'
              f'  delta {a["mean_row_cosine"]-b["mean_row_cosine"]:+.5f}   '
              f'r {a["pearson_flat"]:+.5f} vs {b["pearson_flat"]:+.5f}  '
              f'delta {a["pearson_flat"]-b["pearson_flat"]:+.5f}')
    json.dump(res, open(f'{OUT}/train2_metrics.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/train2_metrics.json  [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
