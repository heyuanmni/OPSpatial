"""vNext -- aggregation-aware readout, at an aggregation scale where the signal actually exists.

The first attempt paired 16 recipients per half and its InfoNCE sat at ln(256)=5.545, i.e. exactly
chance: a 16-cell aggregate carries nowhere near enough signal to identify which gene was touched,
so the term contributed no gradient.  Two things were wrong and both are fixed here.

1. SCALE.  Halves are now drawn from plate GROUPS (plates 0-3 vs 4-7, the dataset's own split)
   rather than single plates, which raises the per-half pool from ~91 recipients to ~365 and lets
   each half aggregate 192 cells instead of 16.  The split stays strictly cross-batch, so a batch
   signature still cannot satisfy the objective.

2. LOSS.  InfoNCE saturates at chance and stops teaching anything once it gets there.  This uses a
   RELIABILITY RATIO instead -- between-gene variance over within-gene (split-half) variance of the
   aggregated readout.  That is the quantity retrieval mAP is downstream of, and unlike InfoNCE it
   has a usable gradient even when the two halves barely agree.

MSE against the donor's autonomous profile is retained as an anchor so all five fold models predict
into the same fixed 20-PC basis; without it each fold would choose its own rotation and the
gene-level signatures could not be pooled.

usage: vn_dl_agg2.py <cache_dir> <out_dir> [epochs] [lam] [device]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/dl_cache2'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out2'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 25
LAM = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
DEV = sys.argv[5] if len(sys.argv) > 5 else 'cuda:0'
DC, HID, BS, LR, WD = 16, 96, 16384, 3e-4, 1e-4
NFOLD, NGENE, HALF, POOL = 5, 48, 192, 448
SEED = 20260915
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])       # plate -> batch group
os.makedirs(OUT, exist_ok=True)
assert DEV.startswith('cuda'), 'refusing to train on CPU'
torch.manual_seed(SEED)


def chan_of(f):
    l = f.lower()
    for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax'):
        if c in l:
            return c
    return 'shape'


class Encoder(nn.Module):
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

    def forward(self, x):
        return self.head(torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1))


def load():
    fs = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
          if not os.path.basename(f).startswith('_')]
    K = {k: [] for k in ('X', 'T', 'Tperm', 'fmask', 'dgene', 'dgene_perm')}
    PL = []
    for f in fs:
        z = np.load(f, allow_pickle=True)
        for k in K:
            K[k].append(z[k])
        PL.append(np.full(len(z['X']), int(z['plate']), np.int8))
    out = {k: np.concatenate(v) for k, v in K.items()}
    out['plate'] = np.concatenate(PL)
    out['basis'] = np.load(f'{CACHE}/_basis.npz', allow_pickle=True)
    return out


def gene_group_index(dgene, plate, eligible, pool=POOL, seed=0):
    """(gene, batch-group) -> up to `pool` eligible recipient rows, plus validity."""
    rows, gs = [], []
    for c in range(dgene.shape[1]):
        m = (dgene[:, c] >= 0) & eligible
        rows.append(np.where(m)[0]); gs.append(dgene[m, c])
    rows = np.concatenate(rows); gs = np.concatenate(gs).astype(np.int64)
    gr = GROUP[plate[rows].astype(np.int64)]
    key = gs * 2 + gr
    o = np.argsort(key, kind='stable'); key, rows = key[o], rows[o]
    uk, start = np.unique(key, return_index=True)
    end = np.r_[start[1:], len(key)]
    ng = int(gs.max()) + 1
    IDX = np.zeros((ng, 2, pool), np.int64); OK = np.zeros((ng, 2), bool)
    rng = np.random.default_rng(seed)
    for k, a, b in zip(uk, start, end):
        g, p = divmod(int(k), 2)
        r = rows[a:b]
        if len(r) < HALF // 2:
            continue
        IDX[g, p] = rng.choice(r, pool, replace=len(r) < pool)
        OK[g, p] = True
    return IDX, OK


def reliability(uv):
    """between-gene variance / within-gene split-half variance of the aggregate."""
    mid = uv.mean(1)                                  # (G, d) gene centre
    between = ((mid - mid.mean(0)) ** 2).sum(1).mean()
    within = 0.5 * ((uv[:, 0] - uv[:, 1]) ** 2).sum(1).mean()
    return between / (within + 1e-8), between, within


def main():
    t0 = time.time()
    D = load(); B = D['basis']
    FE = [str(x) for x in B['feats']]
    ch = np.array([chan_of(f) for f in FE])
    groups = [(c, np.where(ch == c)[0]) for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax', 'shape')]
    groups = [(c, ix) for c, ix in groups if len(ix) >= 4]
    X = D['X']; fmask = D['fmask']; NPC = D['T'].shape[1]
    print(f'{len(X):,} rows | {NGENE} genes x 2 groups x {HALF} cells per contrastive step',
          flush=True)
    res = {'ngene': NGENE, 'half': HALF, 'lam': LAM, 'epochs': EPOCHS}

    for arm, Tkey, Dkey in (('agg2', 'T', 'dgene'), ('agg2perm', 'Tperm', 'dgene_perm')):
        print(f'\n=== {arm} ===', flush=True)
        Y = D[Tkey]
        oof = np.full((len(X), NPC), np.nan, np.float32)
        per = {}
        for k in range(NFOLD):
            bit = np.uint8(1 << k)
            tr = (fmask & bit) == 0
            te = fmask == bit
            mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-6] = 1.0
            IDX, OKm = gene_group_index(D[Dkey], D['plate'], tr, seed=SEED + k)
            gok = np.where(OKm.all(1))[0]
            Xall = torch.from_numpy(((X - mu) / sd).astype(np.float32)).to(DEV)
            Xtr = torch.from_numpy(((X[tr] - mu) / sd).astype(np.float32)).to(DEV)
            Ytr = torch.from_numpy(Y[tr].astype(np.float32)).to(DEV)
            IDXt = torch.from_numpy(IDX).to(DEV)
            gokt = torch.from_numpy(gok).to(DEV)
            m = Encoder(groups, NPC).to(DEV)
            opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
            nst = EPOCHS * max(1, len(Xtr) // BS)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nst, pct_start=0.15)
            g = torch.Generator(device=DEV); g.manual_seed(SEED + k)
            lossf = nn.MSELoss(); m.train(); lastr = 0.0
            for step in range(nst):
                opt.zero_grad(set_to_none=True)
                b = torch.randint(0, len(Xtr), (BS,), device=DEV, generator=g)
                lm = lossf(m(Xtr[b]), Ytr[b])
                gi = gokt[torch.randint(0, len(gokt), (NGENE,), device=DEV, generator=g)]
                sel = torch.randint(0, POOL, (NGENE, 2, HALF), device=DEV, generator=g)
                rid = torch.gather(IDXt[gi], 2, sel)
                out = m(Xall[rid.reshape(-1)]).reshape(NGENE, 2, HALF, NPC)
                ratio, bet, wit = reliability(out.mean(2))
                (lm - LAM * torch.log(ratio + 1e-8)).backward()
                opt.step()
                if step < nst - 1:
                    sch.step()
                lastr = float(ratio.detach())
            m.eval()
            del Xtr, Ytr, IDXt
            torch.cuda.empty_cache()
            with torch.no_grad():
                Xte = torch.from_numpy(((X[te] - mu) / sd).astype(np.float32)).to(DEV)
                oof[te] = torch.cat([m(Xte[i:i + 131072])
                                     for i in range(0, len(Xte), 131072)]).cpu().numpy()
                del Xte
            del Xall; torch.cuda.empty_cache()
            P, Yt = oof[te].astype(np.float64), Y[te].astype(np.float64)
            pn = np.linalg.norm(P, axis=1); yn = np.linalg.norm(Yt, axis=1)
            okr = (pn > 0) & (yn > 0)
            rc = float(((P[okr] * Yt[okr]).sum(1) / (pn[okr] * yn[okr])).mean())
            per[k] = dict(row_cos=rc, reliability=lastr, n_genes=int(len(gok)))
            torch.save({'sd': m.state_dict(), 'mu': mu, 'std': sd,
                        'groups': [(n, ix.tolist()) for n, ix in groups], 'nout': int(NPC)},
                       f'{OUT}/enc2_{arm}_f{k}.pt')
            print(f'   fold {k}: genes {len(gok)}  reliability {lastr:.4f}  row-cos {rc:+.5f}  '
                  f'[{time.time()-t0:.0f}s]', flush=True)
        res[arm] = per
        np.save(f'{OUT}/oof2_{arm}.npy', oof)
        print(f'   mean reliability {np.mean([v["reliability"] for v in per.values()]):.4f}  '
              f'mean row-cos {np.mean([v["row_cos"] for v in per.values()]):+.5f}')
    a = np.mean([v['reliability'] for v in res['agg2'].values()])
    b = np.mean([v['reliability'] for v in res['agg2perm'].values()])
    print(f'\n=== split-half reliability, real {a:.4f} vs permuted {b:.4f}  ratio {a/max(b,1e-9):.2f}x ===')
    json.dump(res, open(f'{OUT}/agg2_metrics.json', 'w'), indent=1, default=float)
    print(f'wrote {OUT}/agg2_metrics.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
