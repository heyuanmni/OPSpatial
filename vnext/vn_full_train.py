"""vNext -- full-dataset training, two arms, both A100s via DDP.

ARMS
  cell    per-cell readout: predict the donor's 20-PC autonomous profile from the RECIPIENT's own
          202-feature residual.  Same hypothesis as before, now on all 33.7M cells / 23M edges
          instead of a 3.7M-row subsample, to test whether the earlier null was a data limit.
  joint   neighbourhood readout: the recipient plus a learned aggregate of its contact
          neighbourhood.  This is the hypothesis the per-cell arms could not represent -- that the
          response is legible only in the local configuration, not in one cell.

THE LEAK THE JOINT ARM MUST NOT HAVE.  Donor j's clone-mates sit next to j and therefore next to
recipient i, and their OWN autonomous phenotype reveals gene(j) with no neighbour effect involved.
Every context cell whose gene equals the donor's gene is therefore masked out of the aggregate.
Without that mask the joint arm would score well for an entirely cell-autonomous reason, and would
look like a discovery.

Each arm is run against a permuted control (donor genes shuffled within tile), on identical edges.

Gene-disjoint by construction: an edge belongs to the fold of its donor gene, so fold k trains on
edges whose donor gene lies outside fold k and is scored on edges whose donor gene lies inside it.

usage: torchrun --nproc_per_node=2 vn_full_train.py <cache> <out> [epochs] [arms]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/full_cache'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_full'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ARMS = (sys.argv[4] if len(sys.argv) > 4 else 'cell,joint').split(',')
NFOLD, NPC, K = 5, 20, 8
DC, HID, BS, LR, WD = 16, 96, 32768, 3e-4, 1e-4
SEED = 20260915

dist.init_process_group('nccl')
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(RANK)
dev = torch.device('cuda', RANK)
torch.manual_seed(SEED + RANK)
os.makedirs(OUT, exist_ok=True)


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


def chan_of(f):
    l = f.lower()
    for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax'):
        if c in l:
            return c
    return 'shape'


# ---------------------------------------------------------------- data
B = np.load('/data/opspatial_dl/dl_cache2/_basis.npz', allow_pickle=True)
FE = [str(x) for x in B['feats']]
gfold = torch.from_numpy(B['gfold'].astype(np.int64)).to(dev)
APC = np.load('/data/opspatial_dl/dl_cache2/_apc80.npz', allow_pickle=True)['APC'][:, :NPC]
APC = torch.from_numpy(APC.astype(np.float32)).to(dev)

files = sorted(glob.glob(f'{CACHE}/*.npz'))
mine = files[RANK::WORLD]                      # wells sharded across GPUs
Xs, NBs, OWN, EGO, DG, DP = [], [], [], [], [], []
off = 0
for f in mine:
    z = np.load(f)
    X = z['X']; n = X.shape[0]
    ego, alt, diff = z['ego'].astype(np.int64), z['alt'].astype(np.int64), z['diff']
    own = z['own_gene'].astype(np.int64)
    # padded neighbour table from the FULL band-0 adjacency (context graph)
    o = np.argsort(ego, kind='stable'); es, as_ = ego[o], alt[o]
    nb = np.full((n, K), -1, np.int64)
    if len(es):
        first = np.flatnonzero(np.r_[True, es[1:] != es[:-1]])
        rank_in = np.arange(len(es)) - np.repeat(first, np.diff(np.r_[first, len(es)]))
        m = rank_in < K
        nb[es[m], rank_in[m]] = as_[m]
    nb = np.where(nb >= 0, nb + off, -1)
    Xs.append(torch.from_numpy(X))
    NBs.append(torch.from_numpy(nb))
    OWN.append(torch.from_numpy(own))
    EGO.append(torch.from_numpy(ego[diff] + off))
    DG.append(torch.from_numpy(own[alt[diff]]))
    DP.append(torch.from_numpy(z['dperm'][diff].astype(np.int64)))
    off += n
    del z
X = torch.cat(Xs).to(dev); del Xs
NB = torch.cat(NBs).to(dev); del NBs
OWNG = torch.cat(OWN).to(dev); del OWN
EGO = torch.cat(EGO).to(dev)
DG = torch.cat(DG).to(dev)
DP = torch.cat(DP).to(dev)
ch = np.array([chan_of(f) for f in FE])
GR = [(c, np.where(ch == c)[0]) for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax', 'shape')]
GR = [(c, ix) for c, ix in GR if len(ix) >= 4]
GRt = [(c, torch.from_numpy(ix).to(dev)) for c, ix in GR]
nloc = torch.tensor([X.shape[0]], device=dev)
ne = torch.tensor([EGO.shape[0]], device=dev)
dist.all_reduce(nloc); dist.all_reduce(ne)
log(f'{int(nloc)//1:,} cells / {int(ne):,} training edges across {WORLD} GPUs | '
    f'K={K} context | channels ' + ', '.join(f'{c}({len(i)})' for c, i in GR))
_s1 = torch.zeros(X.shape[1], dtype=torch.float64, device=dev)
_s2 = torch.zeros_like(_s1)
for _a in range(0, X.shape[0], 1_000_000):
    _c = X[_a:_a + 1_000_000].double()
    _s1 += _c.sum(0); _s2 += (_c * _c).sum(0)
    del _c
_n = torch.tensor([float(X.shape[0])], dtype=torch.float64, device=dev)
dist.all_reduce(_s1); dist.all_reduce(_s2); dist.all_reduce(_n)
mu = (_s1 / _n).float()
sd = ((_s2 / _n) - (_s1 / _n) ** 2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)


class Enc(nn.Module):
    """Channel-factored trunk; `joint` adds a masked mean over the contact neighbourhood."""
    def __init__(self, groups, nout, joint):
        super().__init__()
        self.groups = groups; self.joint = joint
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


def batch(idx, dgene, joint):
    i = EGO[idx]
    xi = (X[i].float() - mu) / sd
    y = APC[dgene[idx]]
    if not joint:
        return xi, None, None, y
    nb = NB[i]                                     # (B,K) global cell ids, -1 padded
    ok = nb >= 0
    nbc = nb.clamp(min=0)
    # mask out any context cell carrying the DONOR's gene -- its own phenotype would reveal the
    # label with no neighbour effect involved
    ok = ok & (OWNG[nbc] != dgene[idx].unsqueeze(1))
    ctx = (X[nbc].float() - mu) / sd
    return xi, ctx, ok, y


def run(arm, joint, dgene, tag):
    res = {}
    for k in range(NFOLD):
        tr = (gfold[dgene] != k).nonzero(as_tuple=True)[0]
        te = (gfold[dgene] == k).nonzero(as_tuple=True)[0]
        m = DDP(Enc(GRt, NPC, joint).to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        _spe = torch.tensor([max(1, len(tr) // BS)], device=dev)
        dist.all_reduce(_spe, op=dist.ReduceOp.MIN)      # identical step count on every rank
        nst = EPOCHS * int(_spe)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nst, pct_start=0.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED + 100 * k + RANK)
        t0 = time.time(); m.train()
        for s in range(nst):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            xi, ctx, cm, y = batch(sel, dgene, joint)
            opt.zero_grad(set_to_none=True)
            lf(m(xi, ctx, cm), y).backward(); opt.step()
            if s < nst - 1:
                sch.step()
        m.eval()
        # out-of-fold agreement on held-out-gene edges, flat Pearson (unbiased; row-cosine is not)
        sx = sy = sxx = syy = sxy = 0.0
        nn_ = 0
        with torch.no_grad():
            for a in range(0, min(len(te), 4_000_000), 262144):
                sel = te[a:a + 262144]
                xi, ctx, cm, y = batch(sel, dgene, joint)
                p = m(xi, ctx, cm)
                sx += p.sum().item(); sy += y.sum().item()
                sxx += (p * p).sum().item(); syy += (y * y).sum().item()
                sxy += (p * y).sum().item(); nn_ += p.numel()
        t = torch.tensor([sx, sy, sxx, syy, sxy, float(nn_)], device=dev)
        dist.all_reduce(t)
        sx, sy, sxx, syy, sxy, nn_ = t.tolist()
        if nn_ < 2:
            res[k] = dict(r=float('nan'), n=0, sec=round(time.time() - t0, 1)); continue
        cov = sxy / nn_ - (sx / nn_) * (sy / nn_)
        r = cov / max(((sxx / nn_ - (sx / nn_) ** 2) ** 0.5) *
                      ((syy / nn_ - (sy / nn_) ** 2) ** 0.5), 1e-12)
        res[k] = dict(r=float(r), n=int(nn_ // NPC), sec=round(time.time() - t0, 1))
        log(f'   [{tag}] fold {k}: train {len(tr)*WORLD:,} edges  held-out {int(res[k]["n"])*WORLD:,}'
            f'  r={r:+.5f}  [{res[k]["sec"]:.0f}s]')
        if RANK == 0:
            torch.save({'sd': m.module.state_dict(), 'mu': mu.cpu().numpy(),
                        'std': sd.cpu().numpy(), 'joint': joint,
                        'groups': [(c, i.tolist()) for c, i in GR], 'nout': NPC, 'K': K},
                       f'{OUT}/full_{tag}_f{k}.pt')
    return res


ALL = {}
for arm in ARMS:
    joint = (arm == 'joint')
    log(f'\n=== arm {arm} (full data, {"joint neighbourhood" if joint else "per-cell"}) ===')
    ALL[arm] = run(arm, joint, DG, arm)
    log(f'--- {arm} permuted control ---')
    ALL[arm + '_perm'] = run(arm, joint, DP, arm + '_perm')
    a = np.mean([v['r'] for v in ALL[arm].values()])
    b = np.mean([v['r'] for v in ALL[arm + '_perm'].values()])
    log(f'   {arm}: mean r {a:+.5f}   permuted {b:+.5f}   delta {a-b:+.5f}')

if RANK == 0:
    json.dump(ALL, open(f'{OUT}/full_metrics.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/full_metrics.json', flush=True)
dist.destroy_process_group()
