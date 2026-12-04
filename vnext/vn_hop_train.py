"""vNext -- 1-hop vs 2-hop model arms, full data, both A100s.

The donor edge is unchanged: band-0, different-guide, target = the donor's 20-PC autonomous
profile. Only the CONTEXT the model may condition on differs:

  hop1   recipient's own features + a masked aggregate over its 1-hop context (0-32 um)
  hop2   the same, plus a SEPARATE masked aggregate over its 2-hop context

Context comes from the 0-32 um graph (deg1 3.4, deg2 4.2) rather than the band-0 contact graph
(deg 1.61, 15.7% of cells isolated), which is too sparse to aggregate over at all.

LEAK CONTROL: every context cell carrying the DONOR's gene is masked out, at BOTH hops. Clones are
spatially contiguous, so a donor's clone-mates are MORE likely to appear at hop 2 than hop 1, and
their own autonomous phenotype would reveal the label with no neighbour effect involved.

Each arm runs against a permuted control on identical edges. Folds are gene-disjoint by donor gene.

usage: torchrun --nproc_per_node=2 vn_hop_train.py <cache> <out> [epochs] [arms]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/full_cache'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_hop'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12
ARMS = (sys.argv[4] if len(sys.argv) > 4 else 'hop1,hop2').split(',')
NFOLD, NPC, KC = 5, 20, 12
DC, HID, BS, LR, WD = 16, 96, 16384, 3e-4, 1e-4
SEED = 20260915
dist.init_process_group('nccl')
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(RANK); dev = torch.device('cuda', RANK)
torch.manual_seed(SEED + RANK); os.makedirs(OUT, exist_ok=True)


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


def chan_of(f):
    l = f.lower()
    for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax'):
        if c in l:
            return c
    return 'shape'


B = np.load('/data/opspatial_dl/dl_cache2/_basis.npz', allow_pickle=True)
FE = [str(x) for x in B['feats']]
gfold = torch.from_numpy(B['gfold'].astype(np.int64)).to(dev)
APC = torch.from_numpy(np.load('/data/opspatial_dl/dl_cache2/_apc80.npz',
                               allow_pickle=True)['APC'][:, :NPC].astype(np.float32)).to(dev)
files = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
         if not os.path.basename(f).startswith(('hop2_', 'ctx_'))]
mine = files[RANK::WORLD]
Xs, N1, N2, OWN, EGO, DG, DP = [], [], [], [], [], [], []
off = 0
for f in mine:
    z = np.load(f); X = z['X']; n = X.shape[0]
    ctx = np.load(f'{CACHE}/ctx_{os.path.basename(f)[:-4]}.npz')
    own = z['own_gene'].astype(np.int64); diff = z['diff']
    alt = z['alt'].astype(np.int64); ego = z['ego'].astype(np.int64)
    for arr, dst in ((ctx['nb1'], N1), (ctx['nb2'], N2)):
        a = arr.astype(np.int64)
        dst.append(torch.from_numpy(np.where(a >= 0, a + off, -1)))
    Xs.append(torch.from_numpy(X)); OWN.append(torch.from_numpy(own))
    EGO.append(torch.from_numpy(ego[diff] + off))
    DG.append(torch.from_numpy(own[alt[diff]]))
    DP.append(torch.from_numpy(z['dperm'][diff].astype(np.int64)))
    off += n; del z, ctx
X = torch.cat(Xs).to(dev); del Xs
NB1 = torch.cat(N1).to(dev); NB2 = torch.cat(N2).to(dev); del N1, N2
OWNG = torch.cat(OWN).to(dev); del OWN
EGO = torch.cat(EGO).to(dev); DG = torch.cat(DG).to(dev); DP = torch.cat(DP).to(dev)
ch = np.array([chan_of(f) for f in FE])
GR = [(c, torch.from_numpy(np.where(ch == c)[0]).to(dev))
      for c in ('dapi', 'tubulin', 'phalloidin', 'gh2ax', 'shape') if (ch == c).sum() >= 4]
ne = torch.tensor([EGO.shape[0]], device=dev); dist.all_reduce(ne)
log(f'{int(ne):,} training edges | context deg1 {(NB1>=0).float().sum(1).mean():.1f} '
    f'deg2 {(NB2>=0).float().sum(1).mean():.1f}')
_s1 = torch.zeros(X.shape[1], dtype=torch.float64, device=dev); _s2 = torch.zeros_like(_s1)
for a in range(0, X.shape[0], 1_000_000):
    c = X[a:a + 1_000_000].double(); _s1 += c.sum(0); _s2 += (c * c).sum(0); del c
_n = torch.tensor([float(X.shape[0])], dtype=torch.float64, device=dev)
dist.all_reduce(_s1); dist.all_reduce(_s2); dist.all_reduce(_n)
mu = (_s1 / _n).float(); sd = ((_s2 / _n) - (_s1 / _n) ** 2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)


class Enc(nn.Module):
    def __init__(self, groups, nout, nhop):
        super().__init__()
        self.groups = groups; self.nhop = nhop
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(len(ix), HID), nn.GELU(), nn.LayerNorm(HID),
                          nn.Linear(HID, HID), nn.GELU(), nn.Linear(HID, DC)) for _, ix in groups])
        D = DC * len(groups)
        self.phi = nn.ModuleList([nn.Sequential(nn.Linear(D, 128), nn.GELU(),
                                                nn.Linear(128, DC * 2)) for _ in range(nhop)])
        self.head = nn.Sequential(nn.LayerNorm(D + nhop * DC * 2),
                                  nn.Linear(D + nhop * DC * 2, 256), nn.GELU(),
                                  nn.Linear(256, nout))

    def trunk(self, x):
        return torch.cat([b(x[:, ix]) for b, (_, ix) in zip(self.blocks, self.groups)], 1)

    def forward(self, x, ctxs, masks):
        h = [self.trunk(x)]
        for j in range(self.nhop):
            c, m = ctxs[j], masks[j]
            b, k, _ = c.shape
            e = self.phi[j](self.trunk(c.reshape(b * k, -1))).reshape(b, k, -1)
            w = m.unsqueeze(-1).float()
            h.append((e * w).sum(1) / w.sum(1).clamp(min=1.0))
        return self.head(torch.cat(h, 1))


def batch(idx, dgene, nhop):
    i = EGO[idx]; xi = (X[i].float() - mu) / sd
    y = APC[dgene[idx]]
    ctxs, masks = [], []
    for tbl in ([NB1] if nhop == 1 else [NB1, NB2])[:nhop]:
        nb = tbl[i]; ok = nb >= 0
        nbc = nb.clamp(min=0)
        ok = ok & (OWNG[nbc] != dgene[idx].unsqueeze(1))   # donor-gene leak mask, every hop
        ctxs.append((X[nbc].float() - mu) / sd); masks.append(ok)
    return xi, ctxs, masks, y


def run(tag, nhop, dgene):
    res = {}
    for k in range(NFOLD):
        tr = (gfold[dgene] != k).nonzero(as_tuple=True)[0]
        te = (gfold[dgene] == k).nonzero(as_tuple=True)[0]
        m = DDP(Enc(GR, NPC, nhop).to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        spe = torch.tensor([max(1, len(tr) // BS)], device=dev)
        dist.all_reduce(spe, op=dist.ReduceOp.MIN)
        nst = EPOCHS * int(spe)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nst, pct_start=0.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED + 100 * k + RANK)
        t0 = time.time(); m.train()
        for s in range(nst):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            xi, c_, mk, y = batch(sel, dgene, nhop)
            opt.zero_grad(set_to_none=True); lf(m(xi, c_, mk), y).backward(); opt.step()
            if s < nst - 1:
                sch.step()
        m.eval()
        sx = sy = sxx = syy = sxy = 0.0; nn_ = 0
        with torch.no_grad():
            for a in range(0, min(len(te), 3_000_000), 131072):
                sel = te[a:a + 131072]
                xi, c_, mk, y = batch(sel, dgene, nhop)
                p = m(xi, c_, mk)
                sx += p.sum().item(); sy += y.sum().item(); sxx += (p * p).sum().item()
                syy += (y * y).sum().item(); sxy += (p * y).sum().item(); nn_ += p.numel()
        t = torch.tensor([sx, sy, sxx, syy, sxy, float(nn_)], device=dev); dist.all_reduce(t)
        sx, sy, sxx, syy, sxy, nn_ = t.tolist()
        r = (sxy / nn_ - sx / nn_ * sy / nn_) / max(((sxx / nn_ - (sx / nn_) ** 2) ** 0.5) *
                                                    ((syy / nn_ - (sy / nn_) ** 2) ** 0.5), 1e-12)
        res[k] = dict(r=float(r), sec=round(time.time() - t0, 1))
        log(f'   [{tag}] fold {k}: r={r:+.5f}  [{res[k]["sec"]:.0f}s]')
        if RANK == 0:
            torch.save({'sd': m.module.state_dict(), 'mu': mu.cpu().numpy(),
                        'std': sd.cpu().numpy(), 'nhop': nhop, 'K': KC,
                        'groups': [(c, i.cpu().tolist()) for c, i in GR], 'nout': NPC},
                       f'{OUT}/hop_{tag}_f{k}.pt')
    return res


ALL = {}
for arm in ARMS:
    nh = 1 if arm == 'hop1' else 2
    log(f'\n=== {arm} ({nh}-hop context) ===')
    ALL[arm] = run(arm, nh, DG)
    log(f'--- {arm} permuted ---')
    ALL[arm + '_perm'] = run(arm + '_perm', nh, DP)
    a = np.mean([v['r'] for v in ALL[arm].values()])
    b = np.mean([v['r'] for v in ALL[arm + '_perm'].values()])
    log(f'   {arm}: r {a:+.5f}  perm {b:+.5f}  delta {a-b:+.5f}')
if RANK == 0:
    json.dump(ALL, open(f'{OUT}/hop_metrics.json', 'w'), indent=1, default=float)
    print(f'\nwrote {OUT}/hop_metrics.json', flush=True)
dist.destroy_process_group()
