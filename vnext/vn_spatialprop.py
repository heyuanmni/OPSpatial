"""vNext -- SpatialProp-style: predict the masked centre cell from its neighbourhood's composition.

Each neighbour is represented by its gene's AUTONOMOUS profile A[g_j], the analogue of the cell-type
annotation SpatialProp uses as node features. The centre cell's own measurements are masked, exactly
as SpatialProp masks the centre node, and the model must reconstruct them from the neighbourhood.

Why this succeeds where the nested-R2 encoding models failed. Those compared models of DIFFERENT
capacity (self vs self+nbr vs interact); the larger model always fit held-out data slightly worse on
an equal budget, so the difference tracked overfitting rather than signal, and at a per-edge R2 of
~1e-4 that swamped the effect entirely. Here every comparison is the SAME architecture with REAL vs
PERMUTED guide labels, so parameter count is identical by construction and the difference is signal.
Rows are also per CELL rather than per edge, which removes the donor-gene aggregation that drove
gene-level R2 negative.

  nbr        x_i ~ f(expo_i)                 expo = mean A[g_j] over different-guide contacts
  nbr_perm   x_i ~ f(expo_i^perm)            SENDER = R2(nbr) - R2(nbr_perm)
  self       x_i ~ f(A[g_i])                 autonomous reference
  self+nbr   x_i ~ f([A[g_i], expo_i])
  self+perm  x_i ~ f([A[g_i], expo_i^perm])  RECEIVING = (self+nbr - self+perm) - (nbr - nbr_perm)

RECEIVING is that double difference: how much MORE the neighbourhood is worth once the model also
knows what the centre cell is. If response does not depend on receiver identity, knowing g_i adds a
constant and the two differences match.

usage: torchrun --nproc_per_node=2 vn_spatialprop.py <cache> <out> [steps]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/sr_cache_mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_sp'
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
PROF = sys.argv[4] if len(sys.argv) > 4 else 'gene'   # gene | guide  (neighbour node feature)
NPC, BS, LR, WD = 20, 8192, 2e-3, 1e-5
SEED = 20260915
dist.init_process_group('nccl')
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(RANK); dev = torch.device('cuda', RANK)
torch.manual_seed(SEED + RANK); os.makedirs(OUT, exist_ok=True)
def log(*a):
    if RANK == 0: print(*a, flush=True)

APC = torch.from_numpy(np.load('/data/opspatial_dl/dl_cache2/_apc80.npz',
                               allow_pickle=True)['APC'][:, :NPC].astype(np.float32)).to(dev)
GM = np.array([0,0,0,0,1,1,1,1])
files = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
         if not os.path.basename(f).startswith(('guide_', 'sameclone_', '_'))]   # side files, not wells
Xs, OW, EX, ND, GB, EG, DP, GP = [], [], [], [], [], [], [], []
off = 0
for fi, f in enumerate(files):
    if fi % WORLD != RANK: continue
    z = np.load(f); X = z['X']; n = X.shape[0]; g = int(GM[int(z['plate'])])
    Xs.append(torch.from_numpy(X)); OW.append(torch.from_numpy(z['own'].astype(np.int64)))
    if PROF == 'guide':
        gz = np.load(os.path.join(os.path.dirname(f), 'guide_' + os.path.basename(f)))
        EX.append(torch.from_numpy(gz['expo_guide']))
        GP.append(torch.from_numpy(gz['expo_guide_perm']))
    elif PROF == 'sameclone':
        sz = np.load(os.path.join(os.path.dirname(f), 'sameclone_' + os.path.basename(f)))
        EX.append(torch.from_numpy(sz['expo_sc']))
        GP.append(torch.from_numpy(sz['expo_sc_perm']))
    else:
        EX.append(torch.from_numpy(z['expo']))
    if PROF == 'sameclone':
        sz2 = np.load(os.path.join(os.path.dirname(f), 'sameclone_' + os.path.basename(f)))
        ND.append(torch.from_numpy(sz2['ndon_sc']))
    else:
        ND.append(torch.from_numpy(z['ndon']))
    GB.append(torch.full((n,), g, dtype=torch.int8))
    EG.append(torch.from_numpy(z['ego'].astype(np.int64) + off))
    DP.append(torch.from_numpy(z['dperm'].astype(np.int64)))
    off += n; del z
X = torch.cat(Xs).to(dev); del Xs
OWN = torch.cat(OW).to(dev); EXPO = torch.cat(EX).to(dev).float()
ND = torch.cat(ND).to(dev); GB = torch.cat(GB).to(dev)
EGO = torch.cat(EG).to(dev); DPRM = torch.cat(DP).to(dev)
NFT = X.shape[1]
# permuted-neighbourhood exposure, built the same way as the real one
if PROF in ('guide', 'sameclone'):
    EXP_P = torch.cat(GP).to(dev).float(); del GP
else:
    EXP_P = torch.zeros(X.shape[0], NPC, device=dev)
    cnt = torch.zeros(X.shape[0], device=dev)
    EXP_P.index_add_(0, EGO, APC[DPRM])
    cnt.index_add_(0, EGO, torch.ones(len(EGO), device=dev))
    EXP_P = EXP_P / cnt.clamp(min=1).unsqueeze(1)
del EGO, DPRM
USE = (ND > 0).nonzero(as_tuple=True)[0]
nu = torch.tensor([len(USE)], device=dev); dist.all_reduce(nu)
log(f'[profile={PROF}] {int(nu):,} cells with >=1 different-guide neighbour | {NFT} features | '
    f'mean neighbours {float(ND[USE].mean()):.2f}')
_s1 = torch.zeros(NFT, dtype=torch.float64, device=dev); _s2 = torch.zeros_like(_s1)
for a in range(0, X.shape[0], 1_000_000):
    c = X[a:a+1_000_000].double(); _s1 += c.sum(0); _s2 += (c*c).sum(0); del c
_n = torch.tensor([float(X.shape[0])], dtype=torch.float64, device=dev)
dist.all_reduce(_s1); dist.all_reduce(_s2); dist.all_reduce(_n)
mu = (_s1/_n).float(); sd = ((_s2/_n)-(_s1/_n)**2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)


class Net(nn.Module):
    def __init__(self, nin):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(nin, 128), nn.GELU(), nn.LayerNorm(128),
                               nn.Linear(128, 256), nn.GELU(), nn.Linear(256, NFT))
    def forward(self, x): return self.f(x)


def inputs(kind, sel):
    e = EXPO[sel] if 'perm' not in kind else EXP_P[sel]
    s = APC[OWN[sel]]
    if kind.startswith('nbr'): return e
    if kind == 'self': return s
    return torch.cat([s, e], 1)


SIG, RCV, NRC = {}, {}, {}
NIN = {'nbr': NPC, 'nbr_perm': NPC, 'self': NPC, 'self+nbr': 2*NPC, 'self+perm': 2*NPC}


def run(kind):
    outs = []
    for gtr in (0, 1):
        tr = USE[(GB[USE] == gtr)]; te = USE[(GB[USE] != gtr)]
        m = DDP(Net(NIN[kind]).to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED+RANK+gtr)
        m.train()
        for s in range(STEPS):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            y = (X[sel].float()-mu)/sd
            opt.zero_grad(set_to_none=True); lf(m(inputs(kind, sel)), y).backward(); opt.step()
            if s < STEPS-1: sch.step()
        m.eval()
        sse = sst = 0.0
        with torch.no_grad():
            for a in range(0, min(len(te), 6_000_000), 131072):
                sel = te[a:a+131072]
                y = (X[sel].float()-mu)/sd; p = m(inputs(kind, sel))
                sse += ((y-p)**2).sum().item(); sst += (y**2).sum().item()
        t = torch.tensor([sse, sst], device=dev); dist.all_reduce(t)
        outs.append(1.0 - t[0].item()/max(t[1].item(), 1e-12))
        # LEARNED SENDER SIGNATURE: what the model predicts a cell looks like when its whole
        # neighbourhood is gene g. A gene x 202 matrix, directly comparable to the estimator's
        # beta(g) and droppable into the mAP harness. Kept per cross-fit direction so it also
        # carries a split-half for whitening.
        if kind == 'nbr':
            with torch.no_grad():
                if RANK == 0:
                    SIG[gtr] = m.module(APC).float().cpu().numpy()
                # RECEIVED signature: per-gene mean of f(expo_i) - f(expo_i^perm), aggregated by the
                # CENTRE cell's own gene on the held-out group.  Unlike f(A[g]) this is not a function
                # of A[g], so it CAN carry information orthogonal to the autonomous profile: it depends
                # on which neighbours that gene's cells actually drew.  Same weights on both sides, so
                # the contrast is exact rather than a difference of two separately-trained nets.
                ng = APC.shape[0]
                acc = torch.zeros(ng, NFT, device=dev, dtype=torch.float64)
                cnt = torch.zeros(ng, device=dev, dtype=torch.float64)
                for a in range(0, len(te), 131072):
                    sel = te[a:a+131072]
                    d = (m.module(EXPO[sel]) - m.module(EXP_P[sel])).double()
                    acc.index_add_(0, OWN[sel], d)
                    cnt.index_add_(0, OWN[sel], torch.ones(len(sel), device=dev, dtype=torch.float64))
                dist.all_reduce(acc); dist.all_reduce(cnt)
                if RANK == 0:
                    RCV[gtr] = (acc / cnt.clamp(min=1).unsqueeze(1)).float().cpu().numpy()
                    NRC[gtr] = cnt.cpu().numpy()
    log(f'   [{kind:<10}] held-out R2 {np.mean(outs):+.6f}  (dirs {outs[0]:+.6f}, {outs[1]:+.6f})')
    return float(np.mean(outs))


R = {k: run(k) for k in ('nbr', 'nbr_perm', 'self', 'self+nbr', 'self+perm')}
snd = R['nbr'] - R['nbr_perm']
rcv = (R['self+nbr'] - R['self+perm']) - snd
log(f'\n   SENDER    = nbr - nbr_perm                    {snd:+.6f}')
log(f'   neighbourhood given own gene = self+nbr - self+perm  {R["self+nbr"]-R["self+perm"]:+.6f}')
log(f'   RECEIVING = double difference                  {rcv:+.6f}')
log(f'   (autonomous reference, self only: {R["self"]:+.6f})')
R['sender'] = snd; R['receiving'] = rcv
if RANK == 0:
    json.dump(dict(profile=PROF, **R), open(f'{OUT}/sp_metrics_{PROF}.json','w'), indent=1, default=float)
    if 0 in SIG and 1 in SIG:
        np.savez(f'{OUT}/sp_signature_{PROF}.npz', S0=SIG[0], S1=SIG[1],
                 R0=RCV[0], R1=RCV[1], n0=NRC[0], n1=NRC[1])
        print(f'wrote {OUT}/sp_signature_{PROF}.npz  {SIG[0].shape}', flush=True)
    print(f'\nwrote {OUT}/sp_metrics.json', flush=True)
dist.destroy_process_group()
