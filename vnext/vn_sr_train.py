"""vNext -- SENDER and RECEIVER encoding models.

Forward (causal) direction: predict the RESIDUAL from the PERTURBATION, over all directed edges.
The earlier draft ran this backwards (residual -> donor profile), which measures how decodable a
gene happens to be rather than how large its effect is.

  SENDER    for every directed edge i <- j, input = embedding(g_j), target = x_i
            "given that my neighbour is perturbed in g, what does my phenotype look like?"
            A LINEAR model on one-hot g_j predicting x_i is exactly the published estimator (the
            mean recipient residual per donor gene), so this is a strict generalisation of it and
            any gain comes from sharing/non-linearity, not from a different estimand.

  RECEIVER  for every directed edge i <- j where i carries g, predict x_i from i's OWN gene, and
            again from its own gene PLUS the neighbour's. The receiving effect is the INCREMENT:
            does who my neighbour is change my phenotype, given what I am?
              self      x_i ~ E_self[g_i]                 (autonomous baseline)
              self+nbr  x_i ~ [E_self[g_i], E_nbr[g_j]]
            Reporting self+nbr alone would be meaningless: the own-gene term dominates.

SPLITTING. Gene-disjoint folds are wrong here -- a held-out gene has no trained embedding and would
score at chance by construction. Encoding models are cross-fitted by BATCH: embeddings are learned
on one plate group and scored on the other, which measures whether a gene's learned effect
generalises across independent batches. Both directions are run and averaged.

Controls permute the donor label within tile, so the neighbour term can learn nothing gene-specific.

usage: torchrun --nproc_per_node=2 vn_sr_train.py <cache> <out> [epochs] [emb_dim]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/sr_cache_mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_sr'
EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 8
ED = int(sys.argv[4]) if len(sys.argv) > 4 else 32
BS, LR, WD = 16384, 3e-3, 1e-5
SEED = 20260915
dist.init_process_group('nccl')
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(RANK); dev = torch.device('cuda', RANK)
torch.manual_seed(SEED + RANK); os.makedirs(OUT, exist_ok=True)


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


B = np.load('/data/opspatial_dl/dl_cache2/_basis.npz', allow_pickle=True)
NG = len(B['genes'])
files = sorted(glob.glob(f'{CACHE}/*.npz'))
GRPMAP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
Xs, OW, EG, DG, DP, GB = [], [], [], [], [], []
off = 0
for fi, f in enumerate(files):
    if fi % WORLD != RANK:
        continue
    z = np.load(f); X = z['X']; n = X.shape[0]
    g = int(GRPMAP[int(z['plate'])])
    Xs.append(torch.from_numpy(X)); OW.append(torch.from_numpy(z['own'].astype(np.int64)))
    EG.append(torch.from_numpy(z['ego'].astype(np.int64) + off))
    DG.append(torch.from_numpy(z['dgene'].astype(np.int64)))
    DP.append(torch.from_numpy(z['dperm'].astype(np.int64)))
    GB.append(torch.full((len(z['ego']),), g, dtype=torch.int8))
    off += n; del z
X = torch.cat(Xs).to(dev); del Xs
OWN = torch.cat(OW).to(dev); EGO = torch.cat(EG).to(dev)
DG = torch.cat(DG).to(dev); DP = torch.cat(DP).to(dev); GB = torch.cat(GB).to(dev)
NFT = X.shape[1]
ne = torch.tensor([len(EGO)], device=dev); dist.all_reduce(ne)
log(f'{int(ne):,} directed edges | {NFT} features | {NG} genes | emb {ED}')
_s1 = torch.zeros(NFT, dtype=torch.float64, device=dev); _s2 = torch.zeros_like(_s1)
for a in range(0, X.shape[0], 1_000_000):
    c = X[a:a+1_000_000].double(); _s1 += c.sum(0); _s2 += (c*c).sum(0); del c
_n = torch.tensor([float(X.shape[0])], dtype=torch.float64, device=dev)
dist.all_reduce(_s1); dist.all_reduce(_s2); dist.all_reduce(_n)
mu = (_s1/_n).float(); sd = ((_s2/_n)-(_s1/_n)**2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)


class Enc(nn.Module):
    """One embedding per input gene term, concatenated, then an MLP to the residual."""
    def __init__(self, nterm, nout):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(NG, ED) for _ in range(nterm)])
        for e in self.emb:
            nn.init.normal_(e.weight, 0, 0.01)
        self.net = nn.Sequential(nn.Linear(ED*nterm, 128), nn.GELU(),
                                 nn.Linear(128, 256), nn.GELU(), nn.Linear(256, nout))

    def forward(self, *gs):
        return self.net(torch.cat([e(g) for e, g in zip(self.emb, gs)], 1))


def fit_eval(terms, train_grp):
    """terms: list of per-edge gene-index tensors. Train on one plate group, score on the other."""
    tr = (GB == train_grp).nonzero(as_tuple=True)[0]
    te = (GB != train_grp).nonzero(as_tuple=True)[0]
    m = DDP(Enc(len(terms), NFT).to(dev), device_ids=[RANK])
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    spe = torch.tensor([max(1, len(tr)//BS)], device=dev)
    dist.all_reduce(spe, op=dist.ReduceOp.MIN)
    nst = EPOCHS*int(spe)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=nst, pct_start=0.15)
    lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED+RANK+train_grp)
    m.train()
    for s in range(nst):
        sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
        y = (X[EGO[sel]].float()-mu)/sd
        opt.zero_grad(set_to_none=True); lf(m(*[t[sel] for t in terms]), y).backward(); opt.step()
        if s < nst-1:
            sch.step()
    m.eval()
    sse = sst = 0.0; nn_ = 0
    with torch.no_grad():
        for a in range(0, min(len(te), 4_000_000), 131072):
            sel = te[a:a+131072]
            y = (X[EGO[sel]].float()-mu)/sd
            p = m(*[t[sel] for t in terms])
            sse += ((y-p)**2).sum().item(); sst += (y**2).sum().item(); nn_ += y.numel()
    t = torch.tensor([sse, sst, float(nn_)], device=dev); dist.all_reduce(t)
    sse, sst, nn_ = t.tolist()
    return 1.0 - sse/max(sst, 1e-12), int(nn_)


def both_dirs(terms, tag):
    r = []
    for gtr in (0, 1):
        v, n = fit_eval(terms, gtr)
        r.append(v)
        log(f'   [{tag}] train grp{gtr} -> held-out R2 {v:+.6f}  (n={n:,})')
    return float(np.mean(r)), r


RES = {}
log('\n=== SENDER: x_i ~ embedding(neighbour gene) ===')
RES['send'], _ = both_dirs([DG], 'send')
RES['send_perm'], _ = both_dirs([DP], 'send_perm')
log(f'   SENDER   R2 {RES["send"]:+.6f}   permuted {RES["send_perm"]:+.6f}   '
    f'delta {RES["send"]-RES["send_perm"]:+.6f}')

log('\n=== RECEIVER: does the neighbour add beyond my own gene? ===')
OWN_E = OWN[EGO]
RES['recv_self'], _ = both_dirs([OWN_E], 'recv_self')
RES['recv_self_nbr'], _ = both_dirs([OWN_E, DG], 'recv_self+nbr')
RES['recv_self_perm'], _ = both_dirs([OWN_E, DP], 'recv_self+perm')
log(f'   own gene only        R2 {RES["recv_self"]:+.6f}')
log(f'   own + neighbour      R2 {RES["recv_self_nbr"]:+.6f}   '
    f'increment {RES["recv_self_nbr"]-RES["recv_self"]:+.6f}')
log(f'   own + PERMUTED nbr   R2 {RES["recv_self_perm"]:+.6f}   '
    f'increment {RES["recv_self_perm"]-RES["recv_self"]:+.6f}')
log(f'   RECEIVING EFFECT = real increment - permuted increment = '
    f'{(RES["recv_self_nbr"]-RES["recv_self"])-(RES["recv_self_perm"]-RES["recv_self"]):+.6f}')
if RANK == 0:
    json.dump(RES, open(f'{OUT}/sr_metrics.json','w'), indent=1, default=float)
    print(f'\nwrote {OUT}/sr_metrics.json', flush=True)
dist.destroy_process_group()
