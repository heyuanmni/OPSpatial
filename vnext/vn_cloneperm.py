"""vNext -- is the same-guide edge exclusion needed, or does the null already handle the clone?

A 2x2, everything else held fixed (same cells, same architecture, same budget, same target):

                     edge-level shuffle null      whole-clone (patch) null
  exclude same-guide      SENDER_ex_edge               SENDER_ex_clone
  include same-guide      SENDER_in_edge               SENDER_in_clone

The edge-level null destroys clone structure, so a clone-mate's slot gets a random gene and the
clonal leak lives in the real arm only -- exclusion is load-bearing by construction, and this is
the null that produced the alarming +0.003558.

The whole-clone null permutes patch -> (guide, gene) within tile x clone-size strata, so clone
structure survives (measured: permuted same-guide contact rate 44.3% vs real 44.8%). A clone-mate
still shares the centre's permuted label, so the leak is present in BOTH arms and cancels.

The decisive cell is SENDER_in_clone. If it lands at SENDER_ex_*, the clone-preserving null alone
controls the confound and the edge exclusion is redundant. If it stays inflated, the exclusion is
doing work no null can do.

All four conditions are scored on the SAME cells (intersection of the four ndon>0 masks), so the
R2 denominator is identical and the numbers are directly comparable.

usage: torchrun --nproc_per_node=2 vn_cloneperm.py <cache> <out> [steps]
"""
import os, sys, glob, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/sr_cache_mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_cloneperm'
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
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
APC_CPU = torch.from_numpy(np.load('/data/opspatial_dl/dl_cache2/_apc80.npz',
                                   allow_pickle=True)['APC'][:, :NPC].astype(np.float32))
GM = np.array([0, 0, 0, 0, 1, 1, 1, 1])
files = [f for f in sorted(glob.glob(f'{CACHE}/*.npz'))
         if not os.path.basename(f).startswith(('guide_', 'sameclone_', 'cloneperm_', '_'))]
KEYS = ('ex_real', 'ex_edge', 'ex_clone', 'in_real', 'in_edge', 'in_clone')
acc = {k: [] for k in KEYS}
Xs, OW, GB, ND = [], [], [], {k: [] for k in KEYS}
for fi, f in enumerate(files):
    if fi % WORLD != RANK: continue
    z = np.load(f)
    sc = np.load(os.path.join(os.path.dirname(f), 'sameclone_' + os.path.basename(f)))
    cp = np.load(os.path.join(os.path.dirname(f), 'cloneperm_' + os.path.basename(f)))
    n = z['X'].shape[0]
    Xs.append(torch.from_numpy(z['X'])); OW.append(torch.from_numpy(z['own'].astype(np.int64)))
    GB.append(torch.full((n,), int(GM[int(z['plate'])]), dtype=torch.int8))
    acc['ex_real'].append(torch.from_numpy(z['expo']))
    acc['in_real'].append(torch.from_numpy(sc['expo_sc']))
    acc['in_edge'].append(torch.from_numpy(sc['expo_sc_perm']))
    acc['ex_clone'].append(torch.from_numpy(cp['expo_ex_clone']))
    acc['in_clone'].append(torch.from_numpy(cp['expo_in_clone']))
    # the different-guide edge-shuffle control is rebuilt from the cached permuted donor labels,
    # exactly as vn_spatialprop.py does, so it reproduces the established +0.000189 arm
    ego = torch.from_numpy(z['ego'].astype(np.int64)); dpr = torch.from_numpy(z['dperm'].astype(np.int64))
    ep = torch.zeros(n, NPC); ct = torch.zeros(n)
    ep.index_add_(0, ego, APC_CPU[dpr])
    ct.index_add_(0, ego, torch.ones(len(ego)))
    acc['ex_edge'].append((ep / ct.clamp(min=1).unsqueeze(1)).half())
    ND['ex_real'].append(torch.from_numpy(z['ndon']))
    ND['in_real'].append(torch.from_numpy(sc['ndon_sc']))
    ND['in_edge'].append(torch.from_numpy(sc['ndon_sc']))
    ND['ex_clone'].append(torch.from_numpy(cp['ndon_ex_clone']))
    ND['in_clone'].append(torch.from_numpy(cp['ndon_in_clone']))
    ND['ex_edge'].append(ct.clone())
    del z, sc, cp
X = torch.cat(Xs).to(dev); del Xs
OWN = torch.cat(OW).to(dev); GB = torch.cat(GB).to(dev)
E = {k: torch.cat(v).to(dev) for k, v in acc.items()}; del acc
NDt = {k: torch.cat(v).to(dev) for k, v in ND.items()}; del ND
NFT = X.shape[1]

# one cell set for all four conditions, so every R2 shares a denominator
USE = torch.ones(X.shape[0], dtype=torch.bool, device=dev)
for k in KEYS:
    USE &= (NDt[k] > 0)
USE = USE.nonzero(as_tuple=True)[0]
nu = torch.tensor([len(USE)], device=dev); dist.all_reduce(nu)
log(f'{int(nu):,} cells with >=1 neighbour under ALL four conditions | {NFT} features')
for k in KEYS:
    d = torch.tensor([float(NDt[k][USE].sum()), float(len(USE))], device=dev); dist.all_reduce(d)
    log(f'   mean degree {k:9s} {d[0].item()/d[1].item():.2f}')
del NDt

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


SIG = {}


def run(kind):
    outs = []
    for gtr in (0, 1):
        tr = USE[GB[USE] == gtr]; te = USE[GB[USE] != gtr]
        m = DDP(Net(NPC).to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED+RANK+gtr)
        m.train()
        for s in range(STEPS):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            xin = E[kind][sel].float() if kind != 'self' else APC[OWN[sel]]
            opt.zero_grad(set_to_none=True)
            lf(m(xin), (X[sel].float()-mu)/sd).backward(); opt.step()
            if s < STEPS-1: sch.step()
        m.eval(); sse = sst = 0.0
        with torch.no_grad():
            for a in range(0, len(te), 131072):
                sel = te[a:a+131072]
                xin = E[kind][sel].float() if kind != 'self' else APC[OWN[sel]]
                y = (X[sel].float()-mu)/sd
                sse += ((y-m(xin))**2).sum().item(); sst += (y**2).sum().item()
            if RANK == 0 and kind in ('ex_real', 'in_real'):
                SIG.setdefault(kind, {})[gtr] = m.module(APC).float().cpu().numpy()
        t = torch.tensor([sse, sst], device=dev); dist.all_reduce(t)
        outs.append(1.0 - t[0].item()/max(t[1].item(), 1e-12))
    log(f'   [{kind:<9}] held-out R2 {np.mean(outs):+.6f}  (dirs {outs[0]:+.6f}, {outs[1]:+.6f})')
    return float(np.mean(outs))


R = {k: run(k) for k in KEYS + ('self',)}
S = {'ex_edge':  R['ex_real'] - R['ex_edge'],  'ex_clone': R['ex_real'] - R['ex_clone'],
     'in_edge':  R['in_real'] - R['in_edge'],  'in_clone': R['in_real'] - R['in_clone']}
log(f'\n{"":22s}{"edge-shuffle null":>20}{"whole-clone null":>20}')
log('-' * 62)
log(f'{"exclude same-guide":22s}{S["ex_edge"]:>+20.6f}{S["ex_clone"]:>+20.6f}')
log(f'{"include same-guide":22s}{S["in_edge"]:>+20.6f}{S["in_clone"]:>+20.6f}')
log(f'\n   autonomous reference (self only): {R["self"]:+.6f}')
if RANK == 0:
    json.dump(dict(R2=R, SENDER=S), open(f'{OUT}/cloneperm_metrics.json', 'w'), indent=1, default=float)
    np.savez(f'{OUT}/cloneperm_signature.npz',
             ex_S0=SIG['ex_real'][0], ex_S1=SIG['ex_real'][1],
             in_S0=SIG['in_real'][0], in_S1=SIG['in_real'][1])
    print(f'\nwrote {OUT}/cloneperm_metrics.json and cloneperm_signature.npz', flush=True)
dist.destroy_process_group()
