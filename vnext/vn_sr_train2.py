"""vNext -- sender and receiver effects, by two independent routes.

ROUTE 1 (forward, encoding).  Predict the residual from the perturbations, decomposing exactly the
model we wrote down earlier:  x_i ~ alpha(g_i) + beta(g_j) + gamma(g_i, g_j)

    self       x_i ~ f(E_self[g_i])                       autonomous only
    additive   x_i ~ f(E_self[g_i]) + h(E_nbr[g_j])       + sender, NO interaction possible
    interact   x_i ~ MLP([E_self[g_i], E_nbr[g_j]])       + interaction

    SENDER    = R2(additive) - R2(self)
    RECEIVING = R2(interact) - R2(additive)      the interaction, which is what receiving IS

`additive` is two separate networks summed, so it structurally cannot represent an interaction.
That is the whole point of running it: concatenating and feeding one MLP (as an earlier draft did)
already allows interaction, so "self+nbr" alone cannot separate sender from receiving.

ROUTE 2 (inverse, decoding).  Decode the cell's own gene from its residual, with and without the
neighbour's profile:

    dec_self   A[g_i] ~ MLP(x_i)
    dec_nbr    A[g_i] ~ MLP([x_i, A[g_j]])

The MEAN increment here is NOT receiving: knowing the neighbour lets the model subtract the
neighbour's additive contribution to x_i, which helps decode g_i even when every receiver responds
identically -- that is the SENDER effect leaking in. Receiving is the PER-GENE HETEROGENEITY of the
increment: if all receivers respond alike the correction is uniform, so only its variance across
receiver genes is evidence that response depends on receiver identity.

Both routes use permuted-neighbour controls and are cross-fitted by BATCH (embeddings learned on
one plate group, scored on the other, both directions averaged). Gene-disjoint folds would be
invalid here: a held-out gene has no trained embedding and scores at chance by construction.

usage: torchrun --nproc_per_node=2 vn_sr_train2.py <cache> <out> [steps] [emb]
"""
import os, sys, glob, time, json
import numpy as np
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

CACHE = sys.argv[1] if len(sys.argv) > 1 else '/data/opspatial_dl/sr_cache_mknn4'
OUT = sys.argv[2] if len(sys.argv) > 2 else '/data/opspatial_dl/out_sr'
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
ED = int(sys.argv[4]) if len(sys.argv) > 4 else 32
NPC, BS, LR, WD = 20, 16384, 3e-3, 1e-5
SEED = 20260915
dist.init_process_group('nccl')
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(RANK); dev = torch.device('cuda', RANK)
torch.manual_seed(SEED + RANK); os.makedirs(OUT, exist_ok=True)
def log(*a):
    if RANK == 0: print(*a, flush=True)

B = np.load('/data/opspatial_dl/dl_cache2/_basis.npz', allow_pickle=True)
NG = len(B['genes'])
APC = torch.from_numpy(np.load('/data/opspatial_dl/dl_cache2/_apc80.npz',
                               allow_pickle=True)['APC'][:, :NPC].astype(np.float32)).to(dev)
GM = np.array([0,0,0,0,1,1,1,1])
files = sorted(glob.glob(f'{CACHE}/*.npz'))
Xs, OW, EG, DG, DP, GB = [], [], [], [], [], []
off = 0
for fi, f in enumerate(files):
    if fi % WORLD != RANK: continue
    z = np.load(f); X = z['X']; n = X.shape[0]; g = int(GM[int(z['plate'])])
    Xs.append(torch.from_numpy(X)); OW.append(torch.from_numpy(z['own'].astype(np.int64)))
    EG.append(torch.from_numpy(z['ego'].astype(np.int64) + off))
    DG.append(torch.from_numpy(z['dgene'].astype(np.int64)))
    DP.append(torch.from_numpy(z['dperm'].astype(np.int64)))
    GB.append(torch.full((len(z['ego']),), g, dtype=torch.int8)); off += n; del z
X = torch.cat(Xs).to(dev); del Xs
OWN = torch.cat(OW).to(dev); EGO = torch.cat(EG).to(dev)
DG = torch.cat(DG).to(dev); DP = torch.cat(DP).to(dev); GB = torch.cat(GB).to(dev)
SELF = OWN[EGO]
NFT = X.shape[1]
ne = torch.tensor([len(EGO)], device=dev); dist.all_reduce(ne)
log(f'{int(ne):,} directed edges | {NFT} features | {NG} genes | emb {ED} | {STEPS} steps/fit')
_s1 = torch.zeros(NFT, dtype=torch.float64, device=dev); _s2 = torch.zeros_like(_s1)
for a in range(0, X.shape[0], 1_000_000):
    c = X[a:a+1_000_000].double(); _s1 += c.sum(0); _s2 += (c*c).sum(0); del c
_n = torch.tensor([float(X.shape[0])], dtype=torch.float64, device=dev)
dist.all_reduce(_s1); dist.all_reduce(_s2); dist.all_reduce(_n)
mu = (_s1/_n).float(); sd = ((_s2/_n)-(_s1/_n)**2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)


def mlp(i, o, h=(128, 256)):
    L = []; p = i
    for k in h: L += [nn.Linear(p, k), nn.GELU()]; p = k
    return nn.Sequential(*L, nn.Linear(p, o))


class Fwd(nn.Module):
    """mode: self | additive | interact"""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.es = nn.Embedding(NG, ED); nn.init.normal_(self.es.weight, 0, .01)
        if mode != 'self':
            self.en = nn.Embedding(NG, ED); nn.init.normal_(self.en.weight, 0, .01)
        if mode == 'interact':
            self.net = mlp(2*ED, NFT)
        else:
            self.fs = mlp(ED, NFT)
            if mode == 'additive': self.fn = mlp(ED, NFT)
    def forward(self, gs, gn):
        if self.mode == 'interact':
            return self.net(torch.cat([self.es(gs), self.en(gn)], 1))
        o = self.fs(self.es(gs))
        return o + self.fn(self.en(gn)) if self.mode == 'additive' else o


class Inv(nn.Module):
    """decode A[g_self] from x_i, optionally given the neighbour's profile"""
    def __init__(self, use_nbr):
        super().__init__()
        self.u = use_nbr
        self.net = mlp(NFT + (NPC if use_nbr else 0), NPC, (256, 128))
    def forward(self, x, an):
        return self.net(torch.cat([x, an], 1) if self.u else x)


def run(build, batch, tag, per_gene=False):
    """cross-fit by plate group, both directions; returns mean held-out R2"""
    outs, pg = [], None
    for gtr in (0, 1):
        tr = (GB == gtr).nonzero(as_tuple=True)[0]; te = (GB != gtr).nonzero(as_tuple=True)[0]
        m = DDP(build().to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED+RANK+gtr)
        m.train()
        for s in range(STEPS):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            xi, y = batch(sel)
            opt.zero_grad(set_to_none=True); lf(m(*xi), y).backward(); opt.step()
            if s < STEPS-1: sch.step()
        m.eval()
        sse = torch.zeros(NG, device=dev); sst = torch.zeros(NG, device=dev)
        cnt = torch.zeros(NG, device=dev)
        with torch.no_grad():
            for a in range(0, min(len(te), 4_000_000), 131072):
                sel = te[a:a+131072]; xi, y = batch(sel); p = m(*xi)
                e = ((y-p)**2).sum(1); t = (y**2).sum(1)
                sse.index_add_(0, SELF[sel], e); sst.index_add_(0, SELF[sel], t)
                cnt.index_add_(0, SELF[sel], torch.ones_like(e))
        for t_ in (sse, sst, cnt): dist.all_reduce(t_)
        outs.append(1.0 - (sse.sum()/sst.sum().clamp(min=1e-12)).item())
        if per_gene:
            ok = cnt > 200
            r2g = 1.0 - sse[ok]/sst[ok].clamp(min=1e-12)
            pg = r2g.detach().cpu().numpy() if pg is None else np.vstack([pg, r2g.detach().cpu().numpy()])
    log(f'   [{tag}] gene-level R2 {np.mean(outs):+.6f}  (dirs {outs[0]:+.6f}, {outs[1]:+.6f})')
    return float(np.mean(outs)), pg


def yfwd(sel): return ( (SELF[sel], DG[sel]), (X[EGO[sel]].float()-mu)/sd )
def yfwdP(sel): return ( (SELF[sel], DP[sel]), (X[EGO[sel]].float()-mu)/sd )
def yinv(sel): return ( ((X[EGO[sel]].float()-mu)/sd, APC[DG[sel]]), APC[SELF[sel]] )
def yinvP(sel): return ( ((X[EGO[sel]].float()-mu)/sd, APC[DP[sel]]), APC[SELF[sel]] )

def run_staged(build, gsel, tag, base=None):
    """Fit `build` to the residual left by `base` (a list of frozen prior stages).
    Returns mean held-out R2 measured against the ORIGINAL target, so stages are monotone."""
    outs = []
    for gtr in (0, 1):
        tr = (GB == gtr).nonzero(as_tuple=True)[0]; te = (GB != gtr).nonzero(as_tuple=True)[0]
        m = DDP(build().to(dev), device_ids=[RANK])
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
        lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED+RANK+gtr)
        prior = [b[gtr] for b in base] if base else []
        m.train()
        for s in range(STEPS):
            sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
            y = (X[EGO[sel]].float()-mu)/sd
            if prior:
                with torch.no_grad():
                    for pm in prior: y = y - pm(*gsel(sel))
            opt.zero_grad(set_to_none=True); lf(m(*gsel(sel)), y).backward(); opt.step()
            if s < STEPS-1: sch.step()
        m.eval()
        # GENE-LEVEL evaluation. Per-edge R2 cannot resolve this: a sender effect is ~1% of one
        # cell's SD, so per-edge R2 ~ 1e-4 -- below this procedure's own noise floor (two cross-fit
        # directions differ by ~6e-5 on an identical model). The estimator only detects the effect
        # because it averages ~10^4 edges per gene first, so the model is scored the same way.
        AY = torch.zeros(NG, NFT, device=dev); AP = torch.zeros(NG, NFT, device=dev)
        AC = torch.zeros(NG, device=dev)
        with torch.no_grad():
            for a in range(0, min(len(te), 4_000_000), 131072):
                sel = te[a:a+131072]
                y0 = (X[EGO[sel]].float()-mu)/sd
                p = m(*gsel(sel))
                for pm in prior: p = p + pm(*gsel(sel))
                key = gsel(sel)[1]                 # donor gene for this edge
                AY.index_add_(0, key, y0); AP.index_add_(0, key, p)
                AC.index_add_(0, key, torch.ones(len(sel), device=dev))
        for t_ in (AY, AP, AC): dist.all_reduce(t_)
        ok = AC > 200
        gy = AY[ok] / AC[ok].unsqueeze(1); gp = AP[ok] / AC[ok].unsqueeze(1)
        gy = gy - gy.mean(0, keepdim=True)          # gene-centre: a shared offset is not signal
        gp = gp - gp.mean(0, keepdim=True)
        outs.append(1.0 - (((gy-gp)**2).sum()/(gy**2).sum().clamp(min=1e-12)).item())
        STAGE.setdefault(tag, {})[gtr] = m.module.eval()
    log(f'   [{tag}] gene-level R2 {np.mean(outs):+.6f}  (dirs {outs[0]:+.6f}, {outs[1]:+.6f})')
    return float(np.mean(outs))


class SelfOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(NG, ED); nn.init.normal_(self.e.weight, 0, .01); self.f = mlp(ED, NFT)
    def forward(self, gs, gn): return self.f(self.e(gs))


class NbrOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.e = nn.Embedding(NG, ED); nn.init.normal_(self.e.weight, 0, .01); self.f = mlp(ED, NFT)
    def forward(self, gs, gn): return self.f(self.e(gn))


class InterOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.es = nn.Embedding(NG, ED); self.en = nn.Embedding(NG, ED)
        nn.init.normal_(self.es.weight, 0, .01); nn.init.normal_(self.en.weight, 0, .01)
        self.f = mlp(2*ED, NFT)
    def forward(self, gs, gn): return self.f(torch.cat([self.es(gs), self.en(gn)], 1))


def gsel_real(sel): return (SELF[sel], DG[sel])
def gsel_perm(sel): return (SELF[sel], DP[sel])

STAGE = {}
R = {}
log('\n=== ROUTE 1: staged forward encoding (each stage fits the previous residual) ===')
R['self'] = run_staged(SelfOnly, gsel_real, 'self')
base_self = [STAGE['self']]
R['additive'] = run_staged(NbrOnly, gsel_real, 'additive', base_self)
R['additive_perm'] = run_staged(NbrOnly, gsel_perm, 'additive_perm', base_self)
base_add = [STAGE['self'], STAGE['additive']]
R['interact'] = run_staged(InterOnly, gsel_real, 'interact', base_add)
R['interact_perm'] = run_staged(InterOnly, gsel_perm, 'interact_perm', base_add)
snd = R['additive']-R['self']; sndp = R['additive_perm']-R['self']
rcv = R['interact']-R['additive']; rcvp = R['interact_perm']-R['additive']
log(f'   SENDER    = additive - self      {snd:+.6f}   (permuted {sndp:+.6f}, net {snd-sndp:+.6f})')
log(f'   RECEIVING = interact - additive  {rcv:+.6f}   (permuted {rcvp:+.6f}, net {rcv-rcvp:+.6f})')

log('\n=== ROUTE 2: inverse decoding, does knowing my neighbour help identify me? ===')
R['dec_self'], pg0 = run(lambda: Inv(False), yinv, 'dec_self', per_gene=True)
R['dec_nbr'], pg1 = run(lambda: Inv(True), yinv, 'dec_nbr', per_gene=True)
R['dec_perm'], pg2 = run(lambda: Inv(True), yinvP, 'dec_perm', per_gene=True)
log(f'   mean increment real {R["dec_nbr"]-R["dec_self"]:+.6f}  '
    f'permuted {R["dec_perm"]-R["dec_self"]:+.6f}   <- SENDER leakage, not receiving')
if pg0 is not None and pg1 is not None:
    d_real = (pg1-pg0).mean(0); d_perm = (pg2-pg0).mean(0)
    log(f'   per-gene increment sd  real {d_real.std():.6f}   permuted {d_perm.std():.6f}   '
        f'ratio {d_real.std()/max(d_perm.std(),1e-12):.3f}')
    log(f'   -> RECEIVING (heterogeneity) is {"PRESENT" if d_real.std()>1.2*d_perm.std() else "ABSENT"}')
    R['pergene_sd_real'] = float(d_real.std()); R['pergene_sd_perm'] = float(d_perm.std())
R['sender_net'] = snd-sndp; R['receiving_net'] = rcv-rcvp
if RANK == 0:
    json.dump(R, open(f'{OUT}/sr2_metrics.json','w'), indent=1, default=float)
    print(f'\nwrote {OUT}/sr2_metrics.json', flush=True)
dist.destroy_process_group()
