"""vNext -- train one ladder config and emit the per-gene sufficient statistics the paired
ddR2 primary needs.

Cross-fitting is LEAVE-ONE-PLATE-OUT (nfold=8), not gene-disjoint: every architecture has per-gene
embeddings, and a held-out gene has no trained embedding so it scores at chance by construction
(vn_sr_train2.py:30-31). 8 directions also gives a usable variance estimate, which 2 did not.

The held-out set is a FIXED RANDOM SUBSAMPLE, seeded on the fold alone, so it is byte-identical
across every config -- that is what makes the ddR2 comparison paired. (The existing trainer
evaluates an ascending PREFIX of held-out edges, so its two directions score the earliest wells of
their group; part of the 6e-5 noise floor quoted there is well composition, not estimator noise.)

Emits per-gene SSE and SST, in the full 192-d space and in a fixed whitened subspace, so
ddR2 = sum_g [SSE_A(g) - SSE_B(g)] / sum_g SST(g) can be bootstrapped over genes afterwards.

usage: vn_cond_train.py <arch> <edge:exclude|include> <agg:mean|sum> <rank> <fold> [steps]
"""
import os, sys, glob, time, json
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vn_cond_models import CondModel, build_batch

ARCH = sys.argv[1]; EDGE = sys.argv[2]; AGG = sys.argv[3]
RANK_R = int(sys.argv[4]); FOLD = int(sys.argv[5])
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 6000
SEED_ARG = int(sys.argv[7]) if len(sys.argv) > 7 else 0
PERM = int(sys.argv[8]) if len(sys.argv) > 8 else 0   # >0 = whole-clone permuted null draw
VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
OUT = f'{VN}/cond_out'; os.makedirs(OUT, exist_ok=True)
TAG = f'{ARCH}_{EDGE}_{AGG}_r{RANK_R}_f{FOLD}' + (f'_s{SEED_ARG}' if SEED_ARG else '') + (f'_p{PERM}' if PERM else '')
BS, LR, WD, D, NEVAL = 8192, 2e-3, 1e-5, 64, 2_000_000
SEED = 20260915 + SEED_ARG
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if dev.type == 'cpu':
    torch.set_num_threads(int(os.environ.get('NTHREADS', '30')))
torch.manual_seed(SEED)
print(f'[{TAG}] device={dev} threads={torch.get_num_threads()}', flush=True)

files = sorted(glob.glob(f'{CACHE}/2020*.npz'))
Xs, OW, RH, PL, TI, PA, EG, AL, ED, ES = [], [], [], [], [], [], [], [], [], []
off = 0
for f in files:
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); RH.append(z['rho'])
    TI.append(z['tile']); PA.append(z['pat'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    k = ~z['esame'] if EDGE == 'exclude' else np.ones(len(z['ego']), bool)
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    ED.append(z['edist'][k]); off += n; del z
X = torch.from_numpy(np.concatenate(Xs)); del Xs
own = torch.from_numpy(np.concatenate(OW).astype(np.int64))
rho = torch.from_numpy(np.concatenate(RH))
plate = np.concatenate(PL); tile = np.concatenate(TI); pat = np.concatenate(PA)
ego = np.concatenate(EG); alt = np.concatenate(AL); edist = np.concatenate(ED)
N, NF = X.shape; NG = int(own.max()) + 1
if PERM:
    # whole-PATCH permutation within tile x clone-size strata -- the project's principled null
    # (vn_corrected.py:119). Clone structure is preserved, so a clone-mate keeps ONE label and
    # the permuted arm carries the same clonal geometry as the real one.
    import vn_common as _C
    BLOCK = _C.idx()['BLOCK'].astype(np.int64)
    upat, inv = np.unique(pat, return_inverse=True)
    pgene = np.zeros(len(upat), np.int64)
    first = np.zeros(len(upat), np.int64)
    np.put(first, inv[::-1], np.arange(len(pat))[::-1])
    pgene[:] = own.numpy()[first]
    psize = np.bincount(inv, minlength=len(upat))
    strat = BLOCK[upat] * 6 + np.digitize(psize, [2, 3, 5, 9, 17])
    rp = np.random.default_rng(21200 + PERM)
    base = np.argsort(strat, kind='stable')
    key = strat * (1 << 22) + (rp.random(len(upat)) * (1 << 22)).astype(np.int64)
    o2 = np.argsort(key, kind='stable')
    perm_pg = np.empty(len(upat), np.int64); perm_pg[base] = pgene[o2]
    own = torch.from_numpy(perm_pg[inv])
    print(f'[{TAG}] clone-permuted: {len(upat):,} patches, '
          f'{100*(perm_pg[inv]==pgene[inv]).mean():.2f}% labels unchanged', flush=True)
print(f'[{TAG}] {N:,} cells | {len(ego):,} edges | {NF} targets | {NG} genes', flush=True)

# standardise target and rho on TRAINING plates only
tr_mask = plate != FOLD
mu = X[torch.from_numpy(tr_mask)].float().mean(0); sd = X[torch.from_numpy(tr_mask)].float().std(0).clamp(min=1e-6)
rmu = rho[torch.from_numpy(tr_mask)].mean(0); rsd = rho[torch.from_numpy(tr_mask)].std(0).clamp(min=1e-6)
rho = (rho - rmu) / rsd

# CSR over the chosen edge set
o = np.argsort(ego, kind='stable'); ego, alt, edist = ego[o], alt[o], edist[o]
indptr = torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(ego, minlength=N))]))
indices = torch.from_numpy(alt); edist_t = torch.from_numpy(edist)

import re
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
or_idx = np.where([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])[0]
NR = rho.shape[1]
model = CondModel(ARCH, NG, NF, NR, or_idx, r=RANK_R, d=D, agg=AGG).to(dev)
npar = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
lossf = nn.MSELoss()

X, own, rho = X.to(dev), own.to(dev), rho.to(dev)
indptr, indices, edist_t = indptr.to(dev), indices.to(dev), edist_t.to(dev)
tr = torch.from_numpy(np.where(tr_mask)[0]).to(dev)
te_all = np.where(~tr_mask)[0]
rs = np.random.default_rng(1000 + FOLD)                       # fold-only seed -> identical across configs
te = torch.from_numpy(np.sort(rs.choice(te_all, min(NEVAL, len(te_all)), replace=False))).to(dev)
mu, sd = mu.to(dev), sd.to(dev)
print(f'[{TAG}] train {len(tr):,} | eval {len(te):,} | params {npar:,}', flush=True)

g = torch.Generator(device=dev); g.manual_seed(SEED)
t0 = time.time(); model.train()
for s in range(STEPS):
    sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
    nbr, nd, bidx, deg = build_batch(sel, indptr, indices, edist_t, dev)
    y = (X[sel].float() - mu) / sd
    p = model(own[sel], rho[sel], own[nbr], nd, bidx, deg)
    opt.zero_grad(set_to_none=True); lossf(p, y).backward(); opt.step()
    if s < STEPS - 1: sch.step()
    if s % 1000 == 0:
        print(f'   step {s} loss {lossf(p, y).item():.5f} [{time.time()-t0:.0f}s]', flush=True)

model.eval()
sse = torch.zeros(NG, device=dev, dtype=torch.float64)
sst = torch.zeros(NG, device=dev, dtype=torch.float64)
cnt = torch.zeros(NG, device=dev, dtype=torch.float64)
with torch.no_grad():
    for a in range(0, len(te), 65536):
        sel = te[a:a+65536]
        nbr, nd, bidx, deg = build_batch(sel, indptr, indices, edist_t, dev)
        y = (X[sel].float() - mu) / sd
        p = model(own[sel], rho[sel], own[nbr], nd, bidx, deg)
        sse.index_add_(0, own[sel], ((y - p) ** 2).sum(1).double())
        sst.index_add_(0, own[sel], (y ** 2).sum(1).double())
        cnt.index_add_(0, own[sel], torch.ones(len(sel), device=dev, dtype=torch.float64))
# ---- the three questions, as finite-difference counterfactuals on the fitted function ----
with torch.no_grad():
    allg = torch.arange(NG, device=dev)
    rbar = rho[tr[:200000]].mean(0, keepdim=True).expand(NG, -1).contiguous()
    z0 = torch.zeros(0, dtype=torch.long, device=dev)
    none_deg = torch.zeros(NG, dtype=torch.long, device=dev)
    dmed = float(edist_t.median()) if len(edist_t) else 10.0
    one = torch.ones(NG, dtype=torch.long, device=dev)
    bi = torch.arange(NG, device=dev)
    nd1 = torch.full((NG,), dmed, device=dev)
    orT = torch.as_tensor(or_idx, dtype=torch.long, device=dev)
    # (iii) SELF: own gene = g, no neighbours
    self_mu = model(allg, rbar, z0, torch.zeros(0, device=dev), z0, none_deg)
    d_self = (self_mu - self_mu[orT].mean(0, keepdim=True)).cpu().numpy()
    # (i) SENDER: own gene held at an OR control, exactly one neighbour of gene g
    orep = orT[0].expand(NG)
    nbr_mu = model(orep, rbar, allg, nd1, bi, one)
    d_nbr = (nbr_mu - nbr_mu[orT].mean(0, keepdim=True)).cpu().numpy()
    # (ii) DENSITY: d mu / d rho at gene g, referenced to OR  -> effect modification gamma(g)
    DCOL = [5, 6]                       # graph degree columns of rho (already standardised)
    rp_, rm_ = rbar.clone(), rbar.clone()
    rp_[:, DCOL] += 0.5; rm_[:, DCOL] -= 0.5
    gp = model(allg, rp_, z0, torch.zeros(0, device=dev), z0, none_deg)
    gm = model(allg, rm_, z0, torch.zeros(0, device=dev), z0, none_deg)
    slope = gp - gm
    d_dens = (slope - slope[orT].mean(0, keepdim=True)).cpu().numpy()
S, T = sse.cpu().numpy(), sst.cpu().numpy()
R2 = 1.0 - S.sum() / max(T.sum(), 1e-30)
np.savez(f'{OUT}/{TAG}.npz', sse=S, sst=T, cnt=cnt.cpu().numpy(), R2=R2,
         arch=ARCH, edge=EDGE, agg=AGG, rank=RANK_R, fold=FOLD, nparam=npar, seed=SEED_ARG,
         eval_idx=te.cpu().numpy().astype(np.int64),
         d_self=d_self.astype(np.float32), d_nbr=d_nbr.astype(np.float32),
         d_dens=d_dens.astype(np.float32), perm=PERM)
print(f'[{TAG}] held-out R2 {R2:+.6f}  ({time.time()-t0:.0f}s)  -> {OUT}/{TAG}.npz', flush=True)
