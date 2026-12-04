"""vNext -- load the cache ONCE, then run a whole sweep of fits in-process.

Per-fit wall time was dominated by reloading 14 GB of cache (~50 s) to train for ~25 s. The data
are identical across every fit in the sweep -- only the gene LABELS change between permutation
draws -- so loading once turns a 7-hour job into ~2.3 hours of pure training.

usage: vn_cond_sweep.py <jobfile>      jobfile lines: arch rank fold perm
"""
import os, sys, time, glob, re
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vn_cond_models import CondModel, build_batch

JOBS = [l.split() for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
VN = os.environ.get('VNROOT', '/mnt/SPATIAL/vnext')
CACHE = os.environ.get('CACHE', f'{VN}/cond_cache_mknn4'); OUT = os.environ.get('CONDOUT', f'{VN}/cond_out'); os.makedirs(OUT, exist_ok=True)
BS, LR, WD, D, NEVAL = 8192, 2e-3, 1e-5, 64, 2_000_000
STEPS = int(os.environ.get("STEPS", "6000"))
# SEED is exposed so the SAME data can be refit with different SGD randomness. Disjoint-half
# reliability confounds two noise sources: estimation noise (different cells) and optimisation
# noise (different SGD trajectory). PCA has only the first, so the comparison is unfair to the
# networks until same-half/different-seed agreement is measured and divided out.
SEED = int(os.environ.get("SEED", "20260915"))
# e.g. TRAINPLATES="0,1,2,3;4,5,6,7" -> fold 0 trains on plates 0-3, fold 1 on plates 4-7
TRAINPLATES = ([[int(x) for x in grp.split(",")] for grp in os.environ["TRAINPLATES"].split(";")]
               if os.environ.get("TRAINPLATES") else None)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if dev.type == 'cpu': torch.set_num_threads(int(os.environ.get('NTHREADS', '30')))
print(f'device={dev} | {len(JOBS)} jobs', flush=True)

t0 = time.time()
Xs, OW, RH, PL, PA, EG, AL, ED, ES = [], [], [], [], [], [], [], [], []
off = 0
WELLS = sorted(f for f in glob.glob(f'{CACHE}/*.npz')
                if not os.path.basename(f).startswith('_'))
for f in WELLS:
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); RH.append(z['rho']); PA.append(z['pat'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    EG.append(z['ego'].astype(np.int64) + off); AL.append(z['alt'].astype(np.int64) + off)
    ED.append(z['edist']); ES.append(z['esame']); off += n; del z
Xnp = np.concatenate(Xs); del Xs
# SYNTHETIC POSITIVE CONTROLS. Plant a known sender effect exactly as the model parameterises one:
#   x_i <- x_i + mean_{j in N_i} delta_{g_j}   (different-guide edges only)
# so gene g's true sender contrast IS delta_g, and power/FDR are directly measurable.
SPK = os.environ.get('SPIKE', '')
if SPK:
    _ow = np.concatenate(OW).astype(np.int64)
    _eg = np.concatenate(EG); _al = np.concatenate(AL); _es = np.concatenate(ES)
    _D = np.load(SPK)['delta'].astype(np.float32)
    _k = ~_es; _e, _a = _eg[_k], _al[_k]
    _n = Xnp.shape[0]
    _c = np.maximum(np.bincount(_e, minlength=_n), 1).astype(np.float32)
    _dg = _ow[_a]
    for _j in range(Xnp.shape[1]):
        Xnp[:, _j] += (np.bincount(_e, weights=_D[_dg, _j].astype(np.float64),
                                   minlength=_n) / _c).astype(np.float16)
    print(f'SPIKE planted from {SPK}', flush=True)
X = torch.from_numpy(Xnp); del Xnp
own0 = np.concatenate(OW).astype(np.int64); rho = torch.from_numpy(np.concatenate(RH))
plate = np.concatenate(PL); pat = np.concatenate(PA)
ego0 = np.concatenate(EG); alt0 = np.concatenate(AL); ed0 = np.concatenate(ED); es0 = np.concatenate(ES)
N, NF = X.shape; NG = int(own0.max()) + 1
print(f'loaded {N:,} cells | {len(ego0):,} edges | {NF} feats [{time.time()-t0:.0f}s]', flush=True)

BLOCK = (np.load(f'{VN}/block.npz')['BLOCK'].astype(np.int64)
         if os.path.exists(f'{VN}/block.npz') else np.zeros(int(pat.max()) + 1, np.int64))
upat, inv = np.unique(pat, return_inverse=True)
first = np.zeros(len(upat), np.int64); np.put(first, inv[::-1], np.arange(len(pat))[::-1])
pgene0 = own0[first]; psize = np.bincount(inv, minlength=len(upat))
STRAT = BLOCK[upat] * 6 + np.digitize(psize, [2, 3, 5, 9, 17])
SBASE = np.argsort(STRAT, kind='stable')
# gene list: Funk carries it in fullfeat.npz, PERISCOPE in the cache's own _meta.npz
if os.path.exists(f'{VN}/fullfeat.npz'):
    genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
else:
    genes = np.load(f'{CACHE}/_meta.npz', allow_pickle=True)['genes'].astype(str)
or_idx = np.where([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])[0]

# ---- optional: split non-targeting into pseudo-genes, as a SECOND calibration yardstick ----
# The 28 OR cutting controls may be internally heterogeneous (28 loci, different chromatin,
# different cutting efficiency), in which case they are not a null set and lambda_OR is inflated
# for a real reason. NTC pseudo-genes are homogeneous by construction, so they isolate whether the
# inflation is the NULL (both sets inflated) or the CONTROL SET (only OR inflated). They are used
# only as a yardstick -- OR remains the reference for the contrasts, because NTC guides do not cut
# and so cannot subtract the DSB response.
NPS = int(os.environ.get('NTCPSEUDO', '0'))
ntc_i = int(np.where(np.char.startswith(genes, 'nontarget'))[0][0])
ntc_mask_out = np.zeros(NG + NPS, bool)
if NPS:
    GU = []
    for f in WELLS:
        z = np.load(f); GU.append(z['guide']); del z
    guide = np.concatenate(GU); del GU
    isn = own0 == ntc_i
    ug = np.unique(guide[isn])
    rgi = np.random.default_rng(4242).permutation(len(ug)) % NPS
    gmap = dict(zip(ug.tolist(), rgi.tolist()))
    own0 = own0.copy()
    own0[isn] = NG + np.array([gmap[g] for g in guide[isn]], np.int64)
    pgene0 = own0[first]
    NG = NG + NPS
    ntc_mask_out[-NPS:] = True
    print(f'NTC split into {NPS} pseudo-genes from {len(ug)} guides '
          f'({isn.sum():,} cells); NG -> {NG}', flush=True)
np.savez(f'{VN}/ntc_pseudogenes.npz', mask=ntc_mask_out, npseudo=NPS, ntc_index=ntc_i)

CSR = {}
for edge in ('exclude',):
    k = ~es0 if edge == 'exclude' else np.ones(len(ego0), bool)
    e, a, d = ego0[k], alt0[k], ed0[k]
    o = np.argsort(e, kind='stable')
    CSR[edge] = (torch.from_numpy(np.concatenate([[0], np.cumsum(np.bincount(e[o], minlength=N))])).to(dev),
                 torch.from_numpy(a[o]).to(dev), torch.from_numpy(d[o]).to(dev))
X = X.to(dev); rho_d = rho.to(dev)
print(f'resident on {dev} [{time.time()-t0:.0f}s]', flush=True)

for ji, (ARCH, RK, FO, PM) in enumerate(JOBS):
    RK, FO, PM = int(RK), int(FO), int(PM)
    TAG = f'{ARCH}_exclude_mean_r{RK}_f{FO}' + (f'_p{PM}' if PM else '')
    if os.path.exists(f'{OUT}/{TAG}.npz'): continue
    tt = time.time()
    if PM:
        rp = np.random.default_rng(21200 + PM)
        key = STRAT * (1 << 22) + (rp.random(len(upat)) * (1 << 22)).astype(np.int64)
        o2 = np.argsort(key, kind='stable')
        pg = np.empty(len(upat), np.int64); pg[SBASE] = pgene0[o2]
        own_np = pg[inv]
    else:
        own_np = own0
    own = torch.from_numpy(own_np).to(dev)
    # TRAINPLATES lets a fit train on an ARBITRARY plate set instead of leave-one-out.
    # Needed because split-half reliability across leave-one-out folds is confounded: every
    # fold's model sees 7 of 8 plates, so folds 0-3 and 4-7 share most of their training data
    # and their contrasts agree for that reason alone. Disjoint halves make the test honest.
    trm = np.isin(plate, TRAINPLATES[FO]) if TRAINPLATES else (plate != FO)
    tri = torch.from_numpy(np.where(trm)[0]).to(dev)
    # chunked float64 accumulation: X[mask].float() would materialise an ~19 GB fp32 copy
    s1 = torch.zeros(NF, dtype=torch.float64, device=dev); s2 = torch.zeros_like(s1)
    for aa in range(0, len(tri), 2_000_000):
        c = X[tri[aa:aa+2_000_000]].double(); s1 += c.sum(0); s2 += (c*c).sum(0); del c
    nn_ = float(len(tri))
    mu = (s1/nn_).float(); sd = ((s2/nn_)-(s1/nn_)**2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)
    r1 = torch.zeros(rho_d.shape[1], dtype=torch.float64, device=dev); r2 = torch.zeros_like(r1)
    for aa in range(0, len(tri), 2_000_000):
        c = rho_d[tri[aa:aa+2_000_000]].double(); r1 += c.sum(0); r2 += (c*c).sum(0); del c
    rmu = (r1/nn_).float(); rsd = ((r2/nn_)-(r1/nn_)**2).clamp(min=1e-12).sqrt().float().clamp(min=1e-6)
    rz = (rho_d - rmu) / rsd
    indptr, indices, edist_t = CSR['exclude']
    tr = tri
    tea = np.where(~trm)[0]; rs = np.random.default_rng(1000 + FO)
    te = torch.from_numpy(np.sort(rs.choice(tea, min(NEVAL, len(tea)), replace=False))).to(dev)
    torch.manual_seed(SEED)
    model = CondModel(ARCH, NG, NF, rz.shape[1], or_idx, r=RK, d=D, agg='mean').to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=.15)
    lf = nn.MSELoss(); g = torch.Generator(device=dev); g.manual_seed(SEED)
    model.train()
    for s in range(STEPS):
        sel = tr[torch.randint(0, len(tr), (BS,), device=dev, generator=g)]
        nbr, nd, bidx, deg = build_batch(sel, indptr, indices, edist_t, dev)
        opt.zero_grad(set_to_none=True)
        lf(model(own[sel], rz[sel], own[nbr], nd, bidx, deg), (X[sel].float()-mu)/sd).backward()
        opt.step()
        if s < STEPS-1: sch.step()
    model.eval()
    sse = torch.zeros(NG, device=dev, dtype=torch.float64); sst = torch.zeros_like(sse); cnt = torch.zeros_like(sse)
    with torch.no_grad():
        for a in range(0, len(te), 65536):
            sel = te[a:a+65536]
            nbr, nd, bidx, deg = build_batch(sel, indptr, indices, edist_t, dev)
            y = (X[sel].float()-mu)/sd; p = model(own[sel], rz[sel], own[nbr], nd, bidx, deg)
            sse.index_add_(0, own[sel], ((y-p)**2).sum(1).double())
            sst.index_add_(0, own[sel], (y**2).sum(1).double())
            cnt.index_add_(0, own[sel], torch.ones(len(sel), device=dev, dtype=torch.float64))
        allg = torch.arange(NG, device=dev)
        rbar = rz[tr[:200000]].mean(0, keepdim=True).expand(NG, -1).contiguous()
        z0 = torch.zeros(0, dtype=torch.long, device=dev); zf = torch.zeros(0, device=dev)
        nd0 = torch.zeros(NG, dtype=torch.long, device=dev); one = torch.ones(NG, dtype=torch.long, device=dev)
        bi = torch.arange(NG, device=dev); dmed = float(edist_t.median())
        orT = torch.as_tensor(or_idx, dtype=torch.long, device=dev)
        sm = model(allg, rbar, z0, zf, z0, nd0); d_self = (sm - sm[orT].mean(0, keepdim=True)).cpu().numpy()
        nm = model(orT[0].expand(NG), rbar, allg, torch.full((NG,), dmed, device=dev), bi, one)
        d_nbr = (nm - nm[orT].mean(0, keepdim=True)).cpu().numpy()
        # RECEIVER GAIN. The additive model forces each gene's MEAN residual to ~0 (that is what
        # U[g] absorbs), so a receiver effect cannot show up there. What survives is a gene-specific
        # GAIN on the neighbour term: do cells of gene g respond more, or less, to their neighbours
        # than the additive fit assumes?
        #     a_g = <resid_i, n_i> / <n_i, n_i>   over gene g's own cells, OR-referenced
        # This is weaker than the bilinear interaction (which asks WHICH neighbour gene matters, and
        # measured -1.27e-03, i.e. it hurts) -- it only asks about overall responsiveness.
        num = torch.zeros(NG, device=dev, dtype=torch.float64)
        den = torch.zeros(NG, device=dev, dtype=torch.float64)
        for a in range(0, len(te), 65536):
            sel = te[a:a+65536]
            nbr, nd, bidx, deg = build_batch(sel, indptr, indices, edist_t, dev)
            y = (X[sel].float() - mu) / sd
            full = model(own[sel], rz[sel], own[nbr], nd, bidx, deg)
            zz = torch.zeros(0, dtype=torch.long, device=dev)
            nz = torch.zeros(len(sel), dtype=torch.long, device=dev)
            base = model(own[sel], rz[sel], zz, torch.zeros(0, device=dev), zz, nz)
            nterm = full - base                       # the model's neighbour contribution
            resid = y - full
            num.index_add_(0, own[sel], (resid * nterm).sum(1).double())
            den.index_add_(0, own[sel], (nterm * nterm).sum(1).double())
        a_g = (num / den.clamp(min=1e-12)).float()
        d_recv = (a_g - a_g[orT].mean()).cpu().numpy()
        rp_, rm_ = rbar.clone(), rbar.clone(); rp_[:, [5, 6]] += .5; rm_[:, [5, 6]] -= .5
        sl = model(allg, rp_, z0, zf, z0, nd0) - model(allg, rm_, z0, zf, z0, nd0)
        d_dens = (sl - sl[orT].mean(0, keepdim=True)).cpu().numpy()
        # FULL DOSE-RESPONSE. The finite difference above is a LOCAL LINEAR slope -- exactly the
        # quantity PCA computes in closed form, which throws away the model's one large genuine
        # advantage (a nonlinear density response: M0n vs M0 = -3.07e-02). Carry the whole curve
        # mu(g, rho) over a grid instead; PCA cannot produce this at all.
        GRID = torch.linspace(-2.0, 2.0, 9, device=dev)
        curve = torch.empty(NG, len(GRID), NF, device=dev)
        for gi_, gv in enumerate(GRID):
            rg = rbar.clone(); rg[:, [5, 6]] = gv
            curve[:, gi_] = model(allg, rg, z0, zf, z0, nd0)
        curve = curve - curve[orT].mean(0, keepdim=True)          # OR-referenced at every rho
        d_curve = curve.cpu().numpy().astype(np.float32)
        # ALSO: rho-MARGINALISED self contrast, matching PCA's estimand (total, not direct effect).
        # PCA averages over each gene's own density distribution; evaluating at rho-bar does not.
        gsum = torch.zeros(NG, NF, device=dev, dtype=torch.float64)
        gcnt = torch.zeros(NG, device=dev, dtype=torch.float64)
        for a in range(0, len(te), 65536):
            sel = te[a:a+65536]
            nz = torch.zeros(len(sel), dtype=torch.long, device=dev)
            zz = torch.zeros(0, dtype=torch.long, device=dev)
            pm = model(own[sel], rz[sel], zz, torch.zeros(0, device=dev), zz, nz)
            gsum.index_add_(0, own[sel], pm.double()); gcnt.index_add_(0, own[sel], torch.ones(len(sel), device=dev, dtype=torch.float64))
        gm_ = (gsum / gcnt.clamp(min=1).unsqueeze(1)).float()
        d_self_marg = (gm_ - gm_[orT].mean(0, keepdim=True)).cpu().numpy()
    S, T = sse.cpu().numpy(), sst.cpu().numpy()
    np.savez(f'{OUT}/{TAG}.npz', sse=S, sst=T, cnt=cnt.cpu().numpy(),
             R2=1-S.sum()/max(T.sum(), 1e-30), arch=ARCH, edge='exclude', agg='mean',
             rank=RK, fold=FO, perm=PM, seed=0,
             d_self=d_self.astype(np.float32), d_nbr=d_nbr.astype(np.float32),
             d_dens=d_dens.astype(np.float32), d_curve=d_curve,
             d_recv=d_recv.astype(np.float32),
             d_self_marg=d_self_marg.astype(np.float32), rho_grid=GRID.cpu().numpy())
    print(f'[{ji+1}/{len(JOBS)}] {TAG} R2 {1-S.sum()/T.sum():+.6f} ({time.time()-tt:.0f}s)', flush=True)
print(f'=== SWEEP DONE [{time.time()-t0:.0f}s] ===', flush=True)
