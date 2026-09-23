"""Full ablation on CPU with RAM-cached batches: train each config, dual-axis eval, emit table."""
import os, sys, glob, json, time
import numpy as np, torch, torch.nn as nn
from torch.autograd import Function
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
from eval import score_embedding, or_lambda
DL = f'{C.VN}/dl'; NG = len(C.genes()); CSBINS = np.array([2,3,5,9,17])
torch.set_num_threads(int(os.environ.get('NTHREAD', '16')))
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 12

class GR(Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None

def tmean(X, tile):
    nt = int(tile.max()) + 1
    s = torch.zeros(nt, X.shape[1]).index_add_(0, tile, X)
    c = torch.zeros(nt).index_add_(0, tile, torch.ones_like(tile, dtype=X.dtype)).clamp(min=1)
    return (s / c.unsqueeze(1))[tile]

def sperm(clone_ego, rng):
    s = np.digitize(clone_ego, CSBINS); p = np.arange(len(s))
    for v in np.unique(s):
        m = np.where(s == v)[0]; p[m] = m[rng.permutation(len(m))]
    return p

C.log('[run_cpu] preloading 46 wells to RAM...')
wells = [os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{DL}/*.npz'))]
BATCH = []; t0 = time.time()
for w in wells:
    z = np.load(f'{DL}/{w}.npz'); nc = int(z['R'].shape[0]); ego = np.repeat(np.arange(nc), z['degree_i'])
    BATCH.append(dict(nc=nc, R=torch.tensor(z['R']), ego=torch.tensor(ego, dtype=torch.long),
        nb=torch.tensor(z['nb_gene'].astype(np.int64)), band=torch.tensor(z['nb_band'].astype(np.int64)),
        deg=torch.tensor(z['degree_i'].astype(np.float32)), kept=torch.tensor(z['kept']),
        gene=torch.tensor(z['gene_i'].astype(np.int64)), tile=torch.tensor(z['tile_i'].astype(np.int64)),
        clone_ego=z['clone_i'][ego].astype(np.int64)))
C.log(f'[run_cpu] cached {len(BATCH)} wells [{time.time()-t0:.0f}s]')

def train(cfg):
    tau = nn.Embedding(NG, 44); nn.init.normal_(tau.weight, 0, 1e-3)
    bw = nn.Parameter(torch.tensor([1., .5, .25]))
    adv = nn.Sequential(nn.Linear(44, 256), nn.ReLU(), nn.Linear(256, NG)) if cfg['adv'] else None
    ps = list(tau.parameters()) + [bw] + (list(adv.parameters()) if adv else [])
    opt = torch.optim.Adam(ps, 5e-3); rng = np.random.default_rng(0); t0 = time.time()
    for ep in range(EPOCHS):
        tot = 0.
        for wi in rng.permutation(len(BATCH)):
            b = BATCH[wi]; ego = b['ego']; kept = b['kept']; tile = b['tile'] if cfg['tile_center'] else None
            Rh = torch.zeros(b['nc'], 44).index_add_(0, ego, tau(b['nb']) * bw[b['band']].unsqueeze(1))
            if cfg['degree_norm']: Rh = Rh / b['deg'].clamp(min=1).unsqueeze(1)
            R = b['R']
            if tile is not None: Rh = Rh - tmean(Rh, tile); R = R - tmean(R, tile)
            loss = nn.functional.huber_loss(Rh[kept], R[kept])
            if adv is not None:
                ki = torch.where(kept)[0]; sub = ki[torch.randint(len(ki), (min(8192, len(ki)),))]
                loss = loss + 0.3 * nn.functional.cross_entropy(adv(GR.apply(Rh[sub], 1.0)), b['gene'][sub])
            if cfg['perm']:
                gp = b['nb'][torch.tensor(sperm(b['clone_ego'], rng))]
                Rp = torch.zeros(b['nc'], 44).index_add_(0, ego, tau(gp) * bw[b['band']].unsqueeze(1))
                if cfg['degree_norm']: Rp = Rp / b['deg'].clamp(min=1).unsqueeze(1)
                if tile is not None: Rp = Rp - tmean(Rp, tile)
                loss = loss + 0.5 * torch.relu(((Rh[kept]-R[kept])**2).mean() - ((Rp[kept]-R[kept])**2).mean())
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss.detach())
        if ep % 4 == 0 or ep == EPOCHS-1: C.log(f'    ep {ep} loss {tot/len(BATCH):.4f} [{time.time()-t0:.0f}s]')
    return tau.weight.detach().numpy()

CONFIGS = {'full': dict(degree_norm=1, tile_center=1, adv=1, perm=1),
 'no_degree': dict(degree_norm=0, tile_center=1, adv=1, perm=1),
 'no_tile': dict(degree_norm=1, tile_center=0, adv=1, perm=1),
 'no_adv': dict(degree_norm=1, tile_center=1, adv=0, perm=1),
 'no_perm': dict(degree_norm=1, tile_center=1, adv=1, perm=0),
 'linear': dict(degree_norm=1, tile_center=1, adv=0, perm=0)}
rows = []
for name, cfg in CONFIGS.items():
    C.log(f'--- {name} ---'); tau = train(cfg); np.save(f'{DL}/tau_{name}.npy', tau)
    mAP = score_embedding(tau); z = np.abs(tau) / np.maximum(np.median(np.abs(tau), 0), 1e-9); val = or_lambda(z)
    r = dict(variant=name, corum=mAP.get('corum_pairs_filtered'), meanAP=float(np.mean(list(mAP.values()))),
             OR_lambda=val['lambda_OR'], OR_calls=val['OR_calls'], mAP=mAP); rows.append(r)
    C.log(f"    corum={r['corum']:.3f} meanAP={r['meanAP']:.3f} OR-lam={r['OR_lambda']:.2f} ORcalls={r['OR_calls']}")
ok = [r for r in rows if 0.7 <= r['OR_lambda'] <= 1.4 and r['OR_calls'] == 0]; ok.sort(key=lambda r: -r['corum'])
C.jdump(dict(rows=rows, passing_ranked=[r['variant'] for r in ok], best=ok[0]['variant'] if ok else None,
    epochs=EPOCHS), f'{C.VN}/dl_ablation.json')
print('\n=== ABLATION TABLE ===')
print(f"{'variant':12s} {'corumAP':>8s} {'meanAP':>7s} {'OR-lam':>7s} {'ORcall':>6s} {'valid':>5s}")
for r in rows:
    v = 'OK' if (0.7 <= r['OR_lambda'] <= 1.4 and r['OR_calls'] == 0) else 'LEAK'
    print(f"{r['variant']:12s} {r['corum']:8.3f} {r['meanAP']:7.3f} {r['OR_lambda']:7.2f} {r['OR_calls']:6d} {v:>5s}")
print('best passing:', ok[0]['variant'] if ok else None)
C.log('[run_cpu] wrote dl_ablation.json')
