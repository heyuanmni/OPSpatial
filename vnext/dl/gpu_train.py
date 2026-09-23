"""Standalone GPU trainer: trains all ablation configs, saves tau_{cfg}.npy. No vn_common/priors.
usage: gpu_train.py <data_dir> <out_dir> <NG> [epochs]"""
import os, sys, time, glob
import numpy as np, torch, torch.nn as nn
from torch.autograd import Function

DATA, OUT, NG = sys.argv[1], sys.argv[2], int(sys.argv[3])
SPIKE=np.load(os.environ['SPIKE_GENES']) if os.environ.get('SPIKE_GENES') else None
SPIKE_SET=set(SPIKE.tolist()) if SPIKE is not None else None
SPIKE_DELTA=float(os.environ.get('SPIKE_DELTA','0.1'))
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 20
os.makedirs(OUT, exist_ok=True)
CSBINS = np.array([2,3,5,9,17]); dev = 'cuda' if torch.cuda.is_available() else 'cpu'

class GR(Function):
    @staticmethod
    def forward(ctx,x,l): ctx.l=l; return x.view_as(x)
    @staticmethod
    def backward(ctx,g): return -ctx.l*g, None

def tmean(X,tile):
    nt=int(tile.max())+1
    s=torch.zeros(nt,X.shape[1],device=X.device).index_add_(0,tile,X)
    c=torch.zeros(nt,device=X.device).index_add_(0,tile,torch.ones_like(tile,dtype=X.dtype)).clamp(min=1)
    return (s/c.unsqueeze(1))[tile]

def load(w):
    z=np.load(f'{DATA}/{w}.npz'); nc=int(z['R'].shape[0])
    ego=np.repeat(np.arange(nc),z['degree_i'])
    R=z['R'].astype(np.float32).copy()
    if SPIKE_SET is not None:
        em=(z['nb_band']==0)&np.isin(z['nb_gene'],SPIKE)
        R[:,0]+=SPIKE_DELTA*np.bincount(ego[em],minlength=nc).astype(np.float32)
    t=lambda a,dt: torch.tensor(a.astype(dt),device=dev)
    return dict(nc=nc, R=t(R,np.float32), ego=t(ego,np.int64), nb=t(z['nb_gene'],np.int64),
        band=t(z['nb_band'],np.int64), deg=t(z['degree_i'],np.float32), kept=torch.tensor(z['kept'],device=dev),
        gene=t(z['gene_i'],np.int64), tile=t(z['tile_i'],np.int64),
        clone_ego=t(z['clone_i'][ego],np.int64))

def sperm(clone_ego, rng):
    s=np.digitize(clone_ego,CSBINS); p=np.arange(len(s))
    for v in np.unique(s):
        m=np.where(s==v)[0]; p[m]=m[rng.permutation(len(m))]
    return p

def train(cfg):
    tau=nn.Embedding(NG,44).to(dev); nn.init.normal_(tau.weight,0,1e-3)
    bw=nn.Parameter(torch.tensor([1.,.5,.25],device=dev))
    adv=nn.Sequential(nn.Linear(44,256),nn.ReLU(),nn.Linear(256,NG)).to(dev) if cfg['adv'] else None
    ps=list(tau.parameters())+[bw]+(list(adv.parameters()) if adv else [])
    opt=torch.optim.Adam(ps,5e-3); rng=np.random.default_rng(0); t0=time.time()
    for ep in range(EPOCHS):
        tot=0.
        for wi in rng.permutation(len(BATCH)):
            b=BATCH[wi]; ego=b['ego']; kept=b['kept']; tile=b['tile'] if cfg['tile_center'] else None
            contrib=tau(b['nb'])*bw[b['band']].unsqueeze(1)
            Rh=torch.zeros(b['nc'],44,device=dev).index_add_(0,ego,contrib)
            if cfg['degree_norm']: Rh=Rh/b['deg'].clamp(min=1).unsqueeze(1)
            R=b['R']
            if tile is not None: Rh=Rh-tmean(Rh,tile); R=R-tmean(R,tile)
            loss=nn.functional.huber_loss(Rh[kept],R[kept])
            if adv is not None:
                ki=torch.where(kept)[0]; sub=ki[torch.randint(len(ki),(min(8192,len(ki)),),device=dev)]
                loss=loss+0.3*nn.functional.cross_entropy(adv(GR.apply(Rh[sub],1.0)),b['gene'][sub])
            if cfg['perm']:
                pe=sperm(b['clone_ego'].cpu().numpy(),rng); gp=b['nb'][torch.tensor(pe,device=dev)]
                Rp=torch.zeros(b['nc'],44,device=dev).index_add_(0,ego,tau(gp)*bw[b['band']].unsqueeze(1))
                if cfg['degree_norm']: Rp=Rp/b['deg'].clamp(min=1).unsqueeze(1)
                if tile is not None: Rp=Rp-tmean(Rp,tile)
                loss=loss+0.5*torch.relu(((Rh[kept]-R[kept])**2).mean()-((Rp[kept]-R[kept])**2).mean())
            opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss.detach())
        if ep%5==0 or ep==EPOCHS-1: print(f'    ep {ep} loss {tot/len(wells):.4f} [{time.time()-t0:.0f}s]',flush=True)
    return tau.weight.detach().cpu().numpy()

CONFIGS={'full':dict(degree_norm=1,tile_center=1,adv=1,perm=1),
 'no_degree':dict(degree_norm=0,tile_center=1,adv=1,perm=1),
 'no_tile':dict(degree_norm=1,tile_center=0,adv=1,perm=1),
 'no_adv':dict(degree_norm=1,tile_center=1,adv=0,perm=1),
 'no_perm':dict(degree_norm=1,tile_center=1,adv=1,perm=0),
 'linear':dict(degree_norm=1,tile_center=1,adv=0,perm=0)}
if len(sys.argv)>5:
    sel=sys.argv[5].split(','); CONFIGS={k:CONFIGS[k] for k in sel}
wells=[os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{DATA}/*.npz'))]
print(f'device={dev} wells={len(wells)} NG={NG} epochs={EPOCHS}; caching to GPU...',flush=True)
BATCH=[load(w) for w in wells]; print(f'cached {len(BATCH)} wells on {dev}',flush=True)
for name,cfg in CONFIGS.items():
    print(f'--- {name} ---',flush=True); tau=train(cfg); np.save(f'{OUT}/tau_{name}.npy',tau)
    print(f'    saved tau_{name}.npy',flush=True)
print('ALL_DONE',flush=True)
