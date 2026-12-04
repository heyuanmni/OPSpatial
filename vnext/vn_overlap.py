"""Are the genes called on a purely DENSITY-driven synthetic outcome the SAME genes called on real
data?  If so, the real calls are largely a density artefact rather than gene-specific biology."""
import sys, time
sys.path.insert(0,'/home/unix/hni/OPSpatial/vnext')
import numpy as np, vn_common as C, vn_kernels as K, vn_q as Q
from vn_fitness import patch_cells
from scipy.stats import norm, spearmanr
NG=len(C.genes()); NB=C.NB; NCH=C.NCH; NPC=C.NPC
mode='hard_clone'; nperm=60
I=C.idx(); UG=I['UG'].astype(np.int64); BLOCK=I['BLOCK'].astype(np.int64); NU=len(UG)
W=np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy'); pc=patch_cells()
ref=np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz',allow_pickle=True)
keep=C.admit(ref['n_band'][:,0])[1]
rng=np.random.default_rng(C.SEED_SIM+7)
U=np.zeros((NU,NB,NCH),np.float32)
t0=time.time()
for w in C.wells():
    z=np.load(f'{C.VN_EXP}_{mode}/{w}.npz'); ncell=int(z['ncell']); gtile=z['tile'].astype(np.int64)
    b=np.load(f'{C.B14}/{w}.npz')
    Y=rng.standard_normal((ncell,NCH))
    deg=b['Z'][:ncell,7].astype(np.float64)
    Y[:,:NPC]+=((deg-deg.mean())/(deg.std() or 1.0))[:,None]
    ut,tl=np.unique(gtile,return_inverse=True); cnt=np.maximum(np.bincount(tl,minlength=len(ut)),1).astype(float)
    Y-=(np.stack([np.bincount(tl,weights=Y[:,c],minlength=len(ut)) for c in range(NCH)],1)/cnt[:,None])[tl]
    ego,alt,band,bb=Q.edges(w); gid=bb['gid'].astype(np.int64); p2=bb['pat'].astype(np.int64)
    lo,hi=C.well_slice(w); ps=np.bincount(p2,minlength=hi-lo).astype(np.int64)
    q=Q.apply_q(mode,gid[ego],gid[alt],p2[ego],p2[alt],band,ps[p2[alt]],None)
    k=q>0
    K.edge_accumulate(ego[k],(p2[alt[k]]+lo).astype(np.int64),band[k].astype(np.int64),q[k],np.ascontiguousarray(Y),U,NB)
U2=np.ascontiguousarray(U.reshape(NU,NB*NCH).astype(np.float64)); del U
print('accumulated %.0fs'%(time.time()-t0),flush=True)
ph=np.array([b*NCH+f for b in range(NB) for f in range(NPC)])
def run(st):
    bs=np.argsort(st,kind='stable')
    def stat(lab):
        S=np.zeros((NG,NB*NCH)); n=np.zeros((NG,NB))
        K.patch_to_gene(lab,U2,S)
        for bn in range(NB): K.patch_to_gene_count(lab,W[:,bn],n[:,bn])
        return (S.reshape(NG,NB,NCH)/np.maximum(n,1)[:,:,None]).reshape(NG,-1)
    obs=stat(UG); rp=np.random.default_rng(C.SEED_PERM)
    acc=np.zeros_like(obs); acc2=np.zeros_like(obs)
    for i in range(nperm):
        key=st*(1<<22)+(rp.random(NU)*(1<<22)).astype(np.int64)
        o=np.argsort(key,kind='stable'); lp=np.empty_like(UG); lp[bs]=UG[o]
        e=stat(lp); acc+=e; acc2+=e*e
    mu=acc/nperm; sd=np.sqrt(np.maximum(acc2/nperm-mu*mu,1e-300))
    return (obs-mu)/sd
Zd=run(BLOCK)
zb=float(norm.isf(0.05/(2*keep.sum()*Zd.shape[1])))
syn=keep&(np.abs(Zd[:,ph])>zb).any(1)
Zr=np.nan_to_num(ref['Z']); real=keep&(np.abs(Zr[:,ph])>zb).any(1)
ov=int((syn&real).sum())
import scipy.stats as ss
tab=[[ov,int((syn&~real).sum())],[int((~syn&real).sum()),int((~syn&~real).sum()&keep.sum())]]
orr,p=ss.fisher_exact([[ov,int((syn&~real).sum())],[int((~syn&real).sum()),int((keep&~syn&~real).sum())]])
print()
print('DENSITY-ONLY synthetic calls: %d   REAL-data calls: %d   OVERLAP: %d'%(syn.sum(),real.sum(),ov))
print('expected overlap by chance: %.1f   Fisher OR %.1f  p=%.2e'%(syn.sum()*real.sum()/keep.sum(),orr,p))
print('fraction of REAL calls also called on pure density: %.1f%%'%(100*ov/max(real.sum(),1)))
print()
print('Spearman(|z| real, |z| density-synthetic) over testable genes: %+.4f'%spearmanr(np.abs(Zr[keep][:,ph]).max(1),np.abs(Zd[keep][:,ph]).max(1)).statistic)
np.savez('/mnt/SPATIAL/vnext/density_artifact.npz',Z=Zd,syn=syn,real=real,keep=keep)
