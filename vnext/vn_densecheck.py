"""Run the PURE-DENSITY synthetic through the CORRECTED pipeline (degree partialled out of the
outcome + clone-size-stratified null).  If the correction works, a gene-signal-free outcome should
now yield near-zero calls."""
import sys, time
sys.path.insert(0,'/home/unix/hni/OPSpatial/vnext')
import numpy as np, vn_common as C, vn_kernels as K, vn_q as Q
from vn_fitness import patch_cells
from scipy.stats import norm
NG=len(C.genes()); NB=C.NB; NCH=C.NCH; NPC=C.NPC
mode='hard_clone'; nperm=60
I=C.idx(); UG=I['UG'].astype(np.int64); BLOCK=I['BLOCK'].astype(np.int64); NU=len(UG)
W=np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy'); pc=patch_cells()
ref=np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz',allow_pickle=True)
keep=C.admit(ref['n_band'][:,0])[1]
rng=np.random.default_rng(C.SEED_SIM+7); t0=time.time()
U=np.zeros((NU,NB,NCH),np.float32)
for w in C.wells():
    z=np.load(f'{C.VN_EXP}_{mode}/{w}.npz'); ncell=int(z['ncell']); gtile=z['tile'].astype(np.int64)
    deg=z['deg'].astype(np.float64)
    b=np.load(f'{C.B14}/{w}.npz')
    Y=rng.standard_normal((ncell,NCH))
    dg=b['Z'][:ncell,7].astype(np.float64)
    Y[:,:NPC]+=((dg-dg.mean())/(dg.std() or 1.0))[:,None]
    ut,tl=np.unique(gtile,return_inverse=True); cnt=np.maximum(np.bincount(tl,minlength=len(ut)),1).astype(float)
    def ctr(M): return M-(np.stack([np.bincount(tl,weights=M[:,c],minlength=len(ut)) for c in range(M.shape[1])],1)/cnt[:,None])[tl]
    Yc=ctr(Y); Dc=ctr(deg)
    G=Dc.T@Dc; G[np.diag_indices_from(G)]+=1e-9*max(np.trace(G)/NB,1e-12)
    Yc=Yc-Dc@np.linalg.solve(G,Dc.T@Yc)            # THE CORRECTION
    ego,alt,band,bb=Q.edges(w); gid=bb['gid'].astype(np.int64); p2=bb['pat'].astype(np.int64)
    lo,hi=C.well_slice(w); ps=np.bincount(p2,minlength=hi-lo).astype(np.int64)
    q=Q.apply_q(mode,gid[ego],gid[alt],p2[ego],p2[alt],band,ps[p2[alt]],None); k=q>0
    K.edge_accumulate(ego[k],(p2[alt[k]]+lo).astype(np.int64),band[k].astype(np.int64),q[k],np.ascontiguousarray(Yc),U,NB)
U2=np.ascontiguousarray(U.reshape(NU,NB*NCH).astype(np.float64)); del U
print('accumulated %.0fs'%(time.time()-t0),flush=True)
ph=np.array([b*NCH+f for b in range(NB) for f in range(NPC)])
strat=BLOCK*6+np.digitize(pc,[2,3,5,9,17])
for nm,st in [('block null',BLOCK),('CORRECTED (clone-size null)',strat)]:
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
    mu=acc/nperm; sd=np.sqrt(np.maximum(acc2/nperm-mu*mu,1e-300)); Z=(obs-mu)/sd
    zb=float(norm.isf(0.05/(2*keep.sum()*Z.shape[1])))
    print('  density synthetic, degree-corrected outcome, %-28s lambda %.3f  genes called %d'%(nm,C.genomic_lambda(Z[keep][:,ph].ravel()),int((np.abs(Z[np.ix_(keep,ph)])>zb).any(1).sum())),flush=True)
print('  (uncorrected outcome under block null gave: lambda 2.926, 247 genes)')
