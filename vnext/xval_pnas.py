"""PNAS 2023 antiviral OPS (Carlson et al.), Zenodo 5013414 Dataset S2: do perturbed cells change their neighbours' phenotype?
7 features/cell, positions i,j per well, tiles. Different-guide edges only (clone-mates excluded), NTC as reference,
pseudo-genes built from random sets of the 100 NTC guides as the null; the two wells are independent halves."""
import numpy as np, pandas as pd, time
from scipy.spatial import Delaunay, cKDTree
from scipy import stats
t0=time.time(); d=pd.read_csv('/mnt/XVAL/avail/S2.csv')
FEAT=['sev_cell_median','irf3_cell_median','irf3_nuclear_median','dapi_irf3_nuclear_corr','area_cell','dapi_nuclear_median','rig_cell_median']
X=d[FEAT].to_numpy(float)
for k in (0,1,2,4,5,6): X[:,k]=np.log(np.maximum(X[:,k],1))
tile=(d.well.astype(str)+'_'+d.tile.astype(str)).factorize()[0]; ct=np.bincount(tile)
for k in range(X.shape[1]): X[:,k]-=(np.bincount(tile,weights=X[:,k])/ct)[tile]
X/=X.std(0)
gene=d.gene_symbol.astype(str).to_numpy(); sg=d.sgRNA.astype(str).factorize()[0]; well=(d.well=='B2').to_numpy().astype(int)
ntc=gene=='nontargeting'; gi=pd.Series(gene).factorize(); G=gi[0]; names=np.array(gi[1]); NG=len(names); ntc_id=int(np.where(names=='nontargeting')[0][0])
ij=d[['i','j']].to_numpy(float)
# directed different-guide edges (Delaunay within tile, long edges dropped)
E=[];A=[]
for tl in range(len(ct)):
    k=np.where(tile==tl)[0]
    if len(k)<10: continue
    P=ij[k]; nn=np.median(cKDTree(P).query(P,k=2)[0][:,1]); tri=Delaunay(P); ptr,ind=tri.vertex_neighbor_vertices
    a=np.repeat(np.arange(len(k)),np.diff(ptr)); b=ind; ok=np.hypot(*(P[a]-P[b]).T)<=3*nn; a,b=a[ok],b[ok]; E.append(k[a]); A.append(k[b])
ego=np.concatenate(E); alt=np.concatenate(A)           # ego = receiver, alt = donor
diff=sg[ego]!=sg[alt]; print(f'{len(X):,} cells, {len(ego):,} directed edges, {diff.mean()*100:.1f}% different-guide [{time.time()-t0:.0f}s]',flush=True)
ego,alt=ego[diff],alt[diff]
def contrasts(mask_cells,gene_ids,recv_ntc=False):
    """per gene: self mean, neighbour mean (receivers of donors of that gene), counts; mask_cells selects cells (wells)."""
    out={}
    m=mask_cells[ego]&mask_cells[alt]
    if recv_ntc: m&=ntc[ego]
    e,a=ego[m],alt[m]
    NS=np.bincount(G[mask_cells],minlength=NG).astype(float); SS=np.stack([np.bincount(G[mask_cells],weights=X[mask_cells,k],minlength=NG) for k in range(7)],1)
    NB=np.bincount(G[a],minlength=NG).astype(float); SB=np.stack([np.bincount(G[a],weights=X[e,k],minlength=NG) for k in range(7)],1)
    return SS,NS,SB,NB
def ref_contrast(S,N): 
    mu=S/np.maximum(N,1)[:,None]; return mu-mu[ntc_id]
res={}
for nm,mask,recv in (('pooled',np.ones(len(X),bool),False),('B1',well==0,False),('B2',well==1,False),('pooled, NTC receivers only',np.ones(len(X),bool),True)):
    SS,NS,SB,NB=contrasts(mask,None,recv); res[nm]=(ref_contrast(SS,NS),ref_contrast(SB,NB),NS,NB)
# NTC pseudo-genes: sets of 6 random NTC guides (pooled data)
ntcg=np.unique(sg[ntc]); rng=np.random.default_rng(3)
mask=np.ones(len(X),bool); m=mask[ego]; eE,aA=ego,alt
gs=[(sg==g) for g in ntcg]
selfS={g:(X[sg==g].sum(0),(sg==g).sum()) for g in ntcg}
nbrS={}
for g in ntcg:
    mm=sg[aA]==g; nbrS[g]=(X[eE[mm]].sum(0),mm.sum())
base_self=X[ntc].mean(0); base_nbr=np.sum([nbrS[g][0] for g in ntcg],0)/np.sum([nbrS[g][1] for g in ntcg])
NPS=3000; PS=np.zeros((NPS,7)); PN=np.zeros((NPS,7))
for i in range(NPS):
    sel=rng.choice(ntcg,6,replace=False)
    ss=sum(selfS[g][0] for g in sel); ns=sum(selfS[g][1] for g in sel); sb=sum(nbrS[g][0] for g in sel); nb=sum(nbrS[g][1] for g in sel)
    PS[i]=ss/ns-base_self; PN[i]=sb/max(nb,1)-base_nbr
sdS,sdN=PS.std(0),PN.std(0); print('NTC pseudo-gene null sd  self',np.round(sdS,3),' nbr',np.round(sdN,3),flush=True)
cs,cn,NS,NB=res['pooled']; zs=cs/sdS; zn=cn/sdN
ok=(names!='nontargeting')&(NS>0)&(NB>0)
chis=(zs**2).sum(1); chin=(zn**2).sum(1)
nullchi=lambda P_,sd: ((P_/sd)**2).sum(1)
ps=np.array([(1+(nullchi(PS,sdS)>=c).sum())/(NPS+1) for c in chis]); pn=np.array([(1+(nullchi(PN,sdN)>=c).sum())/(NPS+1) for c in chin])
def bh(p,m):
    idx=np.where(m)[0]; o=idx[np.argsort(p[idx])]; K=len(o); good=p[o]<=0.05*np.arange(1,K+1)/K; out=np.zeros(len(p),bool)
    if good.any(): out[o[:np.max(np.where(good)[0])+1]]=True
    return out
cs_,cn_=bh(ps,ok),bh(pn,ok)
print(f'\nGENES tested {int(ok.sum())}: autonomous calls {int(cs_.sum())}, neighbour calls {int(cn_.sum())}')
print('autonomous top :',[(names[i],round(chis[i],0)) for i in np.argsort(-np.where(ok,chis,0))[:8]])
print('neighbour top  :',[(names[i],round(chin[i],1),round(pn[i],4)) for i in np.argsort(-np.where(ok,chin,0))[:10]])
print('neighbour calls:',[names[i] for i in np.where(cn_)[0]])
print('\nKEY SENDERS: neighbour contrast in null-SD units  [',', '.join(f.split("_")[0] for f in FEAT),']')
for k in ('MAVS','DDX58','IRF3','RELA'):
    i=int(np.where(names==k)[0][0]); print(f'  {k:6s} self z {np.round(zs[i],1)}  nbr z {np.round(zn[i],1)}  chi2 nbr {chin[i]:.1f} p {pn[i]:.4f}')
# replication across wells
print('\nREPLICATION across the two wells (Spearman of gene contrasts over genes; self | neighbour):')
b1s,b1n,_,nb1=res['B1']; b2s,b2n,_,nb2=res['B2']; m2=ok&(nb1>50)&(nb2>50)
for k,f in enumerate(FEAT): print(f'  {f:24s} {stats.spearmanr(b1s[m2,k],b2s[m2,k])[0]:+.2f} | {stats.spearmanr(b1n[m2,k],b2n[m2,k])[0]:+.2f}')
# is the neighbour contrast just the self contrast read through contact?
print('\nneighbour vs own contrast, Spearman across genes per feature:',[round(stats.spearmanr(cs[ok,k],cn[ok,k])[0],2) for k in range(7)])
# NTC-receiver design
r_s,r_n,_,nbr_=res['pooled, NTC receivers only']; zr=r_n/sdN
print('NTC-receiver neighbour z (null sd from all-receiver pseudo-genes, conservative-ish):',{k:np.round(zr[int(np.where(names==k)[0][0])],1).tolist() for k in ('MAVS','DDX58','IRF3','RELA')})
np.savez('/mnt/XVAL/avail/pnas_null.npz',PS=PS,PN=PN)
np.savez('/mnt/XVAL/avail/pnas_result.npz',names=names,cs=cs,cn=cn,zs=zs,zn=zn,chin=chin,pn=pn,chis=chis,ps=ps)
np.savez('/mnt/XVAL/avail/pnas_halves.npz',names=names,b1s=b1s,b1n=b1n,b2s=b2s,b2n=b2n,nb1=nb1,nb2=nb2,sdS=sdS,sdN=sdN,ok=ok)
from sklearn.linear_model import Ridge
mm=ok&(nb1>50)&(nb2>50); S1,S2_,N1,N2=b1s[mm]/sdS,b2s[mm]/sdS,b1n[mm]/sdN,b2n[mm]/sdN
def rep(a,b): return float((a*b).sum())
tot=rep(N1,N2); print(f'\nCROSS-WELL reproducible neighbour energy (z units, {mm.sum()} genes): {tot:.1f}; per-gene noise energy scale sqrt(var)~{np.sqrt((N1**2).sum()*(N2**2).sum()):.0f}')
# predict well-1 neighbour from well-2 self (and vice versa), then residual cross-product
P1=Ridge(alpha=3).fit(S2_,N2).predict(S2_); P2=Ridge(alpha=3).fit(S1,N1).predict(S1)
from sklearn.model_selection import KFold
def cf(S,N,S_other):
    out=np.zeros_like(N)
    for tr,te in KFold(5,shuffle=True,random_state=0).split(S): out[te]=Ridge(alpha=3).fit(S_other[tr],N[tr]).predict(S_other[te])
    return out
R1=N1-cf(S2_,N1,S2_); R2=N2-cf(S1,N2,S1)
res_e=rep(R1,R2); print(f'  residual after predicting neighbour from the OTHER well\'s own-cell contrast: {res_e:.1f}  -> new fraction {res_e/tot:.2f}')
print(f'  reproducibility (cross-well correlation) of neighbour contrast, all features pooled: {np.corrcoef(N1.ravel(),N2.ravel())[0,1]:+.3f};  own-cell: {np.corrcoef(S1.ravel(),S2_.ravel())[0,1]:+.3f}')
top=np.argsort(-(N1*N2).sum(1))[:12]; print('  genes with the most reproducible neighbour signal:',[names[mm][i] for i in top])

# ---- dose-aware coupling model on this dataset (control = non-targeting senders) ----
mN=ntc[alt]; Sx=X[alt[mN]]; Yx=X[ego[mN]]; Bc=np.linalg.solve(Sx.T@Sx,Sx.T@Yx)
print(f'\nDOSE-AWARE COUPLING (PNAS S2): fitted on {mN.sum():,} NTC-donor edges; receiver-feature R2 from sender features {1-((Yx-Sx@Bc)**2).sum()/(Yx**2).sum():.4f}; diag {np.round(np.diag(Bc),3)}')
mm=ok&(nb1>50)&(nb2>50)
O1,O2=b1n[mm],b2n[mm]; Pr1,Pr2=b2s[mm]@Bc,b1s[mm]@Bc     # cross-well prediction from the other well's own-cell contrast
ratio=((O1*Pr1).sum()+(O2*Pr2).sum())/((Pr1**2).sum()+(Pr2**2).sum()); tot=(O1*O2).sum()
print(f'  {mm.sum()} genes; pooled coupling ratio {ratio:.2f}; reproducible neighbour energy {tot:.3f}')
for lam in (0,0.25,0.5,0.75,1.0): print(f'   lambda {lam:4.2f}: residual {((O1-lam*Pr1)*(O2-lam*Pr2)).sum()/tot:5.2f} of total')
from sklearn.linear_model import Ridge
def cf2(Sx_,Yx_):
    out=np.zeros_like(Yx_)
    for tr,te in KFold(5,shuffle=True,random_state=0).split(Sx_): out[te]=Ridge(alpha=3).fit(Sx_[tr],Yx_[tr]).predict(Sx_[te])
    return out
Ss1,Ss2=b1s[mm],b2s[mm]
rr1=O1-cf2(Ss2,O1) if False else None
def cfo(Sother,Yt):
    out=np.zeros_like(Yt)
    for tr,te in KFold(5,shuffle=True,random_state=0).split(Sother): out[te]=Ridge(alpha=3).fit(Sother[tr],Yt[tr]).predict(Sother[te])
    return out
rd=((O1-cfo(Ss2,O1))*(O2-cfo(Ss1,O2))).sum()/tot; print(f'  fitted ridge predictor: residual {rd:.2f} of total')
