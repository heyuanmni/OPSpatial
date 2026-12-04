"""Power curve for the residual (neighbour beyond autonomous) test, by planted energy and gene support, for
three statistics: A raw cross-half energy (current), B noise-whitened energy, E direction cosine.
Plants a known residual r_g (same sign in both halves) in a random subset of genes in the REAL halves, so noise is real."""
import os, sys, time, numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
VN=os.environ.get('XV_VN','/mnt/SPATIAL/vnext'); TAG=os.environ.get('XV_TAG',''); NSEED=int(os.environ.get('XV_NSEED','3'))
Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); genes=Z['genes'].astype(str); orm=Z['orm'].astype(bool)
ntc=np.char.startswith(np.char.lower(genes),'nontarget')
S0,S1,B0,B1=(Z[k].astype(np.float64) for k in ('sg0','sg1','bg0','bg1'))
nb=np.minimum(Z['nbg0'],Z['nbg1']); ns=np.minimum(Z['nsg0'],Z['nsg1']); M=(nb>0)&(ns>0)&~ntc; idx=np.where(M)[0]
def crossfit(X,Y,k=5,seed=0):
    P=np.zeros((len(idx),Y.shape[1]))
    for tr,te in KFold(k,shuffle=True,random_state=seed).split(idx): P[te]=Ridge(alpha=3.0).fit(X[idx[tr]],Y[idx[tr]]).predict(X[idx[te]])
    return P
RA0=B0[idx]-crossfit(S1,B0); RB0=B1[idx]-crossfit(S0,B1)
isor=orm[idx]; sup=nb[idx].astype(float); pool_ok0=~isor
selfmag=np.linalg.norm((S0+S1)[idx]/2,axis=1)
a_=np.digitize(sup,np.quantile(sup[pool_ok0],np.linspace(.2,.8,4))); lab=a_*5+np.digitize(selfmag,np.quantile(selfmag[pool_ok0],np.linspace(.2,.8,4)))
tert=np.digitize(sup,np.quantile(sup[pool_ok0],[1/3,2/3]))
def zscores(RA,RB,pool):
    e=np.einsum('ij,ij->i',RA,RB); zz=np.full(len(idx),np.nan)
    for d in np.unique(lab):
        mem=np.where(lab==d)[0]; pl=np.where((lab==d)&pool)[0]
        if len(pl)<40: continue
        G=RA[mem]@RB[pl].T
        for r,i in enumerate(mem):
            row=G[r][pl!=i]; zz[i]=(e[i]-row.mean())/max(row.std(),1e-12)
    return zz
def whiten(RA,RB,pool):
    s2=((RA[pool]**2).mean(0)+(RB[pool]**2).mean(0))/2; w=1/np.sqrt(np.maximum(s2,1e-12)); return RA*w,RB*w,np.sqrt(s2)
def cos(RA,RB):
    return RA/np.maximum(np.linalg.norm(RA,axis=1,keepdims=True),1e-12), RB/np.maximum(np.linalg.norm(RB,axis=1,keepdims=True),1e-12)
def bh(z,cand):
    pv=stats.norm.sf(np.where(np.isfinite(z),z,-9)); c=np.where(cand)[0]; o=c[np.argsort(pv[c])]; K=len(o)
    ok=pv[o]<=0.05*np.arange(1,K+1)/K; called=np.zeros(len(z),bool)
    if ok.any(): called[o[:np.max(np.where(ok)[0])+1]]=True
    return called
ENERGY=np.array([0.05,0.1,0.2,0.4,0.8,1.6,3.2]); rng=np.random.default_rng(11)
s_pool=np.sqrt(((RA0[pool_ok0]**2).mean(0)+(RB0[pool_ok0]**2).mean(0))/2)
res={}
for DIRM in ('residual-like','isotropic'):
    for st in ('A raw','B whitened','E cosine'):
        res[(DIRM,st)]=np.zeros((len(ENERGY),3,2))     # called, total  by energy x support tertile
    fp={st:[] for st in ('A raw','B whitened','E cosine')}; orc={st:0 for st in fp}
    for seed in range(NSEED):
        pl=rng.choice(np.where(pool_ok0)[0],int(0.08*pool_ok0.sum()),replace=False); grp=np.array_split(rng.permutation(pl),len(ENERGY))
        RA,RB=RA0.copy(),RB0.copy(); en=np.zeros(len(idx)); planted=np.zeros(len(idx),bool)
        for g,E in zip(grp,ENERGY):
            v=rng.standard_normal((len(g),RA.shape[1]))
            if DIRM=='residual-like': v*=s_pool
            v*=np.sqrt(E)/np.linalg.norm(v,axis=1,keepdims=True); RA[g]+=v; RB[g]+=v; en[g]=E; planted[g]=True
        pool=pool_ok0&~planted
        for st in ('A raw','B whitened','E cosine'):
            if st=='A raw': a,b=RA,RB
            elif st=='B whitened': a,b,_=whiten(RA,RB,pool)
            else: a,b=cos(RA,RB)
            z=zscores(a,b,pool); called=bh(z,pool_ok0)
            for k,E in enumerate(ENERGY):
                for t in range(3):
                    m=(en==E)&(tert==t); res[(DIRM,st)][k,t]+=[called[m].sum(),m.sum()]
            fp[st].append(called[pool].sum()/max(called.sum(),1)); orc[st]+=int(called[isor].sum())
        print(DIRM,'seed',seed,'done',flush=True)
    print(f'\n== planted direction: {DIRM}   (power = fraction of planted genes called at 5% FDR; columns = support tertile low/mid/high)')
    print(f'{"energy":>8}'+''.join(f'{st:>34}' for st in ('A raw','B whitened','E cosine')))
    for k,E in enumerate(ENERGY):
        row=f'{E:>8.2f}'
        for st in ('A raw','B whitened','E cosine'):
            r=res[(DIRM,st)][k]; row+='   '+'  '.join(f'{r[t,0]/max(r[t,1],1):5.2f}' for t in range(3))+' '*16
        print(row)
    print('   false-call fraction among calls / OR controls called:',{st:(round(float(np.mean(fp[st])),3),orc[st]) for st in fp})
print('\nmedian null noise scale (sd of e) by support tertile, A raw:')
z=0
for t in range(3):
    m=(tert==t)&pool_ok0; e=np.einsum('ij,ij->i',RA0[m],RB0[m]); print('  tertile',t,'median support',int(np.median(sup[m])),'sd e %.3f'%e.std())
