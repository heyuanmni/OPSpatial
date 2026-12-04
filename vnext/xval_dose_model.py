"""Dose-aware coupling model.  Learn, from CONTROL senders only (OR cutting controls + non-targeting), how a receiver's 40-PC phenotype
responds to the sender cell's own measured phenotype: y_receiver = s_sender B (cell-level, natural variation, different-guide edges).
Then ask how much of each gene's neighbour contrast equals B applied to that gene's own-cell contrast (the 'shadow through ordinary
coupling' prediction), with no parameters fitted on perturbed genes.  Cross-fit over the two plate halves."""
import os, glob, re, time, numpy as np
from scipy import stats
VN=os.environ.get('XV_VN','/mnt/SPATIAL/vnext'); CACHE=f'{VN}/cond_cache_mknn4'; t0=time.time()
Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); genes=Z['genes'].astype(str); orm=Z['orm'].astype(bool); V=Z['V']; mu=Z['mu']
ntc=np.char.startswith(np.char.lower(genes),'nontarget'); ctl=orm|ntc; NPC=V.shape[1]
SS=np.zeros((NPC,NPC)); SY=np.zeros((NPC,NPC)); YY=0.0; nE=0; off=0
for f in [x for x in sorted(glob.glob(f'{CACHE}/*.npz')) if not os.path.basename(x).startswith('_')]:
    z=np.load(f); X=z['X']; own=z['own'].astype(int); tile=z['tile'].astype(int); n=len(X)
    P=(X.astype(np.float32)-mu.astype(np.float32))@V.astype(np.float32)
    nt=int(tile.max())+1; c=np.maximum(np.bincount(tile,minlength=nt),1)
    for k in range(NPC): P[:,k]-=(np.bincount(tile,weights=P[:,k],minlength=nt)/c)[tile].astype(np.float32)
    k=~z['esame']; e=z['ego'][k]; a=z['alt'][k]; m=ctl[own[a]]
    S=P[a[m]].astype(np.float64); Y=P[e[m]].astype(np.float64)
    SS+=S.T@S; SY+=S.T@Y; YY+=(Y*Y).sum(); nE+=len(S)
    print(f'{os.path.basename(f)} control-donor edges so far {nE:,} [{time.time()-t0:.0f}s]',flush=True)
B=np.linalg.solve(SS+1e-6*np.eye(NPC)*np.trace(SS)/NPC,SY)
sse=YY-np.trace(SY.T@B); print(f'\ncoupling fitted on {nE:,} control-donor edges; R2 of receiver PCs from the sender cell\'s PCs = {1-sse/YY:.5f}')
print('coupling matrix: diagonal mean %.4f, off-diagonal rms %.4f'%(np.diag(B).mean(),np.sqrt((B-np.diag(np.diag(B)))**2).mean()))
np.save('/mnt/XVAL/coupling_B'+os.environ.get('XV_TAG','')+'.npy',B)
# gene level, cross-fit across plate halves
S0,S1,B0,B1=(Z[k].astype(np.float64) for k in ('sg0','sg1','bg0','bg1'))
nb=np.minimum(Z['nbg0'],Z['nbg1']); ns=np.minimum(Z['nsg0'],Z['nsg1']); M=(nb>0)&(ns>0)&~ntc&~orm
P0=S1@B; P1=S0@B                       # prediction of half-0 neighbour contrast from half-1 own contrast, and vice versa
num=((B0*P0).sum(1)+(B1*P1).sum(1))[M]; den=((P0*P0).sum(1)+(P1*P1).sum(1))[M]
print(f'\nGENES {M.sum()}: pooled coupling ratio  <observed neighbour, B*own>/<B*own,B*own> = {num.sum()/den.sum():.2f}  (1 = ordinary physical/shadow coupling explains it; >1 = more than that)')
w=den>np.quantile(den,.5); print(f'   restricted to the strongest half of own-cell effects: {num[w].sum()/den[w].sum():.2f}')
# explained / residual energy, cross-half reproducible
RA=B0-P0; RB=B1-P1; tot=(B0*B1)[M].sum(); res=(RA*RB)[M].sum()
S_ridge=None
print(f'reproducible neighbour energy {tot:.3f}; after subtracting B*own (no fitting on perturbed genes): {res:.3f}  -> new fraction {res/tot:.2f}')
# compare with the fitted-ridge predictor used earlier
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
idx=np.where(M)[0]
def cf(Sx,Yx,Sother):
    out=np.zeros((len(idx),NPC))
    for tr,te in KFold(5,shuffle=True,random_state=0).split(idx): out[te]=Ridge(alpha=3.0).fit(Sother[idx[tr]],Yx[idx[tr]]).predict(Sother[idx[te]])
    return out
RA2=B0[idx]-cf(S1,B0,S1); RB2=B1[idx]-cf(S0,B1,S0); tot2=(B0*B1)[M].sum(); res2=(RA2*RB2).sum()
print(f'for comparison, fitted ridge predictor: residual {res2:.3f} -> new fraction {res2/tot2:.2f}')
# how well does each predictor reproduce the neighbour contrast (cross-half R2 of the gene-level vectors)
for nm,p0,p1 in (('B*own (control coupling)',P0,P1),('ridge',cf(S1,B0,S1),cf(S0,B1,S0))):
    if nm=='ridge': a0,a1=B0[idx],B1[idx]; q0,q1=p0,p1
    else: a0,a1=B0[M],B1[M]; q0,q1=p0[M],p1[M]
    r2=1-(((a0-q0)**2).sum()+((a1-q1)**2).sum())/((a0**2).sum()+(a1**2).sum()); print(f'   gene-level R2 of {nm}: {r2:.3f}')
