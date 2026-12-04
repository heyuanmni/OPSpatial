"""Genes whose spatial z exceeds their autonomous z (ratio > 1, own-cell z > 3), significant against controls, and reproducible in disjoint halves.
Reproducible = spatial z > 2 in EACH half separately AND cosine between the two halves' whitened neighbour vectors > 0.3."""
import numpy as np
from scipy import stats, special
def zeq(D2,df):
    D2=np.asarray(D2,float); lp=stats.chi2.logsf(D2,df); z=-special.ndtri_exp(np.minimum(lp,-1e-300)); wh=((D2/df)**(1/3)-(1-2/(9*df)))/np.sqrt(2/(9*df)); return np.where(np.isfinite(z)&np.isfinite(lp),z,wh)
def white(C,null_rows,df=None):
    mu=C[null_rows].mean(0); w,V=np.linalg.eigh(np.cov(C[null_rows].T)); T=V/np.sqrt(np.maximum(w,1e-18)); return (C-mu)@T
def cosr(A,B): return (A*B).sum(1)/np.maximum(np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=1),1e-12)
out={}
# ---------- PERISCOPE (halves = plate halves)
VN='/mnt/PERISCOPE/vnext'; Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); g=Z['genes'].astype(str); orm=Z['orm'].astype(bool); ntc=np.char.startswith(np.char.lower(g),'nontarget')
def H(k,nk,h): return Z[k+str(h)].astype(np.float64),Z[nk+str(h)].astype(np.float64)
nS=[Z['nsg0'].astype(float),Z['nsg1'].astype(float)]; nB=[Z['nbg0'].astype(float),Z['nbg1'].astype(float)]
S=[Z['sg0'].astype(float),Z['sg1'].astype(float)]; B=[Z['bg0'].astype(float),Z['bg1'].astype(float)]
ok=(nS[0]>0)&(nS[1]>0)&(nB[0]>0)&(nB[1]>0)&~ntc
big=(nS[0]+nS[1])>5*np.median((nS[0]+nS[1])[orm&ok]); namec=np.array([x.lower() in ('negctrl','ctrl') for x in g]); ctl=big|namec
orr=orm&ok
Wn=[white(B[h]*np.sqrt(nB[h])[:,None],orr) for h in (0,1)]; Ws=[white(S[h]*np.sqrt(nS[h])[:,None],orr) for h in (0,1)]
zn_h=[zeq((Wn[h]**2).sum(1),40) for h in (0,1)]; zs_h=[zeq((Ws[h]**2).sum(1),40) for h in (0,1)]
# pooled
n_s=nS[0]+nS[1]; n_b=nB[0]+nB[1]; Sp=(S[0]*nS[0][:,None]+S[1]*nS[1][:,None])/np.maximum(n_s,1)[:,None]; Bp=(B[0]*nB[0][:,None]+B[1]*nB[1][:,None])/np.maximum(n_b,1)[:,None]
Wsp=white(Sp*np.sqrt(n_s)[:,None],orr); Wnp=white(Bp*np.sqrt(n_b)[:,None],orr); zs=zeq((Wsp**2).sum(1),40); zn=zeq((Wnp**2).sum(1),40)
cos_n=cosr(Wn[0],Wn[1]); cosnull=cos_n[orr]
print('PERISCOPE OR-control half-vs-half cosine of neighbour vectors: median %.2f, 95%% %.2f, 99%% %.2f'%(np.median(cosnull),np.quantile(cosnull,.95),np.quantile(cosnull,.99)))
t=max(3.0,float(np.quantile([zeq((white(Bp*np.sqrt(n_b)[:,None],np.setdiff1d(np.where(orr)[0],[i]))[i]**2).sum(),40) for i in np.where(orr)[0][:60]],.99))) if False else 3.12
cand=ok&~orm&~ctl&(zs>3)&(zn>t)&(zn/zs>1)&(zn_h[0]>2)&(zn_h[1]>2)&(cos_n>0.3)
print(f'PERISCOPE: own z>3 & spatial z>{t} & ratio>1: {int((ok&~orm&~ctl&(zs>3)&(zn>t)&(zn/zs>1)).sum())}; also reproducible in both halves: {int(cand.sum())}')
idx=np.where(cand)[0]; idx=idx[np.argsort(-zn[idx])]
for i in idx[:12]: print(f'   {g[i]:10s} spatial z {zn[i]:5.1f} own z {zs[i]:5.1f} ratio {zn[i]/zs[i]:.2f} half z {zn_h[0][i]:.1f}/{zn_h[1][i]:.1f} cos {cos_n[i]:.2f}  own cells {int(n_s[i])}')
out['PERISCOPE']=[(g[i],zn[i],zs[i]) for i in idx[:12]]
# ---------- PNAS (halves = wells B1/B2)
R=np.load('/mnt/XVAL/avail/pnas_result.npz',allow_pickle=True); N=np.load('/mnt/XVAL/avail/pnas_null.npz'); Hh=np.load('/mnt/XVAL/avail/pnas_halves.npz',allow_pickle=True)
nm=R['names'].astype(str); cs,cn=R['cs'],R['cn']; b1s,b2s,b1n,b2n=Hh['b1s'],Hh['b2s'],Hh['b1n'],Hh['b2n']; nb1,nb2=Hh['nb1'],Hh['nb2']
def whiten(C,P): mu=P.mean(0); w,V=np.linalg.eigh(np.cov(P.T)); T=V/np.sqrt(w); return (C-mu)@T
zs1=zeq((whiten(cs,N['PS'])**2).sum(1),7); zn1=zeq((whiten(cn,N['PN'])**2).sum(1),7)
# half vectors: whiten with the pooled null covariance (variance of a half-data contrast ~ 2x pooled): scale by 1/sqrt(2)
W1=whiten(b1n,N['PN'])/np.sqrt(2); W2=whiten(b2n,N['PN'])/np.sqrt(2); zh1=zeq((W1**2).sum(1),7); zh2=zeq((W2**2).sum(1),7); cosp=cosr(W1,W2)
ok1=Hh['ok']&(nm!='nontargeting')&np.isfinite(zn1)&np.isfinite(zs1)&(nb1>50)&(nb2>50)
t1=3.94; base=ok1&(zs1>3)&(zn1>t1)&(zn1/zs1>1); cand1=base&(zh1>2)&(zh2>2)&(cosp>0.3)
print(f'\nPNAS: own z>3 & spatial z>{t1} & ratio>1 (wells with >50 obs each): {int(base.sum())}; also reproducible in both wells: {int(cand1.sum())}')
i1=np.where(cand1)[0]; i1=i1[np.argsort(-zn1[i1])]
for i in i1[:12]: print(f'   {nm[i]:10s} spatial z {zn1[i]:5.1f} own z {zs1[i]:5.1f} ratio {zn1[i]/zs1[i]:.2f} well z {zh1[i]:.1f}/{zh2[i]:.1f} cos {cosp[i]:.2f}')
out['PNAS']=[(nm[i],zn1[i],zs1[i]) for i in i1[:12]]
import pickle; pickle.dump(out,open('/mnt/XVAL/candidates.pkl','wb'))
