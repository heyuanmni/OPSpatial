"""Spatial z over autonomous z, one z per gene over ALL features, PNAS S2 and PERISCOPE HeLa.
z = normal-equivalent of the chi-square tail of the PCA-whitened distance from the null (so a null gene is N(0,1) and the two axes share a scale).
PNAS null: 3,000 pseudo-genes of 6 random non-targeting guides. PERISCOPE null: the 382 OR cutting controls, contrasts scaled by sqrt(support)."""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats, special
def zeq(D2,df):                        # normal-equivalent z of a chi-square tail; Wilson-Hilferty where the tail underflows
    D2=np.asarray(D2,float); lp=stats.chi2.logsf(D2,df); z=-special.ndtri_exp(np.minimum(lp,-1e-300))
    wh=((D2/df)**(1/3)-(1-2/(9*df)))/np.sqrt(2/(9*df)); return np.where(np.isfinite(z)&np.isfinite(lp),z,wh)
def whiten(C,P):
    mu=P.mean(0); w,V=np.linalg.eigh(np.cov(P.T)); T=V/np.sqrt(np.maximum(w,1e-18)); return (C-mu)@T,(P-mu)@T
# ---- PNAS
R=np.load('/mnt/XVAL/avail/pnas_result.npz',allow_pickle=True); N=np.load('/mnt/XVAL/avail/pnas_null.npz'); H=np.load('/mnt/XVAL/avail/pnas_halves.npz',allow_pickle=True)
nm1=R['names'].astype(str); cs,cn=R['cs'],R['cn']; ok1=H['ok']&np.isfinite(cs).all(1)&np.isfinite(cn).all(1)
Zs,Ps=whiten(cs,N['PS']); Zn,Pn=whiten(cn,N['PN']); df1=7
zs1,zn1=zeq((Zs**2).sum(1),df1),zeq((Zn**2).sum(1),df1); null_zn=zeq((Pn**2).sum(1),df1); null_zs=zeq((Ps**2).sum(1),df1)
print('PNAS null calibration (pseudo-genes): own median z %.2f, 99.9%% %.2f | nbr median z %.2f, 99.9%% %.2f ; lambda nbr %.2f'%(np.median(null_zs),np.quantile(null_zs,.999),np.median(null_zn),np.quantile(null_zn,.999),np.median(null_zn**2)/0.45493642311957305))
# ---- PERISCOPE
VN='/mnt/PERISCOPE/vnext'; Zp=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); g2=Zp['genes'].astype(str); orm=Zp['orm'].astype(bool); ntc=np.char.startswith(np.char.lower(g2),'nontarget')
def pool(k,nk):
    a0,a1=Zp[k+'0'].astype(np.float64),Zp[k+'1'].astype(np.float64); n0,n1=Zp[nk+'0'].astype(np.float64),Zp[nk+'1'].astype(np.float64); n=n0+n1
    return (a0*n0[:,None]+a1*n1[:,None])/np.maximum(n,1)[:,None],n
S,nS=pool('sg','nsg'); B,nB=pool('bg','nbg'); ok2=(nS>0)&(nB>0)&~ntc
Cs=S*np.sqrt(nS)[:,None]; Cb=B*np.sqrt(nB)[:,None]; df2=Cs.shape[1]
def score(C):
    null=C[orm&ok2]; mu=null.mean(0); w,V=np.linalg.eigh(np.cov(null.T)); T=V/np.sqrt(np.maximum(w,1e-18)); Zc=(C-mu)@T; D2=(Zc**2).sum(1); z=zeq(D2,df2)
    # leave-one-out calibration of the OR controls: whiten with the other OR genes
    o=np.where(orm&ok2)[0]; zl=[]
    for i in o:
        nn=np.delete(o,np.where(o==i)[0]); m2=C[nn].mean(0); w2,V2=np.linalg.eigh(np.cov(C[nn].T)); T2=V2/np.sqrt(np.maximum(w2,1e-18)); zl.append(zeq((((C[i]-m2)@T2)**2).sum(),df2))
    return z,np.array(zl)
zs2,cal_s=score(Cs); zn2,cal_n=score(Cb)
print('PERISCOPE OR-control leave-one-out calibration: own median z %.2f (lambda %.2f) | nbr median z %.2f (lambda %.2f); 382 controls, df %d'%(np.median(cal_s),np.median(cal_s**2)/0.45493642311957305,np.median(cal_n),np.median(cal_n**2)/0.45493642311957305,df2))
big=nS>5*np.median(nS[orm&ok2]); namec=np.array([g.lower() in ('negctrl','ctrl') for g in g2]); ctl_like=big|namec
print('PERISCOPE excluded as probable non-cutting control groups (own cells > 5x the OR median, or named negCtrl/CTRL):',int((ctl_like&ok2&~orm).sum()),[ (g2[i],int(nS[i])) for i in np.where(ctl_like&ok2&~orm)[0]][:20])
idx2=np.where(ok2&~orm&~ctl_like&(zs2>3))[0]
# ---- plot
fig,AX=plt.subplots(1,2,figsize=(15,6.6),facecolor='white'); KEY=['MAVS','DDX58','IRF3','RELA']
def panel(ax,x,y,names,title,thr,col):
    hit=y>thr; ax.scatter(x[~hit],y[~hit],s=6 if len(x)>1000 else 18,color='#C9D0D9',linewidths=0); ax.scatter(x[hit],y[hit],s=10 if len(x)>1000 else 28,color=col,linewidths=0,alpha=.8,label=f'spatial z > {thr:.1f}: {int(hit.sum()):,} of {len(x):,} genes')
    for g in KEY:
        j=np.where(names==g)[0]
        if len(j): ax.scatter(x[j],y[j],s=110,facecolors='none',edgecolors='#10203A',linewidths=1.5); ax.annotate(g,(x[j[0]],y[j[0]]),xytext=(6,4),textcoords='offset points',fontsize=10,weight='bold')
    for j in np.argsort(-y)[:6]:
        if names[j] not in KEY: ax.annotate(names[j],(x[j],y[j]),xytext=(5,2),textcoords='offset points',fontsize=8.5,color='#5A6B80')
    ax.axhline(thr,color='#8494A8',lw=.8,ls='--'); ax.axvline(1,color='#8494A8',lw=.8,ls=':'); ax.set_xscale('log'); ax.set_xlabel('spatial z / autonomous z  (log scale; 1 = neighbour as strong as the sender itself)'); ax.set_ylabel('spatial z'); ax.set_title(title,fontsize=13,weight='bold'); ax.legend(frameon=False,loc='upper left',fontsize=9.5)
i1=np.where(ok1&(nm1!='nontargeting')&(zs1>3))[0]; t1=max(3.0,float(np.quantile(null_zn,.999))); x1=zn1[i1]/zs1[i1]; panel(AX[0],x1,zn1[i1],nm1[i1],f'PNAS 2023 antiviral screen ({len(i1)} genes with own-cell z > 3; 7 features)',t1,'#D9703D')
t2=max(3.0,float(np.quantile(cal_n,.99))); x2=zn2[idx2]/zs2[idx2]; panel(AX[1],x2,zn2[idx2],g2[idx2],f'PERISCOPE HeLa ({len(idx2):,} genes with own-cell z > 3; 40 PCs)',t2,'#2F6FD0')
print('thresholds: PNAS %.2f (99.9%% of NTC pseudo-genes), PERISCOPE %.2f (99%% of 382 OR controls)'%(t1,t2))
fig.suptitle('Spatial z over autonomous z, one z per gene over all features; genes with own-cell z > 3 only (ratio undefined otherwise)',fontsize=13,weight='bold',color='#10203A',y=.995)
plt.tight_layout(rect=[0,0,1,.96]); plt.savefig('/home/unix/hni/OPSpatial/docs/figures/volcano_both_screens.png',dpi=150,facecolor='white')
for nm,x,y,z_a,t in (('PNAS',x1,zn1[i1],zs1[i1],t1),('PERISCOPE',x2,zn2[idx2],zs2[idx2],t2)):
    h=y>t; print(f'{nm}: genes {len(y):,}; spatial z>{t:.2f}: {int(h.sum()):,} ({100*h.mean():.1f}%); median own z among all {np.median(z_a):.1f}; median ratio among spatial hits {np.median(x[h]):.2f}; hits with ratio>1: {int((x[h]>1).sum())}; max spatial z {y.max():.1f}')

