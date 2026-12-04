import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=np.load('/mnt/XVAL/avail/pnas_result.npz',allow_pickle=True); N=np.load('/mnt/XVAL/avail/pnas_null.npz'); H=np.load('/mnt/XVAL/avail/pnas_halves.npz',allow_pickle=True)
names=R['names'].astype(str); cs,cn=R['cs'],R['cn']; ok=H['ok']&np.isfinite(cs).all(1)&np.isfinite(cn).all(1); idx=np.where(ok)[0]
def whiten(C,P):
    mu=P.mean(0); w,V=np.linalg.eigh(np.cov(P.T)); T=V/np.sqrt(w)           # PCA of the null, each PC scaled to unit null SD
    return (C-mu)@T,(P-mu)@T,w
Zs,Ps,ws=whiten(cs,N['PS']); Zn,Pn,wn=whiten(cn,N['PN'])
Ds,Dn=np.linalg.norm(Zs,axis=1),np.linalg.norm(Zn,axis=1); nulls,nulln=np.linalg.norm(Ps,axis=1),np.linalg.norm(Pn,axis=1)
print('null PC variances (own):',np.round(ws,5)); print('null PC variances (nbr):',np.round(wn,5))
print('null Mahalanobis z (pseudo-genes): own median %.2f 99.9%% %.2f | nbr median %.2f 99.9%% %.2f'%(np.median(nulls),np.quantile(nulls,.999),np.median(nulln),np.quantile(nulln,.999)))
thr=np.quantile(nulln,.999); KEY=['MAVS','DDX58','IRF3','RELA']
x=Dn[idx]/Ds[idx]; y=Dn[idx]; n=names[idx]; hit=y>thr
fig,ax=plt.subplots(figsize=(8.5,6.8),facecolor='white'); inx=x<=2.5
ax.scatter(x[inx&~hit],y[inx&~hit],s=18,color='#C9D0D9',linewidths=0); ax.scatter(x[inx&hit],y[inx&hit],s=30,color='#D9703D',linewidths=0,alpha=.9,label=f'spatial z above the 99.9% null ({int(hit.sum())} genes)')
for g in KEY:
    j=np.where(n==g)[0]
    if len(j) and inx[j[0]]: ax.scatter(x[j],y[j],s=120,facecolors='none',edgecolors='#10203A',linewidths=1.5); ax.annotate(g,(x[j[0]],y[j[0]]),xytext=(6,4),textcoords='offset points',fontsize=11,weight='bold')
for j in np.argsort(-y)[:8]:
    if n[j] not in KEY and inx[j]: ax.annotate(n[j],(x[j],y[j]),xytext=(5,2),textcoords='offset points',fontsize=9,color='#5A6B80')
ax.axhline(thr,color='#8494A8',lw=.8,ls='--'); ax.set_xlim(0,2.5); ax.set_xlabel('spatial z / autonomous z   (z = distance from non-targeting in null-SD units, all 7 features, PCA-whitened)'); ax.set_ylabel('spatial z (all features)')
ax.set_title('PNAS 2023 antiviral screen: spatial z over autonomous z',fontsize=13,weight='bold'); ax.legend(frameon=False,loc='upper right',fontsize=10)
plt.tight_layout(); plt.savefig('/home/unix/hni/OPSpatial/docs/figures/pnas_volcano_pca.png',dpi=150,facecolor='white')
print('genes',len(idx),'| spatial hits',int(hit.sum()),'| median ratio among hits %.2f'%np.median(x[hit]),'| hits with ratio>1: %d'%int((x[hit]>1).sum()),'| off-axis (ratio>2.5):',int((x>2.5).sum()))
for g in KEY:
    j=np.where(n==g)[0][0]; print(f'  {g:6s} own z {Ds[idx][j]:7.1f}  spatial z {Dn[idx][j]:5.1f}  ratio {x[j]:.3f}')
print('top spatial z:',[(n[j],round(y[j],1),round(x[j],2)) for j in np.argsort(-y)[:8]])
