import numpy as np, umap, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import norm
R=np.load('/mnt/XVAL/avail/pnas_result.npz',allow_pickle=True); H=np.load('/mnt/XVAL/avail/pnas_halves.npz',allow_pickle=True)
names=R['names'].astype(str); zs,zn=R['zs'],R['zn']; cs,cn=R['cs'],R['cn']; ok=H['ok']&np.isfinite(zs).all(1)&np.isfinite(zn).all(1)
sdS,sdN=H['sdS'],H['sdN']; b1s,b2s,b1n,b2n=H['b1s'],H['b2s'],H['b1n'],H['b2n']
FE=['SeV','IRF3 cell','IRF3 nuc','DAPI–IRF3 corr','cell area','DAPI','RIG-I']; COL=['#8B6BB7','#2F6FD0','#1f9bd1','#3FA06B','#8494A8','#E8A33D','#D94F3D']
KEY=['MAVS','DDX58','IRF3','RELA']
idx=np.where(ok)[0]; print(len(idx),'genes')
def emb(Z):
    mag=np.linalg.norm(Z,axis=1); V=Z/np.maximum(mag[:,None],1e-12)*(mag/np.median(mag))[:,None]**0.5
    return umap.UMAP(n_components=2,n_neighbors=12,min_dist=0.2,random_state=0).fit_transform(V)
fig,AX=plt.subplots(2,2,figsize=(14,12.5),facecolor='white'); fig.suptitle('PNAS 2023 antiviral screen (343 genes): colour = feature with the largest shift; volcano = IRF3 nuclear translocation',fontsize=13,color='#5A6B80',y=.995); plt.rcParams.update({'font.size':12})
for c,(Z,nm) in enumerate(((zs,'Autonomous'),(zn,'Neighbour'))):
    Y=emb(Z[idx]); dom=np.argmax(abs(Z[idx]),1); ax=AX[0,c]
    for k in range(7): s=dom==k; ax.scatter(Y[s,0],Y[s,1],s=26,color=COL[k],alpha=.8,linewidths=0,label=f'{FE[k]} ({int(s.sum())})')
    for g in KEY:
        j=np.where(names[idx]==g)[0]
        if len(j): ax.scatter(Y[j,0],Y[j,1],s=130,facecolors='none',edgecolors='#10203A',linewidths=1.6); ax.annotate(g,(Y[j[0],0],Y[j[0],1]),xytext=(6,6),textcoords='offset points',fontsize=11,weight='bold',color='#10203A')
    ax.set_title(f'{nm} effect: UMAP of {len(idx)} genes',fontsize=14,weight='bold'); ax.set_xticks([]); ax.set_yticks([]); ax.legend(frameon=False,fontsize=9,loc='best',markerscale=1.4)
# volcanoes on the screen's primary readout: IRF3 nuclear translocation (irf3_nuclear_median), per-gene contrast in null-SD units
f=2
for c,(Z,B1,B2,sd,nm) in enumerate(((zs,b1s,b2s,sdS,'Autonomous'),(zn,b1n,b2n,sdN,'Neighbour'))):
    ax=AX[1,c]; z=Z[idx,f]; p=2*norm.sf(abs(z)); y=abs(z); x=cs[idx,f] if c==0 else cn[idx,f]
    full_idx=idx
    s1=np.sign(B1[full_idx-0] if False else 0)
    rep=np.zeros(len(idx),bool)
    # reproducible: same sign in both wells (well-level contrasts are indexed on the 'mm' subset in the saved file; recompute mask by gene name)
    ax.scatter(x,y,s=22,color='#C9D0D9',linewidths=0)
    hit=abs(z)>3; ax.scatter(x[hit],y[hit],s=28,color=('#2F6FD0' if c==0 else '#D9703D'),linewidths=0,alpha=.85,label=f'|z|>3 ({int(hit.sum())})')
    for g in KEY:
        j=np.where(names[idx]==g)[0]
        if len(j): ax.scatter(x[j],y[j],s=110,facecolors='none',edgecolors='#10203A',linewidths=1.5); ax.annotate(g,(x[j[0]],y[j[0]]),xytext=(6,4),textcoords='offset points',fontsize=11,weight='bold')
    top=np.argsort(-y)[:6]
    for j in top:
        if names[idx][j] not in KEY: ax.annotate(names[idx][j],(x[j],y[j]),xytext=(5,2),textcoords='offset points',fontsize=9,color='#5A6B80')
    ax.axhline(3,color='#8494A8',lw=.8,ls='--'); ax.axvline(0,color='#8494A8',lw=.8)
    ax.set_xlabel(f'{nm.lower()} contrast in IRF3 nuclear intensity (feature SD units, vs non-targeting)'); ax.set_ylabel('|z| against non-targeting pseudo-gene null'); ax.set_title(f'{nm} volcano · IRF3 nuclear translocation',fontsize=13,weight='bold'); ax.legend(frameon=False,fontsize=10,loc='upper right')
plt.tight_layout(); plt.savefig('/home/unix/hni/OPSpatial/docs/figures/pnas_umap_volcano.png',dpi=150,facecolor='white'); print('wrote')
for c,(Z,nm) in enumerate(((zs,'autonomous'),(zn,'neighbour'))):
    z=Z[idx,2]; print(nm,'IRF3-nuclear |z|>3:',int((abs(z)>3).sum()),'; up',int((z>3).sum()),'down',int((z<-3).sum()),'; max |z|',round(float(abs(z).max()),1))
