import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R=np.load('/mnt/XVAL/avail/pnas_result.npz',allow_pickle=True); H=np.load('/mnt/XVAL/avail/pnas_halves.npz',allow_pickle=True)
names=R['names'].astype(str); zs,zn=R['zs'],R['zn']; ok=H['ok']&np.isfinite(zs).all(1)&np.isfinite(zn).all(1); idx=np.where(ok)[0]
KEY=['MAVS','DDX58','IRF3','RELA']
FE=['SeV','IRF3 (cell)','IRF3 nuclear','DAPI–IRF3 correlation','cell area','DAPI','RIG-I']
fig,AX=plt.subplots(1,2,figsize=(14,6.6),facecolor='white')
for ax,f in zip(AX,(2,6)):
    a=zs[idx,f]; s=zn[idx,f]; x=s/a; n=names[idx]
    inx=abs(x)<=2.5; hit=abs(s)>3
    ax.scatter(x[inx&~hit],s[inx&~hit],s=18,color='#C9D0D9',linewidths=0)
    ax.scatter(x[inx&hit],s[inx&hit],s=30,color='#D9703D',linewidths=0,alpha=.9,label=f'|spatial z| > 3  ({int(hit.sum())} genes)')
    for g in KEY:
        j=np.where(n==g)[0]
        if len(j) and inx[j[0]]: ax.scatter(x[j],s[j],s=120,facecolors='none',edgecolors='#10203A',linewidths=1.5); ax.annotate(g,(x[j[0]],s[j[0]]),xytext=(6,4),textcoords='offset points',fontsize=11,weight='bold')
    top=np.argsort(-abs(s))[:7]
    for j in top:
        if n[j] not in KEY and inx[j]: ax.annotate(n[j],(x[j],s[j]),xytext=(5,2),textcoords='offset points',fontsize=9,color='#5A6B80')
    ax.axhline(3,color='#8494A8',lw=.8,ls='--'); ax.axhline(-3,color='#8494A8',lw=.8,ls='--'); ax.axvline(0,color='#8494A8',lw=.8); ax.set_xlim(-2.5,2.5)
    ax.set_xlabel('spatial z / autonomous z'); ax.set_ylabel('spatial z'); ax.set_title(f'{FE[f]}',fontsize=14,weight='bold'); ax.legend(frameon=False,loc='upper left',fontsize=10)
    print(FE[f],': genes',len(idx),'| x within ±2.5:',int(inx.sum()),'| |spatial z|>3:',int(hit.sum()),'; of those, |ratio|<=2.5:',int((hit&inx).sum()),'; median |ratio| among hits %.2f'%np.median(abs(x[hit])))
fig.suptitle('PNAS 2023 antiviral screen: spatial effect against spatial/autonomous ratio',fontsize=14,weight='bold',color='#10203A',y=.99)
plt.tight_layout(rect=[0,0,1,.96]); plt.savefig('/home/unix/hni/OPSpatial/docs/figures/pnas_volcano_ratio.png',dpi=150,facecolor='white')
