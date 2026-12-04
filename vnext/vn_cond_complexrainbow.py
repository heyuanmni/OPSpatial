"""CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels.
Neighbour panel keeps all scored genes, autonomous panel the SNR>=2 genes (as in maps_final_M1n_umap_a0.5_allgenes)."""
import sys, time, collections, textwrap
import numpy as np, umap
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
VN='/mnt/SPATIAL/vnext'; FIG='/home/unix/hni/OPSpatial/docs/figures'
ALPHA=0.5; SNRMIN=2.0; NPERM=400; JACC=0.5; K=int(sys.argv[1]) if len(sys.argv)>1 else 16
CX=collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',encoding='utf-8',errors='replace') as fh:
    h=fh.readline().rstrip('\n').split('\t'); ci=[i for i,x in enumerate(h) if 'Gene name' in x][0]; ni=[i for i,x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f=ln.rstrip('\n').split('\t')
        if len(f)>max(ci,ni):
            for x in f[ci].replace(' ','').split(';'):
                if x: CX[f[ni]].add(x)
plt.rcParams.update({'font.size':12})
fig,AX=plt.subplots(1,2,figsize=(19,10.2),facecolor='white')
for ax,(W,nice) in zip(AX,(('d_self','Autonomous effect'),('d_nbr','Neighbour effect'))):
    z=np.load(f'{VN}/cond_interpret_M1n_{W}.npz',allow_pickle=True)
    genes=z['genes'].astype(str); SIG=z['signal'].astype(np.float64); NOI=z['noise'].astype(np.float64); m=z['m']
    snr=(SIG**2).sum(1)/np.maximum((NOI**2).sum(1),1e-12)
    idx=np.where(m & ((snr>=SNRMIN) if W=='d_self' else True))[0]
    g=genes[idx]; X=SIG[idx]; n=len(idx); mag=np.linalg.norm(X,axis=1)
    V=X/np.maximum(mag[:,None],1e-12)*(mag/np.median(mag))[:,None]**ALPHA
    Y=umap.UMAP(n_components=2,n_neighbors=15,min_dist=0.1,random_state=0).fit_transform(V)
    gi={x:i for i,x in enumerate(g)}; gs=set(g); D=squareform(pdist(Y)); rng=np.random.default_rng(1); rows=[]
    for cname,mem in CX.items():
        mm=[gi[x] for x in mem if x in gi]
        if len(mm)<4: continue
        iu=np.triu_indices(len(mm),1); obs=D[np.ix_(mm,mm)][iu].mean()
        null=np.array([D[np.ix_(q,q)][iu].mean() for q in (rng.choice(n,len(mm),replace=False) for _ in range(NPERM))])
        rows.append(dict(name=cname,mm=mm,memset=set(mem)&gs,p=(1+(null<=obs).sum())/(NPERM+1),ratio=obs/null.mean()))
    rows.sort(key=lambda r:(r['p'],r['ratio'])); kept=[]
    for r in rows:
        if any(len(r['memset']&k['memset'])/len(r['memset']|k['memset'])>=JACC for k in kept): continue
        kept.append(r)
    top=kept[:K]; cols=plt.cm.rainbow(np.linspace(0,1,K))
    ax.scatter(Y[:,0],Y[:,1],s=9,c='#D9DEE5',linewidths=0,rasterized=True)
    taken=set()
    for r,c in zip(top,cols):
        mm=[i for i in r['mm'] if i not in taken]; taken|=set(mm)
        ax.scatter(Y[mm,0],Y[mm,1],s=46,color=c,edgecolors='white',linewidths=.8,zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#C9D0D9')
    ax.set_title(f'{nice}  ·  {n:,} genes',fontsize=16,fontweight='bold',color='#10203A',pad=10)
    lab=[f'{textwrap.shorten(r["name"],38,placeholder="…")}  ({len(r["mm"])})' for r in top]
    ax.legend(handles=[plt.Line2D([],[],marker='o',ls='',ms=9,mfc=c,mec='white') for c in cols],labels=lab,loc='upper center',
              bbox_to_anchor=(.5,-.015),ncol=2,frameon=False,fontsize=10.5,handletextpad=.2,columnspacing=1.2,labelspacing=.35)
    print(W,n,'distinct',len(kept),'tight p<=.05',sum(1 for r in kept if r['p']<=.05),[ (r['name'][:25],round(r['ratio'],2)) for r in top[:5]],flush=True)
fig.suptitle(f'Protein complexes on the UMAP (α = {ALPHA}): the {K} tightest distinct CORUM complexes coloured, all other genes grey',fontsize=17,fontweight='bold',color='#10203A',y=.985)
plt.tight_layout(rect=[0,0,1,.95]); plt.savefig(f'{FIG}/complex_rainbow_umap_a0.5.png',dpi=150,facecolor='white'); print('wrote')
