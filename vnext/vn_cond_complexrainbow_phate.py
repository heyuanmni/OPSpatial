"""CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels.
Neighbour panel keeps all scored genes, autonomous panel the SNR>=2 genes (as in maps_final_M1n_umap_a0.5_allgenes)."""
import sys, time, collections, textwrap
import numpy as np, phate
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
VN='/mnt/SPATIAL/vnext'; FIG='/home/unix/hni/OPSpatial/docs/figures'
ALPHA=1.0; SNRMIN=2.0; NPERM=400; JACC=0.5; K=int(sys.argv[1]) if len(sys.argv)>1 else 16
CX=collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',encoding='utf-8',errors='replace') as fh:
    h=fh.readline().rstrip('\n').split('\t'); ci=[i for i,x in enumerate(h) if 'Gene name' in x][0]; ni=[i for i,x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f=ln.rstrip('\n').split('\t')
        if len(f)>max(ci,ni):
            for x in f[ci].replace(' ','').split(';'):
                if x: CX[f[ni]].add(x)
plt.rcParams.update({'font.size':12})
EMB={}
for W in ('d_self','d_nbr'):
    z=np.load(f'{VN}/cond_interpret_M1n_{W}.npz',allow_pickle=True)
    genes=z['genes'].astype(str); SIG=z['signal'].astype(np.float64); m=z['m']
    idx=np.where(m)[0]; g=genes[idx]; X=SIG[idx]; mag=np.linalg.norm(X,axis=1)
    V=X/np.maximum(mag[:,None],1e-12)*(mag/np.median(mag))[:,None]**ALPHA
    EMB[W]=(g,phate.PHATE(n_components=2,knn=8,decay=20,n_jobs=8,random_state=0,verbose=0).fit_transform(V))
def tight(W):
    g,Y=EMB[W]; n=len(g); gi={x:i for i,x in enumerate(g)}; gs=set(g); D=squareform(pdist(Y)); rng=np.random.default_rng(1); rows=[]
    for cname,mem in CX.items():
        mm=[gi[x] for x in mem if x in gi]
        if len(mm)<4: continue
        iu=np.triu_indices(len(mm),1); obs=D[np.ix_(mm,mm)][iu].mean()
        null=np.array([D[np.ix_(q,q)][iu].mean() for q in (rng.choice(n,len(mm),replace=False) for _ in range(NPERM))])
        rows.append(dict(name=cname,mem=mem,memset=set(mem)&gs,p=(1+(null<=obs).sum())/(NPERM+1),ratio=obs/null.mean(),n=len(mm)))
    return rows
RS=tight('d_self'); RN={r['name']:r for r in tight('d_nbr')}
RS.sort(key=lambda r:(r['p'],r['ratio'])); kept=[]
for r in RS:
    if any(len(r['memset']&k['memset'])/len(r['memset']|k['memset'])>=JACC for k in kept): continue
    kept.append(r)
top=kept[:K]; cols=plt.cm.rainbow(np.linspace(0,1,K))
fig,AX=plt.subplots(1,2,figsize=(19,11),facecolor='white')
for ax,(W,nice) in zip(AX,(('d_self','Autonomous effect'),('d_nbr','Neighbour effect'))):
    g,Y=EMB[W]; gi={x:i for i,x in enumerate(g)}
    ax.scatter(Y[:,0],Y[:,1],s=9,c='#D9DEE5',linewidths=0,rasterized=True); taken=set()
    for r,c in zip(top,cols):
        mm=[gi[x] for x in r['mem'] if x in gi and gi[x] not in taken]; taken|=set(mm)
        ax.scatter(Y[mm,0],Y[mm,1],s=46,color=c,edgecolors='white',linewidths=.8,zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_color('#C9D0D9')
    ax.set_title(f'{nice}  ·  {len(g):,} genes',fontsize=16,fontweight='bold',color='#10203A',pad=10)
lab=[]
for r in top:
    rn=RN.get(r['name']); lab.append(f'{textwrap.shorten(r["name"],34,placeholder="…")} ({r["n"]})   {r["ratio"]:.2f} | {rn["ratio"]:.2f}')
fig.legend(handles=[plt.Line2D([],[],marker='o',ls='',ms=9,mfc=c,mec='white') for c in cols],labels=lab,loc='lower center',ncol=2,frameon=False,fontsize=11,
           handletextpad=.2,columnspacing=3,labelspacing=.35,title='complex (subunits)   spread vs random: autonomous | neighbour  (lower = tighter)',title_fontsize=11)
fig.suptitle(f'Same {K} CORUM complexes on both maps (PHATE, α = {ALPHA}, all genes); the rest grey',fontsize=17,fontweight='bold',color='#10203A',y=.985)
plt.tight_layout(rect=[0,.2,1,.95]); plt.savefig(f'{FIG}/complex_rainbow_phate_a1.0_same.png',dpi=150,facecolor='white')
print('p<=.05 distinct self',sum(1 for r in kept if r['p']<=.05),'; of the',K,'shown, neighbour p<=.05:',sum(1 for r in top if RN[r['name']]['p']<=.05))
print([(r['name'][:22],round(r['ratio'],2),round(RN[r['name']]['ratio'],2),round(RN[r['name']]['p'],3)) for r in top])
