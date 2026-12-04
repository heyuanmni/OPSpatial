"""Functional categories on the PHATE (alpha 1.0) maps, all genes. Categories from GO term names (curated regex per
category, gene assigned to the category with the most matching GO terms), CCT from CORUM, nuclear pore from GO/NUP names.
Non-targeting (pooled single entry) drawn large."""
import re, collections, numpy as np, pandas as pd, phate
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VN='/mnt/SPATIAL/vnext'; FIG='/home/unix/hni/OPSpatial/docs/figures'; ALPHA=1.0
MIN_S, MIN_B = 20, 50
go=pd.read_csv('/mnt/CZB_OPS/target_gene_selection/GO_Pathways.csv')[['Symbol','GO_ID','GO_Name']].drop_duplicates()
R=collections.OrderedDict([
 ('Transcription', r'transcription(?! factor binding to)|RNA polymerase II|mediator complex|TFIID|TFIIH|general transcription'),
 ('RNA processing', r'splic|spliceosom|mRNA processing|rRNA processing|tRNA processing|RNA processing|snRNP|polyadenylation|mRNA export|RNA 3.-end|exosome \(RNase|mRNA decay|nonsense-mediated'),
 ('DNA replication & damage response', r'DNA replication|DNA repair|DNA damage|double-strand break|replication fork|MCM complex|nucleotide-excision|homologous recombination|mismatch repair|DNA recombination'),
 ('Protein degradation', r'proteasom|ubiquitin-dependent protein catabolic|protein ubiquitination|cullin|SCF ubiquitin|anaphase-promoting|ubiquitin ligase|autophag'),
 ('Actin cytoskeleton & adhesion', r'actin|focal adhesion|cell-cell adhesion|cell adhesion|adherens|integrin|Arp2/3|myosin|lamellipod|stress fiber|cell-substrate'),
 ('Cell cycle', r'cell cycle|mitotic|spindle|kinetochore|chromosome segregation|cytokinesis|cell division|centromere'),
 ('Vesicle trafficking', r'vesicle|endocytosis|COPI|COPII|ER to Golgi|SNARE|endosom|exocyst|retrograde|clathrin|intracellular protein transport|Golgi'),
 ('Translation', r'translation|ribosom|aminoacyl|tRNA aminoacylation|elongation factor'),
])
CATS=list(R)+['Nuclear pore','Chaperonin containing TCP-1']
cnt={c:collections.Counter() for c in R}
for c,rx in R.items():
    sel=go[go.GO_Name.str.contains(rx,case=False,regex=True,na=False)]
    cnt[c].update(sel.Symbol.value_counts().to_dict())
npc=set(go[go.GO_Name.str.contains(r'structural constituent of nuclear pore|nuclear pore (outer|inner|central|nuclear basket|cytoplasmic|transmembrane)',case=False,na=False)].Symbol)|{'NDC1','AAAS','AHCTF1','SEH1L','SEC13','RAE1','TPR','NUP50','NUP35','POM121','POM121C'}
CCT=set()
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',encoding='utf-8',errors='replace') as fh:
    h=fh.readline().rstrip('\n').split('\t'); ci=[i for i,x in enumerate(h) if 'Gene name' in x][0]; ni=[i for i,x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f=ln.rstrip('\n').split('\t')
        if len(f)>max(ci,ni) and f[ni].startswith('CCT complex'): CCT|=set(x for x in f[ci].replace(' ','').split(';') if x)
CCT|={'TCP1','CCT2','CCT3','CCT4','CCT5','CCT6A','CCT6B','CCT7','CCT8'}
def cat(gname):
    if gname in CCT: return 'Chaperonin containing TCP-1'
    if gname in npc or re.match(r'^NUP\d+$',gname): return 'Nuclear pore'
    best=max(R,key=lambda c:(cnt[c].get(gname,0),-list(R).index(c)))
    return best if cnt[best].get(gname,0)>=1 else None
COL={'Transcription':'#1f77b4','RNA processing':'#ff7f0e','DNA replication & damage response':'#d62728','Protein degradation':'#9467bd',
     'Actin cytoskeleton & adhesion':'#2ca02c','Cell cycle':'#e377c2','Vesicle trafficking':'#8c564b','Translation':'#17becf',
     'Nuclear pore':'#bcbd22','Chaperonin containing TCP-1':'#FFB000'}

Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); gene=Z['genes'].astype(str); g2g=Z['guide2gene']; orm=Z['orm']
def pooled(k,nk):
    a0,a1=Z[k+'0'].astype(np.float64),Z[k+'1'].astype(np.float64); n0,n1=Z[nk+'0'].astype(np.float64),Z[nk+'1'].astype(np.float64)
    n=n0+n1; return (a0*n0[:,None]+a1*n1[:,None])/np.maximum(n,1)[:,None], n
GS,nS=pooled('sd','nsd'); GB,nB=pooled('bd','nbd')
isn_g=np.array([gene[j].lower().startswith('nontarget') for j in g2g]); isor_g=orm[g2g]
print('guides',len(g2g),'NTC guides',isn_g.sum(),'OR guides',isor_g.sum())
fig,AX=plt.subplots(1,2,figsize=(19,11.4),facecolor='white'); lab=None
for ax,(V0,n,minn,nice) in zip(AX,((GS,nS,MIN_S,'Autonomous effect'),(GB,nB,MIN_B,'Neighbour effect'))):
    idx=np.where((n>=minn)&~isor_g)[0]
    X=V0[idx]; mag=np.linalg.norm(X,axis=1)
    V=X/np.maximum(mag[:,None],1e-12)*(mag/np.median(mag))[:,None]**ALPHA
    Y=phate.PHATE(n_components=2,knn=8,decay=20,n_jobs=8,random_state=0,verbose=0).fit_transform(V)
    gg=gene[g2g[idx]]; ntc=isn_g[idx]
    cc=np.array([None if t else cat(x) for x,t in zip(gg,ntc)],dtype=object)
    ax.scatter(Y[:,0],Y[:,1],s=6,c='#D9DEE5',linewidths=0,rasterized=True)
    for c in CATS:
        s=cc==c; big=c in ('Nuclear pore','Chaperonin containing TCP-1')
        ax.scatter(Y[s,0],Y[s,1],s=60 if big else 13,color=COL[c],edgecolors='#10203A' if big else 'none',linewidths=.8 if big else 0,alpha=1 if big else .75,zorder=4 if big else 3)
    ax.scatter(Y[ntc,0],Y[ntc,1],s=70,marker='D',color='black',edgecolors='white',linewidths=.9,zorder=6)
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_color('#C9D0D9')
    ax.set_title(f'{nice}  ·  {len(idx):,} guides ({int(ntc.sum())} non-targeting)',fontsize=16,fontweight='bold',color='#10203A',pad=10)
    lab={c:int((cc==c).sum()) for c in CATS}; print(nice,len(idx),lab,'NTC',int(ntc.sum()),flush=True)
    # NTC spread vs everything: median pairwise distance among NTC vs among random guides
    if ntc.sum()>3:
        from scipy.spatial.distance import pdist
        rs=np.random.default_rng(0); r=[np.median(pdist(Y[rs.choice(len(Y),int(ntc.sum()),replace=False)])) for _ in range(50)]
        print('   NTC median pairwise distance',round(float(np.median(pdist(Y[ntc]))),4),'random same-size sets',round(float(np.median(r)),4),flush=True)
hs=[plt.Line2D([],[],marker='o',ls='',ms=10 if c in ('Nuclear pore','Chaperonin containing TCP-1') else 8,mfc=COL[c],mec='#10203A' if c in ('Nuclear pore','Chaperonin containing TCP-1') else 'none') for c in CATS]
hs.append(plt.Line2D([],[],marker='D',ls='',ms=9,mfc='black',mec='white')); hs.append(plt.Line2D([],[],marker='o',ls='',ms=6,mfc='#D9DEE5',mec='none'))
labs=[f'{c} ({lab[c]})' for c in CATS]+['Non-targeting guides (each one)','other guides']
fig.legend(handles=hs,labels=labs,loc='lower center',ncol=4,frameon=False,fontsize=12,handletextpad=.3,columnspacing=2,labelspacing=.5)
fig.suptitle(f'Functional categories on PHATE (α = {ALPHA:g}), one point per guide',fontsize=18,fontweight='bold',color='#10203A',y=.985)
plt.tight_layout(rect=[0,.115,1,.95]); plt.savefig(f'{FIG}/functional_phate_a1.0_guides.png',dpi=150,facecolor='white'); print('wrote')
