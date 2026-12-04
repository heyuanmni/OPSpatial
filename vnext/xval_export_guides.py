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
CATS=list(R)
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

import json
Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); gene=Z['genes'].astype(str); g2g=Z['guide2gene']; orm=Z['orm']
def pooled(k,nk):
    a0,a1=Z[k+'0'].astype(np.float64),Z[k+'1'].astype(np.float64); n0,n1=Z[nk+'0'].astype(np.float64),Z[nk+'1'].astype(np.float64)
    n=n0+n1; return (a0*n0[:,None]+a1*n1[:,None])/np.maximum(n,1)[:,None], n
GS,nS=pooled('sd','nsd'); GB,nB=pooled('bd','nbd')
isn_g=np.array([gene[j].lower().startswith('nontarget') for j in g2g]); isor_g=orm[g2g]
# CORUM gene -> complexes
CXn=collections.OrderedDict()
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',encoding='utf-8',errors='replace') as fh:
    h=fh.readline().rstrip('\n').split('\t'); ci=[i for i,x in enumerate(h) if 'Gene name' in x][0]; ni=[i for i,x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f=ln.rstrip('\n').split('\t')
        if len(f)>max(ci,ni): CXn[f[ni]]=set(x for x in f[ci].replace(' ','').split(';') if x)
cnames=list(CXn); g_to_c=collections.defaultdict(list)
for k,(nm,mem) in enumerate(CXn.items()):
    for x in mem: g_to_c[x].append(k)
used=sorted({k for x in gene for k in g_to_c.get(x,[])}); remap={k:i for i,k in enumerate(used)}
csize=[len(CXn[cnames[k]]) for k in used]
ug=sorted(set(gene[g2g])); gidx={x:i for i,x in enumerate(ug)}
ord_=np.zeros(len(g2g),int); seen=collections.Counter()
for i,j in enumerate(g2g): seen[j]+=1; ord_[i]=seen[j]
catlist=list(CATS)
ct=np.array([8 if isn_g[i] else (catlist.index(cat(gene[g2g[i]])) if cat(gene[g2g[i]]) in catlist else -1) for i in range(len(g2g))])
maps={}
for key,(V0,n,minn) in (('self',(GS,nS,MIN_S)),('nbr',(GB,nB,MIN_B))):
    idx=np.where((n>=minn)&~isor_g)[0]; X=V0[idx]; mag=np.linalg.norm(X,axis=1)
    V=X/np.maximum(mag[:,None],1e-12)*(mag/np.median(mag))[:,None]**ALPHA
    Y=phate.PHATE(n_components=2,knn=8,decay=20,n_jobs=8,random_state=0,verbose=0).fit_transform(V)
    Y=(Y-Y.min(0))/(Y.max(0)-Y.min(0)); 
    maps[key]=dict(ids=idx.tolist(),x=np.round(Y[:,0],4).tolist(),y=np.round(1-Y[:,1],4).tolist()); print(key,len(idx),flush=True)
out=dict(genes=ug,complexes=[cnames[k] for k in used],csize=csize,
  gcx={str(gidx[x]):[remap[k] for k in g_to_c[x]] for x in ug if x in g_to_c},
  guide=dict(g=[gidx[gene[j]] for j in g2g],o=ord_.tolist(),c=ct.tolist(),ns=nS.astype(int).tolist(),nb=nB.astype(int).tolist()),
  cats=catlist,colors=[COL[c] for c in catlist],maps=maps)
json.dump(out,open('/mnt/XVAL/slidefig/guides_phate.json','w'),separators=(',',':'))
import os; print('json MB',os.path.getsize('/mnt/XVAL/slidefig/guides_phate.json')/1e6,'complexes used',len(used))
