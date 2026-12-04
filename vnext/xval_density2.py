"""Is the density effect a fitness effect?  Density from the full coordinate set (clone-mates counted, as in the pipeline),
split into other-guide neighbours and same-guide (clone-mate) neighbours within 150 px (31.87 um)."""
import glob, re, time, numpy as np
from scipy.spatial import cKDTree
VN='/mnt/SPATIAL/vnext'; CACHE=f'{VN}/cond_cache_mknn4'; R=150*0.2125
genes=np.load(f'{VN}/fullfeat.npz',allow_pickle=True)['genes'].astype(str)
orm=np.array([bool(re.match(r'^OR\d+[A-Z]\d*$',g)) for g in genes]); ntc=np.char.startswith(genes,'nontarget')
names=[str(x) for x in np.load(f'{CACHE}/_meta.npz',allow_pickle=True)['targets']]
import os; files=[f for f in sorted(glob.glob(f'{CACHE}/2020*.npz')) if os.path.exists(f'{VN}/topo/'+f.split('/')[-1])]; t0=time.time()
X=[];OW=[];TI=[];NA=[];NS=[];N150=[];off=0
for f in files:
    w=f.split('/')[-1]; d=np.load(f); t=np.load(f'{VN}/topo/{w}'); xy=t['xy'].astype(np.float64); tile=d['tile'].astype(np.int64); gid=d['gid']; n=len(xy)
    na=np.zeros(n); ns=np.zeros(n)
    for tl in np.unique(tile):
        k=np.where(tile==tl)[0]
        if len(k)<2: continue
        pr=cKDTree(xy[k]).query_pairs(R,output_type='ndarray'); i,j=k[pr[:,0]],k[pr[:,1]]; same=gid[i]==gid[j]
        for a in (i,j):
            na+=np.bincount(a,minlength=n); ns+=np.bincount(a[same],minlength=n)
    X.append(d['X']); OW.append(d['own']); TI.append(tile+off); off+=int(tile.max())+1; NA.append(na); NS.append(ns); N150.append(d['rho'][:,1])
    print(w,n,f'{time.time()-t0:.0f}s',flush=True)
X=np.concatenate(X); own=np.concatenate(OW).astype(int); tile=np.concatenate(TI); na=np.concatenate(NA); ns=np.concatenate(NS); n150=np.concatenate(N150)
print(f'\n{len(X):,} cells in {len(files)} wells')
print('check: corr(log1p(n_all from coords), pipeline log1p_n150) = %.3f'%np.corrcoef(np.log1p(na)[::20],n150[::20])[0,1])
no=na-ns
print(f'local neighbours within 150 px: mean all {na.mean():.2f}, same-guide {ns.mean():.2f} ({100*ns.sum()/na.sum():.1f}% of all), other-guide {no.mean():.2f}')
ctl=ntc[own]|orm[own]; print(f'control cells (NTC + OR): {ctl.sum():,}; their same-guide share {100*ns[ctl].sum()/na[ctl].sum():.1f}%')
# fitness proxy: cells per gene (all wells sampled) relative to median
cnt=np.bincount(own,minlength=len(genes)).astype(float); med=np.median(cnt[(~orm)&(~ntc)&(cnt>0)])
fit=np.log2(np.maximum(cnt,1)/med)
mean_na=np.bincount(own,weights=na,minlength=len(genes))/np.maximum(cnt,1); mean_ns=np.bincount(own,weights=ns,minlength=len(genes))/np.maximum(cnt,1); mean_no=mean_na-mean_ns
m=(~orm)&(~ntc)&(cnt>50)
from scipy.stats import spearmanr
print(f'\nGENE LEVEL (n={m.sum()}), fitness proxy = log2 cells per gene vs median:')
for lab,v in (('mean total local density',mean_na),('mean other-guide density',mean_no),('mean same-guide (clone-mate) count',mean_ns)):
    print(f'   Spearman(fitness proxy, {lab}) = {spearmanr(fit[m],v[m])[0]:+.3f}')
nt=len(set(tile)); ct=np.maximum(np.bincount(tile),1)
def cen(v): return v-(np.bincount(tile,weights=v)/ct)[tile]
def gcen(v,mask):                                    # additionally remove each gene's mean (within-gene variation only)
    c=np.maximum(np.bincount(own[mask],minlength=len(genes)),1); mu=np.bincount(own[mask],weights=v[mask],minlength=len(genes))/c; o=v.copy(); o[mask]=v[mask]-mu[own[mask]]; return o
def rcorr(dv,mask,within_gene=False):
    d=cen(dv.astype(float)); 
    if within_gene: d=gcen(d,mask)
    d=d[mask]; out=np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        x=cen(X[:,j].astype(float))
        if within_gene: x=gcen(x,mask)
        x=x[mask]; out[j]=(x*d).sum()/np.sqrt((x*x).sum()*(d*d).sum())
    return out
key=['nucleus_area','cell_area','nucleus_perimeter','cell_dapi_min','nucleus_tubulin_int']; ki=[names.index(k) for k in key]
allm=np.ones(len(X),bool); 
print(f'\nCELL LEVEL, within-tile partial r with density; columns: {", ".join(key)}  | #features |r|>0.10')
for lab,mask,dv,wg in (('all cells, total density',allm,np.log1p(na),False),
                      ('all cells, other-guide density',allm,np.log1p(no),False),
                      ('all cells, same-guide count',allm,np.log1p(ns),False),
                      ('all cells, total density, within-gene',allm,np.log1p(na),True),
                      ('controls only, total density',ctl,np.log1p(na),False),
                      ('controls only, other-guide density',ctl,np.log1p(no),False)):
    r=rcorr(dv,mask,wg); print(f'  {lab:40s}'+' '.join(f'{r[i]:+.3f}' for i in ki)+f'   | {int((abs(r)>.1).sum())}')
