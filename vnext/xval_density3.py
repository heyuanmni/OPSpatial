"""Density-modification rerun with other-guide density and clone-mate count as separate covariates (all wells).
Variants: T total log1p(n150 all cells); O other-guide log1p(n - same); J joint slope on other-guide density controlling clone-mate count."""
import glob, re, json, time, os, numpy as np, pyarrow.parquet as pq
from scipy import stats
from scipy.spatial import cKDTree
VN='/mnt/SPATIAL/vnext'; CACHE=f'{VN}/cond_cache_mknn4'; NPC=40; NSH=1000; FDR=.05; MED=0.45493642311957305; R=150*0.2125; PX=0.2125; SP='/mnt/SPATIAL'
genes=np.load(f'{VN}/fullfeat.npz',allow_pickle=True)['genes'].astype(str); NG=len(genes)
orm=np.array([bool(re.match(r'^OR\d+[A-Z]\d*$',g)) for g in genes]); ntc=np.char.startswith(genes,'nontarget')
t0=time.time(); Xs,OW,PL,TI,NA,NS=[],[],[],[],[],[]; off=0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    w=os.path.basename(f)[:-4]; z=np.load(f); n=z['X'].shape[0]; b=np.load(f'{SP}/step14/base/{w}.npz'); ci=b['cellidx']; tile=z['tile'].astype(np.int64); assert (b['tile']==z['tile']).all()
    t=pq.ParquetFile(f'{SP}/bytile/{w}.parquet').read(columns=['cell_i','cell_j']).to_pandas(); xy=np.column_stack([t.cell_j.to_numpy()[ci],t.cell_i.to_numpy()[ci]])*PX; gid=z['gid']
    na=np.zeros(n,np.float32); ns=np.zeros(n,np.float32)
    for tl in np.unique(tile):
        k=np.where(tile==tl)[0]
        if len(k)<2: continue
        pr=cKDTree(xy[k]).query_pairs(R,output_type='ndarray'); i,j=k[pr[:,0]],k[pr[:,1]]; same=gid[i]==gid[j]
        for a in (i,j): na+=np.bincount(a,minlength=n); ns+=np.bincount(a[same],minlength=n)
    Xs.append(z['X']); OW.append(z['own']); PL.append(np.full(n,int(z['plate']),np.int8)); TI.append(tile+off); off+=int(tile.max())+1; NA.append(na); NS.append(ns); del z
    print(w,f'{time.time()-t0:.0f}s',flush=True)
X=np.concatenate(Xs); del Xs; own=np.concatenate(OW).astype(np.int64); plate=np.concatenate(PL); tile=np.concatenate(TI); na=np.concatenate(NA); ns=np.concatenate(NS)
N=len(X); nt=int(tile.max())+1; ct=np.maximum(np.bincount(tile,minlength=nt),1)
def cen(v): return v-(np.bincount(tile,weights=v,minlength=nt)/ct)[tile]
D1=cen(np.log1p(na).astype(np.float64)); DO=cen(np.log1p(na-ns).astype(np.float64)); DS=cen(np.log1p(ns).astype(np.float64))
print(f'{N:,} cells; corr(other-guide, clone-mate density) = {np.corrcoef(DO[::50],DS[::50])[0,1]:+.3f}',flush=True)
FOLDS=sorted(set(plate.tolist())); acc={k:[] for k in 'TOJ'}
for FO in FOLDS:
    trm=plate!=FO; sub=np.random.default_rng(7).choice(np.where(trm)[0],1_000_000,replace=False)
    A=X[sub].astype(np.float64); mu=A.mean(0); V=np.linalg.svd(A-mu,full_matrices=False)[2][:NPC].T
    te=np.where(~trm)[0]; P=np.empty((len(te),NPC))
    for a in range(0,len(te),2_000_000): P[a:a+2_000_000]=(X[te[a:a+2_000_000]].astype(np.float64)-mu)@V
    ow,tl=own[te],tile[te]; ctt=np.maximum(np.bincount(tl,minlength=nt),1)
    P-=(np.stack([np.bincount(tl,weights=P[:,c],minlength=nt) for c in range(NPC)],1)/ctt[:,None])[tl]
    cnt=np.maximum(np.bincount(ow,minlength=NG),1); bc=lambda v: np.bincount(ow,weights=v,minlength=NG)
    spc=np.stack([bc(P[:,c]) for c in range(NPC)],1)
    def slope1(d):
        sx=bc(d); sxx=bc(d*d); den=np.maximum(sxx-sx*sx/cnt,1e-9)
        return np.stack([(bc(d*P[:,c])-sx*spc[:,c]/cnt)/den for c in range(NPC)],1)
    acc['T'].append(slope1(D1[te])); acc['O'].append(slope1(DO[te]))
    d1,d2=DO[te],DS[te]; s1,s2=bc(d1),bc(d2); s11,s22,s12=bc(d1*d1)-s1*s1/cnt,bc(d2*d2)-s2*s2/cnt,bc(d1*d2)-s1*s2/cnt
    det=np.maximum(s11*s22-s12*s12,1e-9); out=np.zeros((NG,NPC))
    for c in range(NPC):
        c1=bc(d1*P[:,c])-s1*spc[:,c]/cnt; c2=bc(d2*P[:,c])-s2*spc[:,c]/cnt; out[:,c]=(s22*c1-s12*c2)/det
    acc['J'].append(out)
    for k in 'TOJ': acc[k][-1]=acc[k][-1]-acc[k][-1][orm].mean(0,keepdims=True)
    print(f'  fold {FO} [{time.time()-t0:.0f}s]',flush=True)
NN=np.bincount(own,minlength=NG).astype(float); m=(~orm)&(~ntc)&(NN>0)
strata=np.digitize(NN,np.quantile(NN[m],[.2,.4,.6,.8])); rng=np.random.default_rng(20260915); prev=None; res={}
print('\nGENE-LEVEL density effect modification (PCA arm, shuffle null, OR-referenced)')
print(f'   {"covariate":46s}{"lambda_OR":>10}{"calls":>7}{"OR calls":>9}  top genes')
for k,lab in (('T','total density (previous)'),('O','other-guide density'),('J','other-guide density | clone-mate count')):
    OBS=np.mean(acc[k],0); o=np.linalg.norm(OBS,axis=1); A_=np.zeros((NSH,NG))
    for i in range(NSH):
        p=np.arange(NG)
        for s in np.unique(strata):
            idx=np.where(strata==s)[0]; p[idx]=idx[rng.permutation(len(idx))]
        A_[i]=o[p]
    z=(o-A_.mean(0))/A_.std(0).clip(min=1e-12); pv=2*stats.norm.sf(np.abs(z)); ps=np.sort(pv[m]); M=len(ps)
    sig=ps<=FDR*np.arange(1,M+1)/M; thr=ps[np.max(np.where(sig)[0])] if sig.any() else 0.
    called=(pv<=thr)&m; lam=float(np.median(z[orm]**2)/MED); res[k]=called
    top=[str(genes[i]) for i in np.argsort(-z) if m[i]][:10]
    print(f'   {lab:46s}{lam:>10.3f}{int(called.sum()):>7}{int((called&orm).sum()):>9}  {", ".join(top)}',flush=True)
    np.savez(f'/mnt/XVAL/density3_{k}.npz',genes=genes,z=z,called=called)
for a,b in (('T','O'),('T','J'),('O','J')): print(f'   overlap of calls {a} vs {b}: {int((res[a]&res[b]).sum())} (of {int(res[a].sum())} / {int(res[b].sum())})')
for gname in ['CHEK1','CAPZB','DONSON','CFL1','DNM2','RPS11','SF3B3','GRPEL1']:
    i=np.where(genes==gname)[0]
    if len(i): print(f'   {gname}: called T {bool(res["T"][i[0]])}, O {bool(res["O"][i[0]])}, J {bool(res["J"][i[0]])}')
