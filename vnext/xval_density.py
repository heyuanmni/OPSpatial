"""Are there density-affected phenotypes?  (user request, 2026-10-09)
Density here is measured from the FULL kept-cell coordinate set (clone-mates included), not from the
mutual-kNN graph: rho col 1 = log1p(#cells within 150 px), col 0 = 75 px, col 5 = mknn4 graph degree (capped).
A. feature-level: within-tile partial correlation of each target feature with density.
B. gene-level effect modification (within-gene slope on density, PCA arm), density measure varied."""
import glob, re, json, time, numpy as np
from scipy import stats
VN='/mnt/SPATIAL/vnext'; CACHE=f'{VN}/cond_cache_mknn4'; NPC=40; NSH=1000; FDR=.05; MED=0.45493642311957305
genes=np.load(f'{VN}/fullfeat.npz',allow_pickle=True)['genes'].astype(str); NG=len(genes)
orm=np.array([bool(re.match(r'^OR\d+[A-Z]\d*$',g)) for g in genes]); ntc=np.char.startswith(genes,'nontarget')
names=[str(x) for x in np.load(f'{CACHE}/_meta.npz',allow_pickle=True)['targets']]
t0=time.time(); Xs,OW,RH,PL,TI=[],[],[],[],[]
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z=np.load(f); n=z['X'].shape[0]; Xs.append(z['X']); OW.append(z['own']); RH.append(z['rho'][:,[0,1,5,2]]); TI.append(z['tile']); PL.append(np.full(n,int(z['plate']),np.int8)); del z
X=np.concatenate(Xs); del Xs; own=np.concatenate(OW).astype(np.int64); rho=np.concatenate(RH); plate=np.concatenate(PL); tile=np.concatenate(TI).astype(np.int64)
N=len(X); print(f'{N:,} cells [{time.time()-t0:.0f}s]',flush=True)
nt=int(tile.max())+1; ct=np.maximum(np.bincount(tile,minlength=nt),1)
def cen(v): return v-(np.bincount(tile,weights=v,minlength=nt)/ct)[tile]
RN=['log1p_n75','log1p_n150','graph_degree_mknn4','nn1_px']
D=[cen(rho[:,k].astype(np.float64)) for k in range(4)]
print('corr between density measures (tile-centred):')
for a in range(4):
    print('  '+RN[a].ljust(20),' '.join(f'{np.corrcoef(D[a][::50],D[b][::50])[0,1]:+.2f}' for b in range(4)))
# A. feature level
res=[]
for j in range(X.shape[1]):
    x=cen(X[:,j].astype(np.float64)); out=[]
    for k in (1,2):
        out.append(float((x*D[k]).sum()/np.sqrt((x*x).sum()*(D[k]**2).sum())))
    res.append(out)
R=np.array(res); np.save('/mnt/XVAL/density_feature_r.npy',R)
print(f'\nA. FEATURE-LEVEL within-tile r with density [{time.time()-t0:.0f}s]')
print(f'   features with |r|>0.10: n150 {int((abs(R[:,0])>.1).sum())}, graph degree {int((abs(R[:,1])>.1).sum())} of {len(R)}; |r|>0.05: {int((abs(R[:,0])>.05).sum())}, {int((abs(R[:,1])>.05).sum())}')
o=np.argsort(-abs(R[:,0]))
for i in o[:25]: print(f'   {names[i][:58].ljust(58)} r(n150)={R[i,0]:+.3f}  r(graph deg)={R[i,1]:+.3f}')
# B. gene-level modification
FOLDS=sorted(set(plate.tolist())); acc={k:[] for k in (1,2)}
for FO in FOLDS:
    trm=plate!=FO; sub=np.random.default_rng(7).choice(np.where(trm)[0],1_000_000,replace=False)
    A=X[sub].astype(np.float64); mu=A.mean(0); V=np.linalg.svd(A-mu,full_matrices=False)[2][:NPC].T
    te=np.where(~trm)[0]; P=np.empty((len(te),NPC))
    for a in range(0,len(te),2_000_000): P[a:a+2_000_000]=(X[te[a:a+2_000_000]].astype(np.float64)-mu)@V
    ow,tl=own[te],tile[te]; ctt=np.maximum(np.bincount(tl,minlength=nt),1)
    P-=(np.stack([np.bincount(tl,weights=P[:,c],minlength=nt) for c in range(NPC)],1)/ctt[:,None])[tl]
    cnt=np.maximum(np.bincount(ow,minlength=NG),1)
    for k in (1,2):
        d=rho[te,k].astype(np.float64); d-=(np.bincount(tl,weights=d,minlength=nt)/ctt)[tl]
        sx=np.bincount(ow,weights=d,minlength=NG); sxx=np.bincount(ow,weights=d*d,minlength=NG); den=np.maximum(sxx-sx*sx/cnt,1e-9)
        sl=np.stack([(np.bincount(ow,weights=d*P[:,c],minlength=NG)-sx*np.bincount(ow,weights=P[:,c],minlength=NG)/cnt)/den for c in range(NPC)],1)
        acc[k].append(sl-sl[orm].mean(0,keepdims=True))
    print(f'  fold {FO} [{time.time()-t0:.0f}s]',flush=True)
NN=np.bincount(own,minlength=NG).astype(float); m=(~orm)&(~ntc)&(NN>0)
strata=np.digitize(NN,np.quantile(NN[m],[.2,.4,.6,.8])); rng=np.random.default_rng(20260915)
print('\nB. GENE-LEVEL density effect modification (PCA arm, shuffle null, OR-referenced)')
print(f'   {"density measure":24s}{"lambda_OR":>10}{"calls":>7}{"OR calls":>9}  top genes')
for k,lab in ((2,'graph degree (as before)'),(1,'log1p n150 (full coords)')):
    OBS=np.mean(acc[k],0); o=np.linalg.norm(OBS,axis=1); A_=np.zeros((NSH,NG))
    for i in range(NSH):
        p=np.arange(NG)
        for s in np.unique(strata):
            idx=np.where(strata==s)[0]; p[idx]=idx[rng.permutation(len(idx))]
        A_[i]=o[p]
    z=(o-A_.mean(0))/A_.std(0).clip(min=1e-12); pv=2*stats.norm.sf(np.abs(z)); ps=np.sort(pv[m]); M=len(ps)
    sig=ps<=FDR*np.arange(1,M+1)/M; thr=ps[np.max(np.where(sig)[0])] if sig.any() else 0.
    lam=float(np.median(z[orm]**2)/MED)
    top=[str(genes[i]) for i in np.argsort(-z) if m[i]][:8]
    print(f'   {lab:24s}{lam:>10.3f}{int(((pv<=thr)&m).sum()):>7}{int(((pv<=thr)&orm).sum()):>9}  {", ".join(top)}',flush=True)
    np.savez(f'/mnt/XVAL/density_gene_{k}.npz',genes=genes,z=z,obs=OBS)
