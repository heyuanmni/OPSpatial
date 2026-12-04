"""Complex members that behave reproducibly differently from the rest of their complex and from controls.
Per screen and axis (own-cell, neighbour), per CORUM complex (>=4 scored members, entries sharing >=50% collapsed):
  consensus c_{-i} = mean contrast of the other members; beta fitted per complex (cross-half); deviation d_i = v_i - beta*c_{-i}
  computed in each plate half from the OTHER half's consensus; reproducible deviation D_i = d_i(half0) . d_i(half1);
  null: same statistic for 300 random non-member genes from the same support x magnitude stratum.
  'active' = member's own cross-half energy is distinguishable from the support x magnitude matched null (z_e > 3).
Classes: ACTIVE outlier (z_e>3 and z_D>3, BH 5%) = does something the complex does not do; SILENT member (z_e<1.5, z_D>3 BH) = looks like a control while its complex does not."""
import os, sys, re, collections, numpy as np
from scipy import stats
VN=os.environ.get('XV_VN','/mnt/SPATIAL/vnext'); NAME=os.environ.get('XV_NAME','Funk'); NNULL=300; rng=np.random.default_rng(4)
Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); genes=Z['genes'].astype(str); orm=Z['orm'].astype(bool); ntc=np.char.startswith(np.char.lower(genes),'nontarget')
nb=np.minimum(Z['nbg0'],Z['nbg1']); ns=np.minimum(Z['nsg0'],Z['nsg1']); M=(nb>0)&(ns>0)&~ntc&~orm; idx=np.where(M)[0]; G=genes[idx]; gi={g:i for i,g in enumerate(G)}
CX=collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',encoding='utf-8',errors='replace') as fh:
    h=fh.readline().rstrip('\n').split('\t'); ci=[i for i,x in enumerate(h) if 'Gene name' in x][0]; ni=[i for i,x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f=ln.rstrip('\n').split('\t')
        if len(f)>max(ci,ni):
            for x in f[ci].replace(' ','').split(';'):
                if x: CX[f[ni]].add(x)
cl=[(n,sorted(gi[x] for x in m if x in gi)) for n,m in CX.items()]; cl=[(n,m) for n,m in cl if len(m)>=4]; cl.sort(key=lambda t:-len(t[1])); kept=[]
for n,m in cl:
    if any(len(set(m)&set(k[1]))/len(set(m)|set(k[1]))>=0.5 for k in kept): continue
    kept.append((n,m))
print(f'{NAME}: {len(G)} scored genes, {len(cl)} complexes with >=4 members, {len(kept)} distinct',flush=True)
def run(axis):
    A=Z[('sg' if axis=='self' else 'bg')+'0'].astype(np.float64)[idx]; B=Z[('sg' if axis=='self' else 'bg')+'1'].astype(np.float64)[idx]
    e=np.einsum('ij,ij->i',A,B); sup=nb[idx].astype(float); mag=np.linalg.norm(A+B,axis=1)/2
    lab=np.digitize(sup,np.quantile(sup,[.2,.4,.6,.8]))*5+np.digitize(mag,np.quantile(mag,[.2,.4,.6,.8]))
    ze=np.full(len(G),np.nan)
    for d in np.unique(lab):
        mem=np.where(lab==d)[0]
        if len(mem)<40: continue
        Gm=A[mem]@B[mem].T; np.fill_diagonal(Gm,np.nan)
        mu=np.nanmean(Gm,1); sd=np.nanstd(Gm,1); ze[mem]=(e[mem]-mu)/np.maximum(sd,1e-12)
    rows=[]
    for name,m in kept:
        m=np.array(m); n=len(m); sA=A[m].sum(0); sB=B[m].sum(0)
        cA=(sA-A[m])/(n-1); cB=(sB-B[m])/(n-1)         # leave-one-out consensus per half
        num=(A[m]*cB).sum()+(B[m]*cA).sum(); den=(cB*cB).sum()+(cA*cA).sum(); beta=num/max(den,1e-12)
        d0=A[m]-beta*cB; d1=B[m]-beta*cA; D=(d0*d1).sum(1)
        inC=np.zeros(len(G),bool); inC[m]=True
        for k,i in enumerate(m):
            pool=np.where((lab==lab[i])&~inC)[0]
            if len(pool)<30: continue
            ch=rng.choice(pool,min(NNULL,len(pool)),replace=False)
            n0=A[ch]-beta*cB[k]; n1=B[ch]-beta*cA[k]; Dn=(n0*n1).sum(1)
            z=(D[k]-Dn.mean())/max(Dn.std(),1e-12)
            rest=np.delete(m,k); rows.append((G[i],name,n,float(ze[i]),float(z),float(np.nanmean(ze[rest])),float(beta)))
    return rows,ze
def bh(p):
    o=np.argsort(p); K=len(p); ok=p[o]<=0.05*np.arange(1,K+1)/K; out=np.zeros(K,bool)
    if ok.any(): out[o[:np.max(np.where(ok)[0])+1]]=True
    return out
OUT={}
for axis in ('self','nbr'):
    rows,ze=run(axis); R=np.array([(r[3],r[4],r[5]) for r in rows]); p=stats.norm.sf(R[:,1]); sig=bh(p)
    act=sig&(R[:,0]>3); sil=sig&(R[:,0]<1.5)&(R[:,2]>3)
    print(f'\n=== {NAME}  {axis.upper()} contrast: {len(rows)} member-complex tests; reproducible deviation (BH 5%): {int(sig.sum())}; ACTIVE outliers {int(act.sum())}; SILENT members {int(sil.sum())}')
    print('   calibration: median z_D %.2f, sd %.2f (null 0, 1)'%(np.median(R[:,1]),R[:,1].std()))
    for lab_,m_ in (('ACTIVE outliers',act),('SILENT members (consensus strong, member control-like)',sil)):
        o=np.where(m_)[0]; o=o[np.argsort(-R[o,1])][:14]
        print(f'  {lab_}:'); [print(f'     {rows[i][0]:10s} in {rows[i][1][:48]:48s} n={rows[i][2]:3d}  z_dev {rows[i][4]:5.1f}  member z_e {rows[i][3]:6.1f}  others mean z_e {rows[i][5]:5.1f}  beta {rows[i][6]:5.2f}') for i in o]
    OUT[axis]=rows
import pickle; pickle.dump(OUT,open(f'/mnt/XVAL/complex_outliers_{NAME}.pkl','wb'))
