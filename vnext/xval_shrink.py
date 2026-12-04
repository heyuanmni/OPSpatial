"""Guide-level partial pooling for the per-guide contrasts.  For each guide, predict its contrast in half B from half-A data:
   x1 = the guide's own half-A vector, x2 = mean of its sibling guides' half-A vectors, x3 = ridge prediction of the gene's
   neighbour vector from its autonomous vector (half A; neighbour axis only).  Fit pooled coefficients per count bin on a gene-disjoint
   training fold, score held-out R2 (1 - SSE/SS of target).  Halves are disjoint plates, so noise is independent."""
import os, numpy as np
from sklearn.linear_model import Ridge
VN=os.environ.get('XV_VN','/mnt/SPATIAL/vnext')
Z=np.load(f'{VN}/cond_guide_halves.npz',allow_pickle=True); genes=Z['genes'].astype(str); g2g=Z['guide2gene']; orm=Z['orm'].astype(bool)
ntc=np.char.startswith(np.char.lower(genes),'nontarget'); NG=len(genes)
g=g2g; isor=orm[g]
def run(axis):
    sk,nk=('sd','nsd') if axis=='self' else ('bd','nbd'); gk=('sg' if axis=='self' else 'bg')
    V=[Z[sk+h].astype(np.float64) for h in '01']; N=[Z[nk+h].astype(np.float64) for h in '01']
    GS=[Z['sg'+h].astype(np.float64) for h in '01']; GB=[Z['bg'+h].astype(np.float64) for h in '01']
    # standardise PCs by pooled sd
    sd=np.sqrt(np.mean([ (v[~isor]**2).mean(0) for v in V],0)); V=[v/sd for v in V]; GS=[v/sd for v in GS]; GB=[v/sd for v in GB]
    ng=np.bincount(g,minlength=NG)
    rows=[]
    for a,b in ((0,1),(1,0)):                       # predict half b from half a, and vice versa
        VA,VB,NA,NB=V[a],V[b],N[a],N[b]
        sA=np.zeros((NG,VA.shape[1])); cA=np.zeros(NG)
        np.add.at(sA,g,VA*NA[:,None]); np.add.at(cA,g,NA)
        oth=(sA[g]-VA*NA[:,None])/np.maximum(cA[g]-NA,1)[:,None]            # sibling mean (count-weighted), excl. self
        has=(ng[g]>1)&((cA[g]-NA)>0); oth[~has]=0
        x3=np.zeros_like(VA)
        if axis=='nbr':
            ok=(~orm)&~ntc&(Z['nbg'+str(a)]>0)&(Z['nsg'+str(a)]>0)
            f=Ridge(alpha=3.0).fit(GS[a][ok],GB[a][ok]); x3=f.predict(GS[a])[g]; 
        use=(NA>0)&(NB>0)&~isor&has
        rows.append((VA,VB,oth,x3,NA,use))
    allg=np.unique(g[~isor]); rng=np.random.default_rng(5); perm=rng.permutation(allg); fold=np.zeros(NG,int); fold[perm[len(perm)//2:]]=1
    out={}
    for name,cols in (('raw guide (as is)',None),('guide, rescaled','1'),('+ sibling mean','12'),('+ sibling + autonomous','123') if axis=='nbr' else ('+ sibling','12')):
        sse=ss=0.0; per_bin=[]
        for test in (0,1):
            for bi in range(3):
                tr_m=[];te_m=[]
                for VA,VB,oth,x3,NA,use in rows:
                    qs=np.quantile(NA[use],[1/3,2/3]); bn=np.digitize(NA,qs)
                    m=use&(bn==bi); tr_m.append(m&(fold[g]!=test)); te_m.append(m&(fold[g]==test))
                if cols is None:
                    for (VA,VB,oth,x3,NA,use),tm in zip(rows,te_m):
                        sse+=((VB[tm]-VA[tm])**2).sum(); ss+=(VB[tm]**2).sum()
                    continue
                feats=lambda VA,oth,x3,m:[ {'1':VA[m],'2':oth[m],'3':x3[m]}[c].ravel() for c in cols]
                X=np.concatenate([np.stack(feats(VA,oth,x3,m),1) for (VA,VB,oth,x3,NA,use),m in zip(rows,tr_m)]); y=np.concatenate([VB[m].ravel() for (VA,VB,oth,x3,NA,use),m in zip(rows,tr_m)])
                coef=np.linalg.lstsq(X,y,rcond=None)[0]
                for (VA,VB,oth,x3,NA,use),m in zip(rows,te_m):
                    p=np.stack(feats(VA,oth,x3,m),1)@coef; sse+=((VB[m].ravel()-p)**2).sum(); ss+=(VB[m]**2).sum()
        out[name]=1-sse/ss
    return out
for ax in ('self','nbr'):
    r=run(ax); print(f'\n{ax.upper()} contrast, held-out genes: R2 of predicting a guide in one plate half from the other half')
    for k,v in r.items(): print(f'   {k:28s}{v:7.3f}')
