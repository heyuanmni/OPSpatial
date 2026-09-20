"""Step 12 stage 1 -- residual per-cell features for the FULL SPATIAL feature census.

Identical preprocessing contract to step3_build.py (STEP2_POWER.md mandatory carry-overs):
  * winsorise each feature at its per-well 0.1 / 99.9 percentiles          (mandatory)
  * tile-demean                                                            (removes p-hat, well, plate)
  * residualise on cubic in radial position r + cell_first/second_neighbor_distance,
    cell_number_neighbors_1, cell_percent_touching_1 and their squares     (density + radial control)
  * own-sgRNA GLOBAL mean removal is applied later (stage 3) from GM.npy
Extended from 22 -> 148 features.  Writes /mnt/SPATIAL/step12/feat/<well>.npz
"""
import os, json, time, pickle
import numpy as np
import pyarrow.parquet as pq, pyarrow.compute as pc
from concurrent.futures import ProcessPoolExecutor

BYTILE='/mnt/SPATIAL/bytile'; GLOB='/mnt/SPATIAL/step11/global'; OUT='/mnt/SPATIAL/step12'
CTR=1480.; WINSOR=1e-3
COVS=['cell_first_neighbor_distance','cell_second_neighbor_distance',
      'cell_number_neighbors_1','cell_percent_touching_1']
FEATS=json.load(open(OUT+'/feats_raw.json'))
META=['tile','sgRNA_0','gene_symbol_0','cell_i','cell_j','class_predict_0']

def demean(x,tc,nt):
    s=np.bincount(tc,weights=x,minlength=nt); c=np.bincount(tc,minlength=nt).astype(np.float64)
    return x-(s/np.maximum(c,1))[tc]

def process(args):
    fn,g2i,s2i=args; t0=time.time(); w=fn[:-8]
    tab=pq.ParquetFile(os.path.join(BYTILE,fn)).read(columns=META+FEATS)
    n=tab.num_rows
    tile=tab.column('tile').to_numpy()
    ci=tab.column('cell_i').to_numpy().astype(np.float64); cj=tab.column('cell_j').to_numpy().astype(np.float64)
    sgd=pc.dictionary_encode(tab.column('sgRNA_0').combine_chunks())
    smap=np.array([s2i[x] for x in sgd.dictionary.to_pylist()],np.int32)
    guide=smap[sgd.indices.to_numpy()]                       # GLOBAL guide id
    sg=sgd.indices.to_numpy().astype(np.int64)               # well-local, for unit keys
    gsd=pc.dictionary_encode(tab.column('gene_symbol_0').combine_chunks())
    gmap=np.array([g2i[x] for x in gsd.dictionary.to_pylist()],np.int32)
    gene=gmap[gsd.indices.to_numpy()]
    mit=(np.asarray(tab.column('class_predict_0').to_pylist())=='mitotic')

    # ---- clone units = (tile, sgRNA), byte-identical to step3_build / step11 ------
    order=np.lexsort((sg,tile)); kt=tile[order]; ks=sg[order]
    new=np.empty(n,bool); new[0]=True; new[1:]=(kt[1:]!=kt[:-1])|(ks[1:]!=ks[:-1])
    uc=np.cumsum(new)-1; uoc=np.empty(n,np.int32); uoc[order]=uc; nunit=int(uc[-1])+1
    first=np.flatnonzero(new)
    unit_tile=kt[first].astype(np.int32)
    unit_gene=gene[order][first].astype(np.int32)
    unit_guide=guide[order][first].astype(np.int32)

    utiles,tc=np.unique(tile,return_inverse=True); tc=tc.astype(np.int32); nt=len(utiles)

    # ---- DNA gate (same per-well bimodal midpoint rule as step3_build) -----------
    dna=tab.column('nucleus_dapi_int').to_numpy().astype(np.float64)
    e=np.arange(-3,20.001,.1); h,_=np.histogram(dna,bins=e); h=np.convolve(h,np.ones(5)/5,'same')
    c=.5*(e[:-1]+e[1:]); m1=c[np.argmax(np.where((c>-3)&(c<3),h,-1))]; m2=c[np.argmax(np.where((c>4)&(c<14),h,-1))]
    is4n=dna>0.5*(m1+m2)

    # ---- design matrix: cubic in r + covariates + squares, all tile-demeaned -----
    r=np.sqrt((ci-CTR)**2+(cj-CTR)**2); C=[r/1000.,(r/1000.)**2,(r/1000.)**3]
    pct=None
    for cn in COVS:
        v=tab.column(cn).to_numpy().astype(np.float64)
        lo,hi=np.quantile(v,[WINSOR,1-WINSOR]); v=np.clip(v,lo,hi)
        if cn=='cell_percent_touching_1': pct=v.copy()
        C+=[v,v*v]
    C=np.column_stack(C)
    Cd=np.column_stack([demean(C[:,k],tc,nt) for k in range(C.shape[1])])
    G=Cd.T@Cd+1e-6*np.eye(Cd.shape[1]); Gi=np.linalg.inv(G)

    F=len(FEATS)
    Xr=np.empty((n,F),np.float32)
    sd_raw=np.empty(F); sd_res=np.empty(F); nuniq=np.empty(F,np.int64)
    for k,f in enumerate(FEATS):
        v=tab.column(f).to_numpy().astype(np.float64)
        v=np.where(np.isfinite(v),v,np.nan)
        if not np.isfinite(v).all():
            med=np.nanmedian(v); v=np.where(np.isfinite(v),v,med)
        nuniq[k]=len(np.unique(v[:20000]))
        lo,hi=np.quantile(v,[WINSOR,1-WINSOR]); v=np.clip(v,lo,hi)
        sd_raw[k]=v.std()
        vd=demean(v,tc,nt)
        res=vd-Cd@(Gi@(Cd.T@vd))
        sd_res[k]=res.std()
        Xr[:,k]=res.astype(np.float32)

    # per-guide sums for the global own-sgRNA mean removal (stage 3)
    NSG=len(s2i)
    gc=np.bincount(guide,minlength=NSG).astype(np.float64)
    gs=np.empty((NSG,F))
    for k in range(F): gs[:,k]=np.bincount(guide,weights=Xr[:,k].astype(np.float64),minlength=NSG)

    g11=pq.ParquetFile(os.path.join(GLOB,w+'.parquet')).read(columns=['X_um','Y_um','keep'])
    keep=g11.column('keep').to_numpy(zero_copy_only=False)

    np.savez(os.path.join(OUT,'feat',w+'.npz'),Xr=Xr,guide=guide.astype(np.int32),
             gene=gene.astype(np.int32),uoc=uoc,unit_tile=unit_tile,unit_gene=unit_gene,
             unit_guide=unit_guide,is_mitotic=mit,is4n=is4n,tile_code=tc,
             pct_touch=pct.astype(np.float32),keep=keep,
             X_um=g11.column('X_um').to_numpy().astype(np.float32),
             Y_um=g11.column('Y_um').to_numpy().astype(np.float32))
    return dict(well=w,n=n,nunit=nunit,gs=gs,gc=gc,sd_raw=sd_raw,sd_res=sd_res,
                nuniq=nuniq,secs=time.time()-t0)

if __name__=='__main__':
    t0=time.time()
    files=sorted(f for f in os.listdir(BYTILE) if f.endswith('.parquet'))
    # reuse the frozen vocabularies from step3 so gene/guide indices match every earlier step
    genes=list(np.load('/mnt/SPATIAL/step3/genes.npy',allow_pickle=True).astype(str))
    guides=list(np.load('/mnt/SPATIAL/step3/guides.npy',allow_pickle=True).astype(str))
    g2i={g:i for i,g in enumerate(genes)}; s2i={s:i for i,s in enumerate(guides)}
    print('genes %d guides %d feats %d'%(len(genes),len(guides),len(FEATS)),flush=True)
    rows=[]
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(process,[(f,g2i,s2i) for f in files]):
            rows.append(r); print('%s n=%d units=%d %.0fs'%(r['well'],r['n'],r['nunit'],r['secs']),flush=True)
    GS=sum(r['gs'] for r in rows); GC=sum(r['gc'] for r in rows)
    GM=GS/np.maximum(GC,1)[:,None]
    np.save(os.path.join(OUT,'GM.npy'),GM.astype(np.float32))
    np.save(os.path.join(OUT,'guide_count.npy'),GC)
    # feature census: continuity class from distinct-value density
    nu=np.mean([r['nuniq'] for r in rows],0)
    sdr=np.average([r['sd_raw'] for r in rows],0,weights=[r['n'] for r in rows])
    sds=np.average([r['sd_res'] for r in rows],0,weights=[r['n'] for r in rows])
    klass=np.where(nu<20,'quantized',np.where(nu<2000,'compositional','continuous'))
    import pandas as pd
    C=pd.DataFrame(dict(feature=FEATS,n_uniq_20k=nu,sd_raw=sdr,sd_res=sds,
                        var_removed=1-(sds/np.maximum(sdr,1e-12))**2,klass=klass,
                        is_covariate=[f in COVS for f in FEATS]))
    C.to_csv(os.path.join(OUT,'feature_census.csv'),index=False)
    print(C.klass.value_counts().to_string())
    pickle.dump([{k:v for k,v in r.items() if k not in ('gs','gc')} for r in rows],
                open(os.path.join(OUT,'feat_summary.pkl'),'wb'))
    print('TOTAL cells %d  [%.0fs]'%(sum(r['n'] for r in rows),time.time()-t0))
