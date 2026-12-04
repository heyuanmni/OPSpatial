import glob, re, os, time, pickle, numpy as np
VN='/mnt/SPATIAL/vnext'; CACHE=f'{VN}/cond_cache_mknn4'; t0=time.time()
genes=np.load(f'{VN}/fullfeat.npz',allow_pickle=True)['genes'].astype(str); gix={g:i for i,g in enumerate(genes)}
names=[str(x) for x in np.load(f'{CACHE}/_meta.npz',allow_pickle=True)['targets']]; NF=len(names)
orm=np.array([bool(re.match(r'^OR\d+[A-Z]\d*$',g)) for g in genes]); ntc=np.char.startswith(genes,'nontarget'); D=gix['DNM2']
files=sorted(glob.glob(f'{CACHE}/2020*.npz'))
rs=np.random.default_rng(0); smp=np.concatenate([np.load(f)['X'][rs.choice(500000,20000,replace=False)] for f in files[::4]]).astype(np.float32); sd=smp.std(0); del smp
DG=[8323,8381,11456,16607]; GN=['OR','NTC']+[f'DNM2_g{i+1}' for i in range(4)]
# density tertile edges on within-tile-centred log1p_n150 of receivers (global sample)
dsm=[]
for f in files[::4]:
    z=np.load(f); r=z['rho'][:,1].astype(np.float64); t=z['tile']; c=np.maximum(np.bincount(t),1); dsm.append((r-(np.bincount(t,weights=r)/c)[t])[::10])
q=np.quantile(np.concatenate(dsm),[1/3,2/3])
V=['all','dens0','dens1','dens2','d<12','d12-25','d>25']; S={v:np.zeros((len(files),len(GN),NF)) for v in V}; N={v:np.zeros((len(files),len(GN))) for v in V}; RD=np.zeros((len(files),len(GN),2)); SELF=np.zeros((len(files),4,NF))
for w,f in enumerate(files):
    z=np.load(f); X=z['X']; own=z['own'].astype(int); guide=z['guide'].astype(int); tile=z['tile'].astype(int); rho=z['rho'][:,1].astype(np.float64)
    c=np.maximum(np.bincount(tile),1); dc=rho-(np.bincount(tile,weights=rho)/c)[tile]; dbin=np.digitize(dc,q)
    k=~z['esame']; e=z['ego'][k]; a=z['alt'][k]; dist=z['edist'][k]; ga=own[a]
    grp=np.full(len(e),-1); grp[orm[ga]]=0; grp[ntc[ga]]=1
    for i,g in enumerate(DG): grp[(ga==D)&(guide[a]==g)]=2+i
    sel=grp>=0; e,a,dist,grp=e[sel],a[sel],dist[sel],grp[sel]; R=X[e].astype(np.float32)/sd; db=dbin[e]
    def acc(v,m):
        for g in range(len(GN)):
            mm=m&(grp==g); S[v][w,g]=R[mm].sum(0); N[v][w,g]=mm.sum()
    acc('all',np.ones(len(e),bool))
    for b in range(3): acc(f'dens{b}',db==b)
    acc('d<12',dist<12); acc('d12-25',(dist>=12)&(dist<25)); acc('d>25',dist>=25)
    for g in range(len(GN)):
        mm=grp==g; RD[w,g]=[dc[e[mm]].sum(),mm.sum()]
    m1=own==D; m0=orm[own]; Xs=X.astype(np.float32)/sd; SELF[w,0]=Xs[m1].sum(0); SELF[w,1]=m1.sum(); SELF[w,2]=Xs[m0].sum(0); SELF[w,3]=m0.sum()  # note: SELF[:,1],[:,3] store counts in first slot below
    print(os.path.basename(f),f'{time.time()-t0:.0f}s',flush=True)
pickle.dump(dict(S=S,N=N,RD=RD,SELF=SELF,GN=GN,names=names,q=q),open('/mnt/XVAL/dnm2b.pkl','wb')); print('saved')
