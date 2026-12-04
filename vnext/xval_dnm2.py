"""What do DNM2-perturbed cells do to their neighbours? (Funk, 30.66M cells; different-guide edges only, i.e. clone-mates excluded.)
Reference: OR cutting controls as donors. Receiver features are the tile-centred, standardised 192 targets. Clusters = tiles."""
import glob, re, os, time, numpy as np
VN='/mnt/SPATIAL/vnext'; CACHE=f'{VN}/cond_cache_mknn4'; t0=time.time()
genes=np.load(f'{VN}/fullfeat.npz',allow_pickle=True)['genes'].astype(str); gix={g:i for i,g in enumerate(genes)}
names=[str(x) for x in np.load(f'{CACHE}/_meta.npz',allow_pickle=True)['targets']]; NF=len(names)
orm=np.array([bool(re.match(r'^OR\d+[A-Z]\d*$',g)) for g in genes]); ntc=np.char.startswith(genes,'nontarget'); D=gix['DNM2']
files=sorted(glob.glob(f'{CACHE}/2020*.npz'))
# global feature sd from a sample
rs=np.random.default_rng(0); smp=np.concatenate([np.load(f)['X'][rs.choice(500000,20000,replace=False)] for f in files[::4]]).astype(np.float32); sd=smp.std(0); del smp
dn_guides=set()
for f in files:
    z=np.load(f); m=z['own']==D; dn_guides|=set(np.unique(z['guide'][m]).tolist())
dn_guides=sorted(dn_guides); print('DNM2 guides',dn_guides,flush=True)
GROUPS=['OR']+[f'DNM2_g{k+1}' for k in range(len(dn_guides))]+['NTC']; NG=len(GROUPS)
acc={}   # (variant) -> tile -> (G, NF) sums, counts
def add(key,tile,gid,vals):
    d=acc.setdefault(key,{})
    for t in np.unique(tile):
        m=tile==t
        for g in np.unique(gid[m]):
            mm=m&(gid==g); s=d.setdefault((t,g),[np.zeros(NF),0]); s[0]+=vals[mm].sum(0); s[1]+=mm.sum()
SELF=[np.zeros(NF),0,np.zeros(NF),0]; off=0; DIST=[]
for f in files:
    z=np.load(f); X=z['X']; own=z['own'].astype(int); guide=z['guide'].astype(int); tile=z['tile'].astype(int)+off; off+=int(z['tile'].max())+1
    k=~z['esame']; e=z['ego'][k]; a=z['alt'][k]; dist=z['edist'][k]
    ga=own[a]; sel=orm[ga]|ntc[ga]|(ga==D); e,a,ga,dist=e[sel],a[sel],ga[sel],dist[sel]
    grp=np.where(orm[ga],0,np.where(ntc[ga],NG-1,1+np.array([dn_guides.index(g) if g in dn_guides else 0 for g in guide[a]])))
    R=X[e].astype(np.float32)/sd; rtile=tile[e]
    add('all',rtile,grp,R)
    ctlr=orm[own[e]]|ntc[own[e]]; add('ctl_receivers',rtile[ctlr],grp[ctlr],R[ctlr])
    for lo,hi,nm in ((0,12,'<12um'),(12,25,'12-25um'),(25,1e9,'>25um')):
        mm=(dist>=lo)&(dist<hi); add('d'+nm,rtile[mm],grp[mm],R[mm])
    # own-cell profile: DNM2 cells vs OR cells (tile-centred X already)
    Xs=X.astype(np.float32)/sd; m1=own==D; m0=orm[own]
    SELF[0]+=Xs[m1].sum(0); SELF[1]+=m1.sum(); SELF[2]+=Xs[m0].sum(0); SELF[3]+=m0.sum()
    print(os.path.basename(f),f'[{time.time()-t0:.0f}s]',flush=True)
import pickle; pickle.dump(dict(acc=acc,SELF=SELF,GROUPS=GROUPS,names=names),open('/mnt/XVAL/dnm2_acc.pkl','wb')); print('saved')
