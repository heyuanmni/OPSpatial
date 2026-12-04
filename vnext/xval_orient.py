"""Nuclear vs cell-mask orientation: agreement, nematic order C(r), defects vs shuffle, alignment to contacts,
and dependence on density.  Reuses vn_topology.calibrate/tile_defects (bbox-aspect cosine calibration per well)."""
import sys, os, glob, json, time, numpy as np, pyarrow.parquet as pq
from scipy.spatial import Delaunay, cKDTree
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_topology as T
SP='/mnt/SPATIAL'; PX=T.PX
EDGES=np.array([0,8,14,20,30,45,65,90,140])
def asp(t,p): return np.log(((t[p+'bounds_2']-t[p+'bounds_0']+1).clip(lower=1)/(t[p+'bounds_3']-t[p+'bounds_1']+1).clip(lower=1)).to_numpy())
def proc(w):
    rng=np.random.default_rng(1)
    b=np.load(f'{SP}/step14/base/{w}.npz'); ci=b['cellidx']; tile=b['tile']; dens=b['Z'][:,1]
    cols=['nucleus_orientation','nucleus_eccentricity','cell_orientation','cell_eccentricity','cell_i','cell_j',
          'bounds_0','bounds_1','bounds_2','bounds_3','cell_bounds_0','cell_bounds_1','cell_bounds_2','cell_bounds_3']
    t=pq.ParquetFile(f'{SP}/bytile/{w}.parquet').read(columns=cols).to_pandas()
    out={'well':w}; TH={}; WG={}
    for k,p,zc,ec in (('n','','nucleus_orientation','nucleus_eccentricity'),('c','cell_','cell_orientation','cell_eccentricity')):
        z=t[zc].to_numpy(); e=t[ec].to_numpy(); s,z0,a,rms=T.calibrate(z,asp(t,p),e)
        out[k+'_cal']=[s,z0,a,rms]; TH[k]=(s*(z-z0))[ci]; e=e[ci]; WG[k]=np.argsort(np.argsort(e))/(len(e)-1.0)
    xy=np.column_stack([t.cell_j.to_numpy()[ci],t.cell_i.to_numpy()[ci]])*PX
    out['n_cells']=len(ci)
    d=TH['c']-TH['n']; el=(WG['n']>.6)&(WG['c']>.6)
    out['agree_cos2']=float(np.mean(np.cos(2*d[el]))); out['agree_cos2_all']=float(np.mean(np.cos(2*d)))
    out['ecc_spearman']=float(np.corrcoef(WG['n'],WG['c'])[0,1])
    C={k:np.zeros(len(EDGES)-1) for k in 'nc'}; Cn={k:np.zeros(len(EDGES)-1) for k in 'nc'}
    CX=np.zeros(len(EDGES)-1); res={k:dict(real=[0,0],shuf=[0,0],cells=0,al=[],bp=[],bm=[]) for k in 'nc'}
    S_all={k:np.zeros(len(ci)) for k in 'nc'}
    for tl in np.unique(tile):
        kk=np.where(tile==tl)[0]
        if len(kk)<80: continue
        P=xy[kk]; tr=cKDTree(P); pr=tr.query_pairs(140,output_type='ndarray')
        dd=np.hypot(*(P[pr[:,0]]-P[pr[:,1]]).T); bi=np.digitize(dd,EDGES)-1; ok=(bi>=0)&(bi<len(EDGES)-1)
        for k in 'nc':
            th=TH[k][kk]; w_=WG[k][kk]; m=ok&(w_[pr[:,0]]>.6)&(w_[pr[:,1]]>.6)
            cs=np.cos(2*(th[pr[:,0]]-th[pr[:,1]]))
            C[k]+=np.bincount(bi[m],weights=cs[m],minlength=len(EDGES)-1)[:len(EDGES)-1]; Cn[k]+=np.bincount(bi[m],minlength=len(EDGES)-1)[:len(EDGES)-1]
            dp,ch,S=T.tile_defects(P,th,w_); S_all[k][kk]=S
            for c,i in ((1,0),(-1,1)): res[k]['real'][i]+=int((np.sign(ch)==c).sum())
            _,chs,_=T.tile_defects(P,th,w_,rng,shuffle=True)
            for c,i in ((1,0),(-1,1)): res[k]['shuf'][i]+=int((np.sign(chs)==c).sum())
            res[k]['cells']+=len(kk)
            tri=Delaunay(P); ptr,ind=tri.vertex_neighbor_vertices; elg=w_>.6
            ii=np.repeat(np.arange(len(P)),np.diff(ptr)); jj=ind; sel=elg[ii]&elg[jj]&(np.hypot(*(P[ii]-P[jj]).T)<30)
            ii,jj=ii[sel],jj[sel]
            if len(ii)>20:
                bond=np.arctan2(P[jj,1]-P[ii,1],P[jj,0]-P[ii,0])
                res[k]['bp'].append(np.mean(np.cos(2*th[ii]+2*bond))); res[k]['bm'].append(np.mean(np.cos(2*th[ii]-2*bond)))
                res[k]['al'].append(np.mean(np.cos(2*(th[ii]-th[jj]))))
    for k in 'nc':
        out['C_'+k]=(C[k]/np.maximum(Cn[k],1)).tolist(); r=res[k]
        out['def_'+k]=dict(real=r['real'],shuf=r['shuf'],cells=r['cells'],bond_pos=float(np.mean(r['bp'])),bond_neg=float(np.mean(r['bm'])),align=float(np.mean(r['al'])))
        # order vs density: within-tile-centred correlation of smoothed order S with density
        S=S_all[k]; dc=dens-np.array([dens[tile==x].mean() for x in tile[:0]]) if False else dens
        tt=tile; ut,inv=np.unique(tt,return_inverse=True); cnt=np.bincount(inv)
        dcen=dens-(np.bincount(inv,weights=dens)/cnt)[inv]; scen=S-(np.bincount(inv,weights=S)/cnt)[inv]
        out['S_vs_density_'+k]=float(np.corrcoef(dcen,scen)[0,1])
        qs=np.quantile(dcen,[1/3,2/3]); g=np.digitize(dcen,qs)
        out['S_by_density_tertile_'+k]=[float(S[g==i].mean()) for i in range(3)]
        out['ecc_by_density_tertile_'+k]=[float(WG[k][g==i].mean()) for i in range(3)]
    return out
if __name__=='__main__':
    ws=sorted(os.path.basename(f)[:-8] for f in glob.glob(f'{SP}/bytile/*.parquet')); ws=ws[::max(1,len(ws)//8)][:8]
    with ProcessPoolExecutor(8) as ex: R=list(ex.map(proc,ws))
    json.dump(R,open('/mnt/XVAL/orient.json','w'),indent=1)
    m=lambda key: np.mean([r[key] for r in R],0)
    print('wells',len(R),'cells',sum(r['n_cells'] for r in R))
    for k,n in (('n','nucleus'),('c','cell mask')):
        cal=np.mean([r[k+'_cal'] for r in R],0); print(f'{n}: cal s={cal[0]:.3f} z0={cal[1]:.3f} amp={cal[2]:.3f} rms={cal[3]:.4f}')
    print('agreement cos2(theta_cell - theta_nuc): elongated %.3f, all %.3f ; eccentricity rank corr %.3f'%(m('agree_cos2'),m('agree_cos2_all'),m('ecc_spearman')))
    print('C(r) bins um',list(EDGES*1.0)); 
    for k,n in (('n','nucleus'),('c','cell')): print(' ',n,np.round(m('C_'+k),3).tolist())
    for k,n in (('n','nucleus'),('c','cell')):
        d=[r['def_'+k] for r in R]; rl=np.sum([x['real'] for x in d],0); sh=np.sum([x['shuf'] for x in d],0); nc=sum(x['cells'] for x in d)
        print(f'{n}: defects/1000 cells real +1/2 {1000*rl[0]/nc:.2f} -1/2 {1000*rl[1]/nc:.2f}; shuffled {1000*sh[0]/nc:.2f} {1000*sh[1]/nc:.2f}; real/shuf {rl.sum()/sh.sum():.2f}; contact alignment {np.mean([x["align"] for x in d]):.3f}; bond +/- {np.mean([x["bond_pos"] for x in d]):+.3f} {np.mean([x["bond_neg"] for x in d]):+.3f}')
        print(f'   order S vs density r={m("S_vs_density_"+k):+.3f}; S by density tertile {np.round(m("S_by_density_tertile_"+k),3).tolist()}; elongation rank by tertile {np.round(m("ecc_by_density_tertile_"+k),3).tolist()}')
