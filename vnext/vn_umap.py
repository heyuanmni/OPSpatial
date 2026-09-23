"""vNext -- single-cell UMAPs: how spatial features organise cells vs autonomous features.

For a subsample of single cells we build three feature representations and embed each with UMAP:
  autonomous  = the cell's own intrinsic phenotype (X40_total, 40 PCs)
  spatial     = the cell's neighbourhood: geometry channels (10) + the mean X40_total of its
                contact-band neighbours (40) + local weighted degree and same-guide neighbour
                fraction (2)   -> what surrounds the cell
  combined    = autonomous (+) spatial

Colourings: (i) the cell's dominant autonomous axis (X40_total PC1), (ii) local density (degree),
(iii) same-guide neighbour fraction (clonality). The question: does the spatial representation carry
structure, and is it the SAME structure as autonomous (i.e. clonal leakage) or different (genuine
microenvironment) ?

usage: vn_umap.py [n_target] [ncells_per_well]
"""
import os, sys, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

NTARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 45000
PERWELL = int(sys.argv[2]) if len(sys.argv) > 2 else 3600

def gather():
    wells = C.wells()
    rng = np.random.default_rng(11)
    keep = wells[::3]                                    # ~15 wells spread across plates
    A=[]; S=[]; C1=[]; C2=[]; C3=[]; GENE=[]; t0=time.time()
    for w in keep:
        pt = np.load(f'{C.VN}/pc_total/{w}.npz'); X = pt['X40T'].astype(np.float32); G = pt['GEOF'].astype(np.float32)
        b = np.load(f'{C.B14}/{w}.npz'); cand=b['cand']; cd=b['cdist']; gid=b['gid'].astype(np.int64)
        n, Kk = cand.shape
        ego = np.repeat(np.arange(n), Kk); alt = cand.ravel().astype(np.int64)
        d = cd.ravel().astype(np.float64) * C.PX_UM
        m = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < C.BANDS_UM[0][1])
        e, a = ego[m], alt[m]
        deg = np.bincount(e, minlength=n).astype(np.float32)
        # neighbour-mean X40T
        nm = np.zeros((n, X.shape[1]), np.float64)
        np.add.at(nm, e, X[a]); nm /= np.maximum(deg, 1)[:, None]
        same = np.bincount(e, weights=(gid[e]==gid[a]).astype(float), minlength=n) / np.maximum(deg,1)
        spatial = np.column_stack([G, nm.astype(np.float32), deg, same.astype(np.float32)])
        # subsample cells with >=1 contact neighbour
        idx = np.where(deg >= 1)[0]
        if len(idx) > PERWELL: idx = rng.choice(idx, PERWELL, replace=False)
        A.append(X[idx]); S.append(spatial[idx]); C1.append(X[idx,0]); C2.append(deg[idx]); C3.append(same[idx])
        GENE.append(gid[idx])
        C.log(f'   gather {w}: {len(idx)} cells [{time.time()-t0:.0f}s]')
    A=np.vstack(A); S=np.vstack(S)
    c1=np.concatenate(C1); c2=np.concatenate(C2); c3=np.concatenate(C3); gene=np.concatenate(GENE)
    if len(A) > NTARGET:
        sel = np.random.default_rng(7).choice(len(A), NTARGET, replace=False)
        A,S,c1,c2,c3,gene = A[sel],S[sel],c1[sel],c2[sel],c3[sel],gene[sel]
    return A, S, c1, c2, c3, gene

def main():
    import umap
    from sklearn.preprocessing import StandardScaler
    A, S, c1, deg, same, gene = gather()
    C.log(f'[umap] gathered {len(A)} cells; A={A.shape} S={S.shape}')
    reps = {'autonomous': StandardScaler().fit_transform(A),
            'spatial':    StandardScaler().fit_transform(S),
            'combined':   StandardScaler().fit_transform(np.column_stack([A, S]))}
    emb = {}
    for name, M in reps.items():
        t0=time.time()
        u = umap.UMAP(n_neighbors=30, min_dist=0.3, metric='euclidean', random_state=17, n_jobs=8)
        emb[name] = u.fit_transform(M).astype(np.float32)
        C.log(f'[umap] {name} embedded {M.shape} [{time.time()-t0:.0f}s]')
    np.savez(f'{C.VN}/umap_embeddings.npz',
             autonomous=emb['autonomous'], spatial=emb['spatial'], combined=emb['combined'],
             color_pc1=c1.astype(np.float32), color_degree=deg.astype(np.float32),
             color_clonality=same.astype(np.float32), gene=gene.astype(np.int64))
    C.log('[umap] wrote umap_embeddings.npz')

if __name__ == '__main__':
    main()
