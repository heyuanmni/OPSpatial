"""vNext -- DECISIVE cross-lab replication test + per-gene hit list.

vn_shared.py showed Funk<->PERISCOPE-HeLa direction z=+5.9 in a common 30-feature basis, but on a
RAW contact-band neighbour mean with no degree control.  Both screens are clonal, so that z could
be the density/clone-size artefact reproducing across labs for a trivial reason (fitness -> clone
size -> local density -> neighbour morphology), not a real non-cell-autonomous signal.

This applies the SAME exact correction as vn_corrected.py -- partial the recipient's band-0 weighted
degree out of the (block-centred) shared-basis outcome before accumulation; degree is label-
invariant so the comparison stays valid -- and reports the replication z BEFORE and AFTER.  If z
collapses, the replication was the artefact.  If it survives, it dumps the per-gene table so the
top replicating genes can be annotated biologically.

usage:  vn_replhits.py [nperm]
"""
import os, sys, glob, time, re
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
from vn_shared import SHARED, NSH, prep

# --- DAPI + phalloidin are the ONLY two stains shared by Funk and PERISCOPE (tubulin is Funk-only;
#     ER/ConA/Mito/WGA are PERISCOPE-only).  vn_shared used DAPI intensity only; add the 14 shared
#     phalloidin (F-actin) intensity moments so the cross-screen readout spans BOTH shared channels.
_PH = []
for _fpre, _ppre in (('cell', 'Cells'), ('nucleus', 'Nuclei')):
    for _fs, _ps in (('phalloidin_mean', 'MeanIntensity'), ('phalloidin_std', 'StdIntensity'),
                     ('phalloidin_max', 'MaxIntensity'), ('phalloidin_int', 'IntegratedIntensity'),
                     ('phalloidin_lower_quartile', 'LowerQuartileIntensity'),
                     ('phalloidin_upper_quartile', 'UpperQuartileIntensity'),
                     ('phalloidin_mad', 'MADIntensity')):
        _PH.append((f'{_fpre}_{_fs}', f'{_ppre}_Intensity_{_ps}_Phalloidin'))
if '--phalloidin' in sys.argv:
    SHARED = list(SHARED) + _PH
    NSH = len(SHARED)

def partial(R, deg, code):
    """Block-centre R and deg by `code`, then partial deg (label-invariant) out of R. EXACT."""
    R = np.asarray(R, np.float64); deg = np.asarray(deg, np.float64).reshape(-1, 1)
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(M):
        return M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                              for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(deg)
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def funk_effect(part):
    import pyarrow.parquet as pq
    I = C.idx(); UG = I['UG'].astype(np.int64); NU = len(UG)
    fcols = [a for a, b in SHARED]
    U = np.zeros((NU, 1, NSH), np.float32); Wt = np.zeros((NU, 1)); t0 = time.time()
    for w in C.wells():
        b = np.load(f'{C.B14}/{w}.npz'); ci = b['cellidx'].astype(np.int64)
        t = pq.ParquetFile(f'{C.BYTILE}/{w}.parquet').read(columns=fcols)
        M = np.column_stack([t.column(c).to_numpy().astype(np.float64) for c in fcols])[ci]
        tile = b['tile'].astype(np.int64)
        R = prep(M, tile)
        ego, alt, band, bb = Q.edges(w)
        gid = bb['gid'].astype(np.int64); pat = bb['pat'].astype(np.int64)
        n = M.shape[0]
        deg = np.bincount(ego[band == 0], minlength=n).astype(np.float64)   # band-0 contact degree
        if part:
            R = partial(R, deg, tile)
        lo, hi = C.well_slice(w)
        k = (gid[ego] != gid[alt]) & (band == 0)
        gp = (pat[alt[k]] + lo).astype(np.int64)
        K.edge_accumulate(ego[k], gp, np.zeros(int(k.sum()), np.int64), np.ones(int(k.sum())),
                          np.ascontiguousarray(R), U, 1)
        Wt[:, 0] += np.bincount(gp, minlength=NU)
        C.log(f'   funk {w} part={part} [{time.time()-t0:.0f}s]')
    return U.reshape(NU, NSH), Wt[:, 0], UG, np.array(C.genes())


def pscope_effect(ds, part):
    pcols = [b for a, b in SHARED]
    files = sorted(glob.glob(f'/mnt/PERISCOPE/step19rich/prep/{ds}__*.npz'))
    genes = np.load(f'/mnt/PERISCOPE/vnext/perm_{ds}_marginal_block.npz',
                    allow_pickle=True)['genes'].astype(str)
    gidx = {g: i for i, g in enumerate(genes)}
    Us = []; Ws = []; LAB = []; t0 = time.time()
    for f in files:
        z = np.load(f, allow_pickle=True)
        fn = [str(x) for x in z['featnames']]; col = [fn.index(c) for c in pcols]
        M = np.asarray(z['feats'][:, col], np.float64)
        site = z['site'].astype(np.int64)
        us, sc = np.unique(site, return_inverse=True); sc = sc.astype(np.int64)
        R = prep(M, sc)
        cand, cd = z['cand'], z['cdist']; n, Kc = cand.shape
        guide = z['guide'].astype(np.int64); pat = z['patch'].astype(np.int64)
        npz_ = int(z['npatch'])
        ego = np.repeat(np.arange(n, dtype=np.int64), Kc); alt = cand.ravel().astype(np.int64)
        d = cd.ravel().astype(np.float64) * 0.3351
        inband = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < C.BANDS_UM[0][1])
        deg = np.bincount(ego[inband], minlength=n).astype(np.float64)
        if part:
            R = partial(R, deg, sc)
        m = inband & (guide[np.maximum(ego, 0)] != guide[np.maximum(alt, 0)])
        e2, a2 = ego[m], alt[m]
        U = np.zeros((npz_, 1, NSH), np.float32)
        K.edge_accumulate(e2, pat[a2], np.zeros(len(e2), np.int64), np.ones(len(e2)),
                          np.ascontiguousarray(R), U, 1)
        lab = np.zeros(npz_, np.int64); lab[pat] = [gidx[g] for g in z['gene'].astype(str)]
        Us.append(U.reshape(npz_, NSH)); Ws.append(np.bincount(pat[a2], minlength=npz_).astype(float))
        LAB.append(lab)
        C.log(f'   {ds} {os.path.basename(f)} part={part} [{time.time()-t0:.0f}s]')
    return np.vstack(Us), np.concatenate(Ws), np.concatenate(LAB), genes


def per_gene(U, W, lab, ng):
    S = np.zeros((ng, U.shape[1])); n = np.zeros(ng)
    K.patch_to_gene(lab, np.ascontiguousarray(U.astype(np.float64)), S)
    K.patch_to_gene_count(lab, W, n)
    return S / np.maximum(n, 1)[:, None], n


def repl(Ef, nf, gf, Ep, npp, gp, nperm, tag):
    from scipy.stats import spearmanr
    ip = {g: i for i, g in enumerate(gp)}
    sh = np.array([i for i, g in enumerate(gf) if nf[i] >= 50 and g in ip
                   and npp[ip[g]] >= 50 and not re.match(r'^OR\d+[A-Z]\d*$', g)
                   and 'nontargeting' not in g.lower()])
    jp = np.array([ip[gf[i]] for i in sh])
    A = Ef[sh] - Ef[sh].mean(0); B = Ep[jp] - Ep[jp].mean(0)
    na = np.maximum(np.linalg.norm(A, axis=1), 1e-12); nb = np.maximum(np.linalg.norm(B, axis=1), 1e-12)
    cos = np.einsum('ij,ij->i', A / na[:, None], B / nb[:, None])
    rng = np.random.default_rng(0)
    null = np.array([float(np.einsum('ij,ij->i', A / na[:, None],
                    (B / nb[:, None])[rng.permutation(len(cos))]).mean()) for _ in range(nperm)])
    z = float((cos.mean() - null.mean()) / max(null.std(), 1e-12))
    C.log(f'[repl {tag}] n={len(sh)} cos={cos.mean():+.4f} null={null.mean():+.4f}+-{null.std():.4f} '
          f'z={z:+.2f} magrho={spearmanr(na, nb).statistic:+.4f}')
    return dict(n=int(len(sh)), cosine=float(cos.mean()), null_mean=float(null.mean()),
                null_sd=float(null.std()), z=z,
                magnitude_spearman=float(spearmanr(na, nb).statistic)), sh, cos, na, nb


def main():
    nperm = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    hela_only = '--hela' in sys.argv
    PHT = '_phall' if '--phalloidin' in sys.argv else ''
    out = {'features': NSH, 'nperm': nperm, 'arms': {}}
    NGf = len(C.genes()); gnames = np.array(C.genes())
    parts = (True,) if hela_only else (False, True)
    dss = ('HeLa',) if hela_only else ('HeLa', 'A549')
    for part in parts:
        arm = 'degree_partialled' if part else 'raw'
        Uf, Wf, UGf, _ = funk_effect(part)           # patch-level U, lab=UGf (per-patch gene idx)
        Ef, nf = per_gene(Uf, Wf, UGf, NGf)          # -> gene-level
        for ds in dss:
            Up, Wp, labp, gp = pscope_effect(ds, part)
            Ep, npp = per_gene(Up, Wp, labp, len(gp))
            res, sh, cos, na, nb = repl(Ef, nf, gnames, Ep, npp, gp, nperm, f'{arm}/{ds}')
            out['arms'][f'{arm}/{ds}'] = res
            if ds == 'HeLa':
                order = np.argsort(-(cos * np.sqrt(na * nb)))   # replication score
                tbl = [dict(gene=str(gnames[sh[i]]), cosine=float(cos[i]),
                            funk_mag=float(na[i]), pscope_mag=float(nb[i]),
                            score=float(cos[i] * np.sqrt(na[i] * nb[i]))) for i in order[:80]]
                out[f'hela_top_{arm}'] = tbl
                if part:
                    ipd = {g: i for i, g in enumerate(np.array(C.genes()))}
                    np.savez(f'{C.VN}/replhits_hela_full{PHT}.npz',
                             genes=gnames[sh].astype(str), cosine=cos,
                             funk_mag=na, pscope_mag=nb,
                             Ef=Ef[sh], Ep=Ep[np.array([{g:i for i,g in enumerate(gp)}[gnames[j]] for j in sh])],
                             features=np.array([a for a,_ in SHARED]))
    C.jdump(out, f'{C.VN}/replhits{PHT}.json')
    C.log('[replhits] wrote replhits.json')


if __name__ == '__main__':
    main()
