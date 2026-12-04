"""vNext -- HIT-RESTRICTED cross-lab replication (two complementary tests).

The genome-wide direction cosine (vn_replhits) mixes 4800 genes, most with no neighbour effect at
all, so it under-states replication of the genes that matter.  This restricts to HITS, two ways the
user specified:

  A. SHARED-CHANNEL DIRECTION, for genes that are a hit ON THE SHARED CHANNELS (DAPI and/or
     phalloidin).  DAPI + phalloidin are the only two stains both screens share (Funk also has
     tubulin; PERISCOPE also has ER/ConA/Mito/WGA), so a Funk hit whose neighbour effect lives in
     tubulin physically cannot replicate and is not counted against the method.  Funk shared-channel
     significance is a clone-size-stratified, degree-partialled permutation z on the 44 shared
     features (16 AreaShape + 14 DAPI + 14 phalloidin), grouped into DAPI and phalloidin blocks.
     Direction = per-gene cosine between the Funk and PERISCOPE-HeLa 44-d effect vectors.

  B. NATIVE-CHANNEL MAGNITUDE, for ALL Funk hits.  Each dataset is scored on its OWN full channel
     set (Funk 40 X40_total PCs; PERISCOPE its own 40 PCs); the bases are not comparable so only
     magnitude is tested: do Funk-hit genes carry elevated neighbour-effect |z| in PERISCOPE?

usage:  vn_hitrepl.py --phalloidin [nperm]
"""
import os, sys, time, re
import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K
from vn_fitness import patch_cells
import vn_replhits as VR            # honours --phalloidin at import -> VR.SHARED is 44 long

NPERM = int([a for a in sys.argv if a.isdigit()][0]) if any(a.isdigit() for a in sys.argv) else 200


def funk_shared_z():
    """Per-gene clone-size-stratified, degree-partialled permutation z on the 44 shared features."""
    assert VR.NSH == 44, f'expected 44 shared features, got {VR.NSH} (pass --phalloidin)'
    feats = np.array([a for a, _ in VR.SHARED])
    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    Up, Wp, _, _ = VR.funk_effect(True)                 # patch-level, degree-partialled (NU,44)
    Up = np.ascontiguousarray(Up.astype(np.float64))
    NG = len(C.genes()); NU = len(UG)
    pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])

    def stat(lab):
        S = np.zeros((NG, 44)); n = np.zeros(NG)
        K.patch_to_gene(lab, Up, S); K.patch_to_gene_count(lab, Wp, n)
        return S / np.maximum(n, 1)[:, None]
    obs = stat(UG)
    base = np.argsort(strat, kind='stable'); rng = np.random.default_rng(C.SEED_PERM_STRAT + 77)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs); t0 = time.time()
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(UG); lp[base] = UG[o]
        e = stat(lp); acc += e; acc2 += e * e
        if (i + 1) % 50 == 0: C.log(f'   funk-shared perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
    mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
    Z = (obs - mu) / sd
    return Z, feats, np.array(C.genes())


def block_absz(Z, feats, key):
    idx = np.array([i for i, f in enumerate(feats) if key in f])
    return np.max(np.abs(Z[:, idx]), axis=1), len(idx)


def main():
    out = {'nperm': NPERM}
    Zf, feats, gf = funk_shared_z()
    np.savez(f'{C.VN}/funk_shared_z.npz', Z=Zf, feats=feats, genes=gf)
    dapi_z, nd = block_absz(Zf, feats, 'dapi')
    phal_z, npx = block_absz(Zf, feats, 'phalloidin')
    shp = np.array([i for i, f in enumerate(feats) if any(k in f for k in
        ['eccentricity','solidity','compactness','extent','major_axis','minor_axis','perimeter'])])
    shape_z = np.max(np.abs(Zf[:, shp]), axis=1)
    # per-block bonferroni over that block's features, two-sided
    from scipy.stats import norm
    thr_d = norm.isf(0.025 / nd); thr_p = norm.isf(0.025 / npx)
    C.log(f'[hitrepl] block thresholds  DAPI z>{thr_d:.2f} ({nd} feat)  phalloidin z>{thr_p:.2f} ({npx} feat)')

    # ---- direction from the shared-basis per-gene vectors (degree-partialled both sides) ----
    z = np.load(f'{C.VN}/replhits_hela_full_phall.npz', allow_pickle=True)
    gsh = z['genes'].astype(str); cos = z['cosine']
    gi = {g: i for i, g in enumerate(gf)}
    keep = np.array([i for i, g in enumerate(gsh) if g in gi])       # genes present in both
    gsh = gsh[keep]; cos = cos[keep]
    dz = dapi_z[[gi[g] for g in gsh]]; pz = phal_z[[gi[g] for g in gsh]]

    def cos_stat(mask, label):
        c = cos[mask]
        if len(c) < 5:
            out['A_direction'][label] = {'n': int(len(c)), 'note': 'too few'}; return
        rng = np.random.default_rng(1)
        null = np.array([cos[rng.permutation(len(cos))][:len(c)].mean() for _ in range(2000)])
        zz = (c.mean() - null.mean()) / max(null.std(), 1e-12)
        out['A_direction'][label] = {'n': int(len(c)), 'mean_cosine': float(c.mean()),
            'frac_positive': float((c > 0).mean()), 'null_mean': float(null.mean()),
            'null_sd': float(null.std()), 'z': float(zz)}
        C.log(f'   A[{label:18s}] n={len(c):4d} cos={c.mean():+.3f} pos={100*(c>0).mean():.0f}% z={zz:+.2f}')

    out['A_direction'] = {}
    cos_stat(np.ones(len(cos), bool), 'all_shared_genes')
    cos_stat(dz > thr_d, 'DAPI_hit')
    cos_stat(pz > thr_p, 'phalloidin_hit')
    cos_stat((dz > thr_d) & (pz > thr_p), 'DAPI_AND_phalloidin_hit')
    cos_stat((dz > thr_d) | (pz > thr_p), 'DAPI_OR_phalloidin_hit')

    # ---- B: native-channel magnitude, all Funk hits --------------------------------------
    cf = np.load('/mnt/SPATIAL/vnext/perm/hard_clone_marginal_corrected.npz', allow_pickle=True)
    Zc = cf['Z'].reshape(len(cf['Z']), C.NB, C.NCH)
    fmax = np.max(np.abs(Zc[:, :, :C.NPC]), axis=(1, 2))     # phenotype channels, Funk native
    fgenes = np.array(C.genes())
    ph = np.load('/mnt/PERISCOPE/vnext/perm_HeLa_marginal_block.npz', allow_pickle=True)
    pgenes = ph['genes'].astype(str); Zp = ph['Z'].reshape(len(pgenes), C.NB, C.NCH)
    pmax = np.max(np.abs(Zp[:, :, :C.NPC]), axis=(1, 2))
    pim = {g: i for i, g in enumerate(pgenes)}
    thr = C.bonf_z(cf) if hasattr(C, 'bonf_z') else 5.3777
    both = np.array([i for i, g in enumerate(fgenes) if g in pim
                     and not re.match(r'^OR\d+', g) and 'nontarget' not in g.lower()])
    hit = fmax[both] > thr
    pv = pmax[[pim[fgenes[i]] for i in both]]
    u = mannwhitneyu(pv[hit], pv[~hit], alternative='greater')
    rb = 2 * u.statistic / (hit.sum() * (~hit).sum()) - 1
    out['B_magnitude_native'] = {'funk_hit_thr': float(thr), 'n_funk_hit': int(hit.sum()),
        'n_matched': int(len(both)), 'perisc_maxz_median_hit': float(np.median(pv[hit])),
        'perisc_maxz_median_nonhit': float(np.median(pv[~hit])),
        'mwu_p': float(u.pvalue), 'rank_biserial': float(rb),
        'magnitude_spearman_all_matched': float(spearmanr(fmax[both], pv).statistic),
        'note': 'PERISCOPE side uses the on-disk marginal_block (naive) estimator; Funk side is corrected.'}
    C.log(f"[hitrepl] B: {int(hit.sum())} Funk hits, PERISCOPE |z| median {np.median(pv[hit]):.2f} "
          f"(hit) vs {np.median(pv[~hit]):.2f} (non-hit)  MWU p={u.pvalue:.1e} rb={rb:+.3f}")
    C.jdump(out, f'{C.VN}/hitrepl.json')
    C.log('[hitrepl] wrote hitrepl.json')


if __name__ == '__main__':
    main()
