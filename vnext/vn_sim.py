"""vNext -- synthetic generator and benchmark.

Ground truth is known here, which is the only place any of these estimators can actually be
checked.  The generator produces, all configurable:

  * randomized perturbation assignment (the design OPS actually has)
  * clonal expansion on a CONTINUUM, from every cell its own founder (well mixed) to large clones
  * known autonomous effects alpha_g and known spillover beta_g with distance decay
  * null genes with exactly zero spillover
  * fitness effects that change clone size (the confound that breaks the baseline's geometry null)
  * geometry-mediated effects (a gene that acts only by changing local density)
  * multiple simultaneous donor exposures, so marginal and joint estimators genuinely differ
  * technical tile/well offsets

Benchmarks (`--bench`): effect sign and distance-profile recovery; bias/RMSE of marginal vs joint;
false-positive rate with no spillover; hard-clone vs adaptive across the clonality continuum;
degeneration to the ordinary cell-level estimator when well mixed; shortcut leakage under
cell-level vs patch-level splitting; robustness to a misspecified kernel.

usage:  vn_sim.py --bench [outdir]
        vn_sim.py --one   [clonality]
"""
import os, sys, json, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K

BANDS = C.BANDS_UM
NB = len(BANDS)
RLINK = 15.9375            # same contact/link radius the real pipeline uses


# ------------------------------------------------------------------ generator
def simulate(seed=C.SEED_SIM, ngene=60, nwell=2, ntile=9, tile_um=320.0,
             nfounder=260, clonality=1.0, mean_clone=7.0, nch=6, clone_sd=0.32,
             spill=0.6, decay=(1.0, 0.35, 0.10), frac_null=0.5,
             fitness=0.5, geom_mediated=0.3, tile_sd=0.4, noise=1.0,
             alpha_sd=0.5, kernel='bands'):
    """Returns a dict describing one synthetic screen with known ground truth.

    `clonality` in [0,1] interpolates between one cell per founder (well mixed) and clones of
    mean size `mean_clone`.  `spill` scales the true spillover; `frac_null` of genes have none.
    """
    rng = np.random.default_rng(seed)
    # ---- ground truth per gene ----------------------------------------------------------
    alpha = rng.standard_normal((ngene, nch)) * alpha_sd
    is_null = rng.random(ngene) < frac_null
    beta = rng.standard_normal((ngene, nch)) * spill
    beta[is_null] = 0.0
    fit = np.ones(ngene) + rng.standard_normal(ngene) * fitness     # clone-size multiplier
    fit = np.clip(fit, 0.25, 3.0)
    gmed = np.zeros(ngene)                                          # geometry-mediated strength
    gm_idx = rng.choice(ngene, max(1, int(0.1 * ngene)), replace=False)
    gmed[gm_idx] = geom_mediated

    XY = []; gene = []; founder = []; tile = []; well = []
    fid = 0
    for w in range(nwell):
        for t in range(ntile):
            nf = nfounder
            g = rng.integers(0, ngene, nf)                          # RANDOMIZED assignment
            for k in range(nf):
                lam = 1.0 + (mean_clone - 1.0) * clonality * fit[g[k]]
                nc = 1 + rng.poisson(max(lam - 1.0, 0.0))
                cx, cy = rng.random(2) * tile_um
                if nc == 1:
                    px, py = np.array([cx]), np.array([cy])
                else:
                    sd = RLINK * clone_sd
                    px = cx + rng.standard_normal(nc) * sd
                    py = cy + rng.standard_normal(nc) * sd
                px = np.clip(px, 0, tile_um); py = np.clip(py, 0, tile_um)
                XY.append(np.column_stack([px, py]))
                gene.append(np.full(nc, g[k])); founder.append(np.full(nc, fid))
                tile.append(np.full(nc, w * ntile + t)); well.append(np.full(nc, w))
                fid += 1
    XY = np.vstack(XY); gene = np.concatenate(gene); founder = np.concatenate(founder)
    tile = np.concatenate(tile); well = np.concatenate(well)
    n = len(gene)

    # ---- graph ---------------------------------------------------------------------------
    tree = cKDTree(XY)
    pairs = tree.query_pairs(BANDS[-1][1], output_type='ndarray')
    # symmetrise to directed
    ii = np.concatenate([pairs[:, 0], pairs[:, 1]])
    jj = np.concatenate([pairs[:, 1], pairs[:, 0]])
    same_tile = tile[ii] == tile[jj]
    ii, jj = ii[same_tile], jj[same_tile]
    d = np.linalg.norm(XY[ii] - XY[jj], axis=1)
    band = C.banded(d)
    m = band >= 0
    ii, jj, d, band = ii[m], jj[m], d[m], band[m].astype(np.int64)

    # ---- clone patches, EXACTLY as s12_patch does: same-guide within RLINK ---------------
    pm = (d <= RLINK) & (gene[ii] == gene[jj])
    Gr = coo_matrix((np.ones(pm.sum()), (ii[pm], jj[pm])), shape=(n, n))
    npatch, patch = connected_components(Gr, directed=False)

    # ---- outcome -------------------------------------------------------------------------
    dec = np.array(decay if kernel == 'bands' else
                   [np.exp(-BANDS[b][0] / 12.0) for b in range(NB)])
    Y = alpha[gene].copy()
    Y += rng.standard_normal((len(np.unique(tile)), nch))[tile] * tile_sd   # technical tile effect
    # true spillover: sum over neighbours, decaying with band
    for b in range(NB):
        s = band == b
        np.add.at(Y, ii[s], beta[gene[jj[s]]] * dec[b])
    # geometry-mediated path: a dense neighbourhood shifts phenotype, and some genes act by
    # changing density rather than by signalling
    deg = np.bincount(ii[band == 0], minlength=n).astype(float)
    dens = (deg - deg.mean()) / (deg.std() or 1.0)
    Y += dens[:, None] * 0.25
    for b in range(NB):
        s = band == b
        np.add.at(Y, ii[s], (gmed[gene[jj[s]]] * dec[b])[:, None] * np.ones(nch) * 0.5)
    Y += rng.standard_normal((n, nch)) * noise

    b0 = band == 0
    sg_contact = float((gene[ii[b0]] == gene[jj[b0]]).mean()) if b0.any() else 0.0
    return dict(sg_contact=sg_contact,
                XY=XY, gene=gene, founder=founder, patch=patch, npatch=npatch, tile=tile,
                well=well, Y=Y, ii=ii, jj=jj, d=d, band=band, n=n, ngene=ngene, nch=nch,
                alpha=alpha, beta=beta, decay=dec, is_null=is_null, fit=fit, gmed=gmed,
                deg=deg, clonality=clonality)


# ------------------------------------------------------------------ estimators
def make_q(S, mode, qtab=None):
    ii, jj = S['ii'], S['jj']
    same_g = S['gene'][ii] == S['gene'][jj]
    same_p = S['patch'][ii] == S['patch'][jj]
    if mode == 'none':
        return np.ones(len(ii))
    if mode == 'hard_clone':
        return (~same_g).astype(float)
    if mode == 'known_lineage':
        return (S['founder'][ii] != S['founder'][jj]).astype(float)
    if mode == 'patch':
        return (~same_p).astype(float)
    if mode == 'adaptive':
        q = np.ones(len(ii)); q[same_p] = 0.0
        m = same_g & ~same_p
        q[m] = qtab if np.isscalar(qtab) else 0.0
        return q
    raise ValueError(mode)


def centre(S, Y):
    """Within-tile centring, matching the block the permutation shuffles within."""
    t = S['tile']; nt = t.max() + 1
    cnt = np.maximum(np.bincount(t, minlength=nt), 1)
    mu = np.stack([np.bincount(t, weights=Y[:, c], minlength=nt) for c in range(Y.shape[1])], 1)
    return Y - (mu / cnt[:, None])[t]


def patch_stats(S, q, Rc):
    """U[patch, band, ch] and W[patch, band] -- the sufficient statistics a draw re-aggregates."""
    NU = S['npatch']; nch = Rc.shape[1]
    U = np.zeros((NU, NB, nch)); W = np.zeros((NU, NB))
    k = q > 0
    dp = S['patch'][S['jj']][k]; bb = S['band'][k]; qq = q[k]; eg = S['ii'][k]
    K.edge_accumulate(eg.astype(np.int64), dp.astype(np.int64), bb.astype(np.int64), qq,
                      np.ascontiguousarray(Rc), U, NB)
    for b in range(NB):
        m = bb == b
        W[:, b] += np.bincount(dp[m], weights=qq[m], minlength=NU)
    return U, W


def est_marginal(S, U, W, lab):
    ng = S['ngene']; nch = U.shape[2]
    num = np.zeros((ng, NB * nch)); den = np.zeros((ng, NB))
    K.patch_to_gene(lab, U.reshape(len(lab), -1), num)
    for b in range(NB):
        K.patch_to_gene_count(lab, W[:, b], den[:, b])
    return (num.reshape(ng, NB, nch) / np.maximum(den, 1)[:, :, None])


def build_design(S, q, lab):
    """Sparse exposure CSR with columns (gene, band)."""
    ng = S['ngene']; P = ng * NB
    k = q > 0
    rows = S['ii'][k]
    cols = lab[S['patch'][S['jj']][k]] * NB + S['band'][k]
    key = rows.astype(np.int64) * P + cols
    o = np.argsort(key, kind='stable'); key, v = key[o], q[k][o]
    first = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    data = np.add.reduceat(v, first); ukey = key[first]
    r = (ukey // P).astype(np.int64); c = (ukey % P).astype(np.int32)
    ip = np.zeros(S['n'] + 1, np.int64)
    np.cumsum(np.bincount(r, minlength=S['n']), out=ip[1:])
    return ip, c, data, P


def est_joint(S, q, lab, Rc, lam_r=1.0, lam_b=0.0):
    ip, c, data, P = build_design(S, q, lab)
    nch = Rc.shape[1]
    G = np.zeros((P, P)); XtR = np.zeros((P, nch))
    one = np.ones(S['n'])
    K.csr_gram_upper(ip, c, data, one, G); K.symmetrise(G)
    K.csr_cross(ip, c, data, one, np.ascontiguousarray(Rc), XtR)
    # tile centring correction on the exposure side
    t = S['tile']; nt = t.max() + 1
    rows = np.repeat(np.arange(S['n']), np.diff(ip))
    key = t[rows].astype(np.int64) * P + c
    o = np.argsort(key, kind='stable'); ks, ds = key[o], data[o]
    f = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
    Sv = np.add.reduceat(ds, f); Sk = ks[f]
    Sr = (Sk // P).astype(np.int64); Sc = (Sk % P).astype(np.int32)
    cnt = np.maximum(np.bincount(t, minlength=nt), 1).astype(float)
    sip = np.zeros(nt + 1, np.int64); np.cumsum(np.bincount(Sr, minlength=nt), out=sip[1:])
    K.csr_gram_upper(sip, Sc, Sv, -1.0 / cnt, G); K.symmetrise(G)
    scale = np.mean(np.diag(G)) or 1.0
    A = G + lam_r * scale * np.eye(P)
    L = np.array([[1., -1, 0], [-1, 2, -1], [0, -1, 1]]) * lam_b * scale
    for b1 in range(NB):
        for b2 in range(NB):
            if L[b1, b2]:
                idx = np.arange(S['ngene']) * NB
                A[idx + b1, idx + b2] += L[b1, b2]
    return np.linalg.solve(A, XtR).reshape(S['ngene'], NB, nch)


def fitness_strata(S, lab, blk):
    """tile x gene-cell-count quartile, mirroring s20_strat.py's stratification."""
    ps = np.bincount(S['patch'], minlength=S['npatch']).astype(float)
    gc = np.bincount(lab, weights=ps, minlength=S['ngene'])
    ok = gc > 0
    q = np.zeros(S['ngene'], np.int64)
    q[ok] = np.digitize(np.log1p(gc[ok]), np.quantile(np.log1p(gc[ok]), [.25, .5, .75]))
    return blk * 4 + q[lab]


def permute(lab_patch, block_patch, rng):
    base = np.argsort(block_patch, kind='stable')
    key = block_patch * (1 << 22) + (rng.random(len(lab_patch)) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable')
    out = np.empty_like(lab_patch); out[base] = lab_patch[o]
    return out


def patch_labels(S):
    """patch -> gene, and patch -> tile block."""
    ng = np.zeros(S['npatch'], np.int64); bl = np.zeros(S['npatch'], np.int64)
    ng[S['patch']] = S['gene']; bl[S['patch']] = S['tile']
    return ng, bl


# ------------------------------------------------------------------ benchmark harness
def zscores(S, q, Rc, estimator='marginal', nperm=100, seed=7, lam_r=1.0, lam_b=0.0,
            null='block'):
    lab, blk = patch_labels(S)
    if null == 'stratified':
        blk = fitness_strata(S, lab, blk)
    rng = np.random.default_rng(seed)
    if estimator == 'marginal':
        U, W = patch_stats(S, q, Rc)
        f = lambda L: est_marginal(S, U, W, L)
    else:
        f = lambda L: est_joint(S, q, L, Rc, lam_r, lam_b)
    obs = f(lab)
    acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
    for _ in range(nperm):
        e = f(permute(lab, blk, rng))
        acc += e; acc2 += e * e
    mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
    return (obs - mu) / sd, obs


def _summarise(Z, S, zb):
    """Call rate among null genes (false positives) and among true senders (power)."""
    a = np.abs(Z).max(axis=(1, 2))
    nullg = S['is_null']; realg = ~nullg
    return dict(fpr=float((a[nullg] > zb).mean()), power=float((a[realg] > zb).mean()))


def bench(outdir, quick=False):
    os.makedirs(outdir, exist_ok=True)
    res = {}
    t0 = time.time()
    nperm = 60 if quick else 120
    zb = 3.5          # fixed working threshold for the synthetic benchmark

    # ---- 1. recovery of sign and distance profile -------------------------------------
    S = simulate(clonality=1.0)
    Rc = centre(S, S['Y'])
    q = make_q(S, 'hard_clone')
    U, W = patch_stats(S, q, Rc)
    lab, blk = patch_labels(S)
    est = est_marginal(S, U, W, lab)
    real = ~S['is_null']
    prof = []
    for b in range(NB):
        r = np.corrcoef(est[real, b].ravel(), S['beta'][real].ravel())[0, 1]
        prof.append(float(r))
    sgn = float((np.sign(est[real, 0]) == np.sign(S['beta'][real])).mean())
    res['recovery'] = dict(corr_by_band=prof, true_decay=[float(x) for x in S['decay']],
                           sign_agreement_contact=sgn, n_cells=int(S['n']),
                           note='corr(estimated, true beta) must fall across bands as the true '
                                'kernel decays')
    C.log(f'[sim] recovery corr by band {np.round(prof,3)} sign {sgn:.3f} [{time.time()-t0:.0f}s]')

    # ---- 2. marginal vs joint under co-exposure ---------------------------------------
    jb = est_joint(S, q, lab, Rc, lam_r=1e-3)
    def br(e):
        sc = np.sum(e[real, 0] * S['beta'][real]) / max(np.sum(e[real, 0] ** 2), 1e-12)
        r = sc * e[real, 0] - S['beta'][real]
        return dict(rmse=float(np.sqrt((r ** 2).mean())),
                    corr=float(np.corrcoef(e[real, 0].ravel(), S['beta'][real].ravel())[0, 1]))
    res['marginal_vs_joint'] = dict(marginal=br(est), joint=br(jb))
    C.log(f"[sim] marginal {res['marginal_vs_joint']['marginal']}  "
          f"joint {res['marginal_vs_joint']['joint']}")

    # ---- 3. false-positive rate with NO spillover -------------------------------------
    S0 = simulate(seed=C.SEED_SIM + 1, spill=0.0, frac_null=1.0, geom_mediated=0.0)
    Rc0 = centre(S0, S0['Y'])
    Z0, _ = zscores(S0, make_q(S0, 'hard_clone'), Rc0, 'marginal', nperm)
    res['no_spillover'] = dict(call_rate=float((np.abs(Z0) > zb).mean()),
                               gene_call_rate=float((np.abs(Z0).max(axis=(1, 2)) > zb).mean()),
                               lambda_gc=C.genomic_lambda(Z0.ravel()), zb=zb,
                               note='with zero true spillover the permutation null must give a '
                                    'call rate at the nominal level and lambda ~ 1')
    C.log(f"[sim] no-spillover lambda {res['no_spillover']['lambda_gc']:.3f} "
          f"call rate {res['no_spillover']['call_rate']:.4f}")

    # ---- 3b. the fitness confound, and whether stratification repairs it ---------------
    fit_rows = []
    for fv in (0.0, 0.5):
        Sf = simulate(seed=C.SEED_SIM + 1, spill=0.0, frac_null=1.0, geom_mediated=0.0,
                      fitness=fv)
        Rcf = centre(Sf, Sf['Y']); qf = make_q(Sf, 'hard_clone')
        for nl in ('block', 'stratified'):
            Zf, _ = zscores(Sf, qf, Rcf, 'marginal', nperm, null=nl)
            fit_rows.append(dict(fitness=fv, null=nl, lambda_gc=C.genomic_lambda(Zf.ravel()),
                                 call_rate=float((np.abs(Zf) > zb).mean())))
            C.log(f'[sim] fitness={fv} null={nl:<10} lambda {fit_rows[-1]["lambda_gc"]:.3f}')
    res['fitness_confound'] = dict(
        rows=fit_rows,
        note='No true spillover anywhere. Gene-specific fitness changes clone size, which changes '
             'local density, which shifts the phenotype -- so the BLOCK null is inflated even '
             'though nothing is sending. Stratifying the null on gene cell count repairs it. '
             'This is the baseline s20_strat.py fix, validated here against known ground truth.')

    # ---- 4. clonality continuum: clone handling on / off ------------------------------
    sweep = []
    for cl in ([0.0, 0.5, 1.0] if quick else [0.0, 0.25, 0.5, 0.75, 1.0]):
        Sc = simulate(seed=C.SEED_SIM + 10, clonality=cl)
        Rcc = centre(Sc, Sc['Y'])
        row = dict(clonality=cl, n_cells=int(Sc['n']), sg_contact=float(Sc['sg_contact']),
                   mean_patch=float(np.bincount(Sc['patch']).mean()),
                   frac_singleton=float((np.bincount(Sc['patch']) == 1).mean()))
        for mode in ('none', 'hard_clone', 'known_lineage'):
            qq = make_q(Sc, mode)
            Z, obs = zscores(Sc, qq, Rcc, 'marginal', nperm, seed=11)
            rr = ~Sc['is_null']
            # Leakage signature, isolated: among genes whose TRUE spillover is exactly zero, any
            # correlation between the estimated 'spillover' and the gene's OWN autonomous effect
            # is pure clone leakage -- the estimator reading alpha_g off g's own clone-mates.
            nn = Sc['is_null']
            own = float(np.corrcoef(obs[nn, 0].ravel(), Sc['alpha'][nn].ravel())[0, 1])
            row[mode] = dict(corr_true=float(np.corrcoef(obs[rr, 0].ravel(),
                                                         Sc['beta'][rr].ravel())[0, 1]),
                             leak_corr_own_alpha_nullgenes=own, **_summarise(Z, Sc, zb))
        sweep.append(row)
        C.log(f"[sim] clonality {cl}: same-guide@contact {100*Sc['sg_contact']:.1f}%  "
              f"mean patch {row['mean_patch']:.2f} | LEAK(null genes) "
              f"none {row['none']['leak_corr_own_alpha_nullgenes']:+.3f}  "
              f"hard {row['hard_clone']['leak_corr_own_alpha_nullgenes']:+.3f}  "
              f"lineage {row['known_lineage']['leak_corr_own_alpha_nullgenes']:+.3f}")
    res['clonality_sweep'] = sweep

    # ---- 5. well-mixed degeneration ---------------------------------------------------
    Sw = simulate(seed=C.SEED_SIM + 20, clonality=0.0)
    ps = np.bincount(Sw['patch'])
    res['wellmixed'] = dict(mean_patch=float(ps.mean()), frac_singleton=float((ps == 1).mean()),
                            npatch=int(Sw['npatch']), ncell=int(Sw['n']),
                            ess_ratio=float(Sw['npatch'] / Sw['n']),
                            note='with no outgrowth every patch is a singleton, patch permutation '
                                 'degrades to cell permutation and ESS rises to ~n')

    # ---- 6. shortcut leakage: cell-level vs patch-level splitting ---------------------
    res['leakage_split'] = leakage_split(simulate(seed=C.SEED_SIM + 30, clonality=1.0))
    C.log(f"[sim] leakage: cell-split acc {res['leakage_split']['cell_split_acc']:.3f}  "
          f"patch-split acc {res['leakage_split']['patch_split_acc']:.3f}  "
          f"chance {res['leakage_split']['chance']:.3f}")

    # ---- 7. misspecified kernel -------------------------------------------------------
    Sm = simulate(seed=C.SEED_SIM + 40, kernel='exp')
    Rcm = centre(Sm, Sm['Y'])
    Um, Wm = patch_stats(Sm, make_q(Sm, 'hard_clone'), Rcm)
    lm, _ = patch_labels(Sm)
    em = est_marginal(Sm, Um, Wm, lm)
    rm = ~Sm['is_null']
    res['kernel_misspecified'] = dict(
        corr_contact=float(np.corrcoef(em[rm, 0].ravel(), Sm['beta'][rm].ravel())[0, 1]),
        true_decay=[float(x) for x in Sm['decay']],
        note='data generated with an exponential kernel, estimated with 3 bands: the band '
             'estimator should still recover sign and ordering, with attenuated magnitude')

    res['config'] = dict(bands_um=[list(b) for b in BANDS], nperm=nperm, zb=zb,
                         seed=int(C.SEED_SIM), quick=bool(quick))
    C.jdump(res, f'{outdir}/sim_bench.json')
    C.log(f'[sim] wrote {outdir}/sim_bench.json [{time.time()-t0:.0f}s]')
    return res


def leakage_split(S, nch=None):
    """Can the recipient's OWN gene be predicted from its neighbourhood alone?

    Split by CELL (wrong) versus by PATCH (right).  A cell-level split leaves clone-mates on both
    sides, so a nearest-centroid classifier reads the recipient's genotype straight off its
    neighbours -- which is the shortcut the whole design exists to block.
    """
    Rc = centre(S, S['Y'])
    n, ng = S['n'], S['ngene']
    # neighbour-derived representation only: mean of neighbours' residuals, centre EXCLUDED
    nb = np.zeros_like(Rc)
    cnt = np.zeros(n)
    np.add.at(nb, S['ii'], Rc[S['jj']])
    np.add.at(cnt, S['ii'], 1.0)
    nb /= np.maximum(cnt, 1)[:, None]

    rng = np.random.default_rng(C.SEED_SHORTCUT)
    tree_dim = nb.shape[1]

    def acc(train_mask, sub=6000):
        tr = np.flatnonzero(train_mask); te = np.flatnonzero(~train_mask)
        if len(te) > sub:
            te = rng.choice(te, sub, replace=False)
        t = cKDTree(nb[tr])
        _, nn = t.query(nb[te], k=1)
        return float((S['gene'][tr[nn]] == S['gene'][te]).mean())

    cell_tr = rng.random(n) < 0.7
    pm = rng.random(S['npatch']) < 0.7
    patch_tr = pm[S['patch']]
    a_cell, a_patch = acc(cell_tr), acc(patch_tr)
    # permutation reference: shuffle the gene labels over patches, keep the graph fixed
    lab, blk = patch_labels(S)
    labp = permute(lab, blk, rng)
    gperm = labp[S['patch']]
    g_save = S['gene']; S['gene'] = gperm
    a_null = acc(patch_tr)
    S['gene'] = g_save
    return dict(cell_split_acc=a_cell, patch_split_acc=a_patch, permuted_null_acc=a_null,
                chance=float(1.0 / ng), n=int(n), ngene=int(ng),
                classifier='1-NN on the neighbour-mean representation (centre excluded)',
                note='1-NN, not nearest-centroid: a centroid cannot memorise an individual clone, '
                     'so it cannot reveal why the split matters. Under a CELL split a held-out '
                     'cell keeps clone-mates in the training set with near-identical '
                     'neighbourhoods; under a PATCH split it does not.')


if __name__ == '__main__':
    if '--bench' in sys.argv:
        i = sys.argv.index('--bench')
        out = sys.argv[i + 1] if len(sys.argv) > i + 1 else C.VN_SIM
        bench(out, quick=('--quick' in sys.argv))
    elif '--one' in sys.argv:
        cl = float(sys.argv[sys.argv.index('--one') + 1])
        S = simulate(clonality=cl)
        ps = np.bincount(S['patch'])
        print(f'cells {S["n"]}  patches {S["npatch"]}  mean patch {ps.mean():.2f}  '
              f'singletons {(ps==1).mean():.3f}  edges {len(S["ii"])}')
