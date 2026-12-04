"""vNext -- is the density artefact GENERAL, or a quirk of one screen?

The artefact was discovered on Funk.  For it to be a methodological finding rather than a dataset
anecdote, three things must hold in a setting where the ground truth is known:

  1. it arises from stated conditions, not from anything specific to this screen;
  2. its size is predictable from those conditions;
  3. the proposed fix removes it across the whole regime, not at one operating point.

CONDITIONS.  The artefact needs two ingredients, and the sweep crosses them:

    fitness_sd    how much gene-specific growth varies -> how much CLONE SIZE varies by gene.
                  With zero spread every gene's clones look alike and the null draws matched
                  patches, so there is nothing to mismatch.

    density_beta  how strongly the recipient outcome depends on LOCAL DENSITY.  With zero
                  coupling the outcome cannot encode the density structure that clone-size
                  variation creates.

THERE IS NO TRUE SPILLOVER ANYWHERE IN THIS SWEEP (spill = 0, every gene null).  Every call is by
construction a false positive, so the false-positive rate IS the artefact.

Estimators compared at each grid point:
    naive       block-permutation null, no degree control      (the standard estimator)
    +degree     degree partialled out of the outcome           (label-invariant -> exact)
    +clonesize  clone-size-stratified permutation              (exact)
    corrected   both

usage:  vn_generality.py [outdir] [--quick]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_sim as V
import vn_kernels as K

NB = V.NB


def degree_partial(S, Rc, q):
    """Partial band-wise weighted degree out of the outcome.  Exact: degree is label-invariant."""
    n = S['n']
    deg = np.zeros((n, NB))
    for b in range(NB):
        m = S['band'] == b
        deg[:, b] = np.bincount(S['ii'][m], weights=q[m], minlength=n)
    t = S['tile']; nt = t.max() + 1
    cnt = np.maximum(np.bincount(t, minlength=nt), 1).astype(float)
    Dc = deg - (np.stack([np.bincount(t, weights=deg[:, c], minlength=nt)
                          for c in range(NB)], 1) / cnt[:, None])[t]
    G = Dc.T @ Dc
    G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / NB, 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def clonesize_strata(S, blk):
    ps = np.bincount(S['patch'], minlength=S['npatch']).astype(float)
    return blk * 6 + np.digitize(ps, [2, 3, 5, 9, 17])


def one(fitness_sd, density_beta, seed, nperm, zb):
    """One grid point.  Returns the false-positive gene rate for each estimator."""
    # Large enough that lambda and the artefact correlation are stable: a 60-gene sim gives
    # false-positive rates in 1.67% steps, far too coarse to resolve the effect.
    S = V.simulate(seed=seed, clonality=1.0, spill=0.0, frac_null=1.0, geom_mediated=0.0,
                   fitness=fitness_sd, nch=6, ngene=400, nwell=2, ntile=16, nfounder=420)
    # rebuild the outcome with a controlled density coupling and NO gene-specific spillover
    rng = np.random.default_rng(seed + 1)
    deg0 = np.bincount(S['ii'][S['band'] == 0], minlength=S['n']).astype(float)
    dens = (deg0 - deg0.mean()) / (deg0.std() or 1.0)
    Y = rng.standard_normal((S['n'], S['nch'])) + density_beta * dens[:, None]
    Y += rng.standard_normal((len(np.unique(S['tile'])), S['nch']))[S['tile']] * 0.4
    S['Y'] = Y
    Rc = V.centre(S, Y)
    q = V.make_q(S, 'hard_clone')
    lab, blk = V.patch_labels(S)
    cs = clonesize_strata(S, blk)

    out = {}
    for name, use_deg, use_cs in [('naive', False, False), ('+degree', True, False),
                                  ('+clonesize', False, True), ('corrected', True, True)]:
        R = degree_partial(S, Rc, q) if use_deg else Rc
        U, W = V.patch_stats(S, q, R)
        st = cs if use_cs else blk
        rng2 = np.random.default_rng(seed + 7)
        obs = V.est_marginal(S, U, W, lab)
        acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
        for _ in range(nperm):
            e = V.est_marginal(S, U, W, V.permute(lab, st, rng2))
            acc += e; acc2 += e * e
        mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
        Z = (obs - mu) / sd
        a = np.abs(Z).max(axis=(1, 2))
        # clone size per GENE -- the quantity the artefact is known to track on real data
        ps = np.bincount(S['patch'], minlength=S['npatch']).astype(float)
        gsz = np.bincount(lab, weights=ps, minlength=S['ngene']) / \
            np.maximum(np.bincount(lab, minlength=S['ngene']), 1)
        ok = np.bincount(lab, minlength=S['ngene']) > 0
        from scipy.stats import spearmanr
        out[name] = dict(fpr_gene=float((a > zb).mean()),
                         lam=C.genomic_lambda(Z.ravel()),
                         corr_absZ_clonesize=float(spearmanr(a[ok], gsz[ok]).statistic))
    return out, int(S['n']), float(np.bincount(S['patch']).std())


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('--') else C.VN_SIM
    quick = '--quick' in sys.argv
    nperm = 40 if quick else 80
    zb = 3.5
    FIT = [0.0, 0.25, 0.5] if quick else [0.0, 0.15, 0.3, 0.5, 0.8]
    DEN = [0.0, 0.5, 1.0] if quick else [0.0, 0.25, 0.5, 1.0, 2.0]
    t0 = time.time(); rows = []
    C.log('NO TRUE SPILLOVER ANYWHERE -- every call below is a false positive by construction.\n')
    C.log('Readout: genomic-control lambda (target 1.0) and corr(|z|, gene clone size).')
    C.log(f"  {'fit_sd':>7} {'dens_b':>7} | {'naive':>19} {'+degree':>19} "
          f"{'+clonesize':>19} {'corrected':>19}")
    for f in FIT:
        for d in DEN:
            r, n, psd = one(f, d, C.SEED_SIM + 500 + int(100 * f) + int(10 * d), nperm, zb)
            rows.append(dict(fitness_sd=f, density_beta=d, n_cells=n, patch_size_sd=psd,
                             **{k: v for k, v in r.items()}))
            C.log('  %7.2f %7.2f | ' % (f, d) + ' '.join(
                'l%5.2f r%+6.3f' % (r[k]['lam'], r[k]['corr_absZ_clonesize'])
                for k in ('naive', '+degree', '+clonesize', 'corrected')))
    C.jdump(dict(nperm=nperm, zb=zb, rows=rows,
                 note=('Sweep over gene-specific fitness spread (which creates clone-size '
                       'variation) and outcome-density coupling. No true spillover anywhere, so '
                       'every call is a false positive and the FPR is the artefact.')),
            f'{outdir}/generality_sweep.json')
    C.log(f'\n[gen] wrote {outdir}/generality_sweep.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
