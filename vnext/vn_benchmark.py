"""vNext -- the definitive benchmark: does the correction RECOVER TRUTH?

Removing artefacts is not the same as getting the right answer.  A method that calls nothing has
zero false positives.  The test that matters is: with a KNOWN spillover present AND the confound
present, which estimator recovers the true senders, at what false-discovery rate, with what bias?

DESIGN.  Every replicate has all three ingredients at once:
  * gene-specific fitness variation -> clone size varies by gene       (creates the confound)
  * outcome-density coupling                                          (activates the confound)
  * TRUE contact spillover for half the genes, with known direction and magnitude

Nothing is hidden from any estimator; they differ only in how they build the null and what they
condition on.

ESTIMATORS COMPARED, including the shipped fix as a fair comparator:

    naive              block-permutation null, no conditioning          (the standard estimator)
    fitness-stratified block x gene cell-count quartile                 (s20_strat.py, the SHIPPED fix)
    +degree            degree partialled out of the outcome
    +clonesize         clone-size-stratified permutation
    corrected          both of the above

READOUTS.  Power on true senders, FDR among calls, and -- the one that decides whether the
estimate is usable rather than merely calibrated -- the correlation and RMSE of the estimated
effect against the true one.

usage:  vn_benchmark.py [nrep] [outdir]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_sim as V
import vn_kernels as K
from vn_generality import degree_partial, clonesize_strata

NB = V.NB
ZB = 3.5


def fitness_strata(S, lab, blk):
    """The SHIPPED fix: tile x gene cell-count quartile (s20_strat.py)."""
    ps = np.bincount(S['patch'], minlength=S['npatch']).astype(float)
    gc = np.bincount(lab, weights=ps, minlength=S['ngene'])
    ok = gc > 0
    q = np.zeros(S['ngene'], np.int64)
    q[ok] = np.digitize(np.log1p(gc[ok]), np.quantile(np.log1p(gc[ok]), [.25, .5, .75]))
    return blk * 4 + q[lab]


def one(seed, nperm, spill, fitness_sd, density_beta):
    S = V.simulate(seed=seed, clonality=1.0, spill=spill, frac_null=0.5, geom_mediated=0.0,
                   fitness=fitness_sd, nch=6, ngene=400, nwell=2, ntile=16, nfounder=420)
    # add the density coupling on top of the simulator's own outcome
    rng = np.random.default_rng(seed + 3)
    deg0 = np.bincount(S['ii'][S['band'] == 0], minlength=S['n']).astype(float)
    dens = (deg0 - deg0.mean()) / (deg0.std() or 1.0)
    S['Y'] = S['Y'] + density_beta * dens[:, None]
    Rc = V.centre(S, S['Y'])
    q = V.make_q(S, 'hard_clone')
    lab, blk = V.patch_labels(S)
    truth = S['beta'][:, :]                     # (ngene, nch), zero for null genes
    is_send = ~S['is_null']

    nulls = {'naive': blk, 'fitness-stratified': fitness_strata(S, lab, blk),
             '+degree': blk, '+clonesize': clonesize_strata(S, blk),
             'corrected': clonesize_strata(S, blk)}
    usedeg = {'naive': 0, 'fitness-stratified': 0, '+degree': 1, '+clonesize': 0, 'corrected': 1}

    out = {}
    for name in nulls:
        R = degree_partial(S, Rc, q) if usedeg[name] else Rc
        U, W = V.patch_stats(S, q, R)
        rng2 = np.random.default_rng(seed + 11)
        obs = V.est_marginal(S, U, W, lab)
        acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
        for _ in range(nperm):
            e = V.est_marginal(S, U, W, V.permute(lab, nulls[name], rng2))
            acc += e; acc2 += e * e
        mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
        Z = (obs - mu) / sd
        call = np.abs(Z).max(axis=(1, 2)) > ZB
        tp = int((call & is_send).sum()); fp = int((call & ~is_send).sum())
        est = obs[:, 0, :]                       # contact band
        sc = np.sum(est[is_send] * truth[is_send]) / max(np.sum(est[is_send] ** 2), 1e-12)
        res = sc * est[is_send] - truth[is_send]
        out[name] = dict(power=tp / max(int(is_send.sum()), 1),
                         fdr=fp / max(tp + fp, 1),
                         n_called=int(call.sum()),
                         corr_truth=float(np.corrcoef(est[is_send].ravel(),
                                                      truth[is_send].ravel())[0, 1]),
                         rmse=float(np.sqrt((res ** 2).mean())),
                         lam=C.genomic_lambda(Z.ravel()))
    return out


SPILLS = [0.0, 0.05, 0.10, 0.20, 0.40, 0.80]


def main():
    nrep = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    outdir = sys.argv[2] if len(sys.argv) > 2 else C.VN_SIM
    nperm = 60
    names = ['naive', 'fitness-stratified', '+degree', '+clonesize', 'corrected']
    t0 = time.time()
    C.log('Confound always present.  Effect size swept, because the real data sits at the SMALL')
    C.log('end (donor gene composition explains 0.0049% of held-out variance) and that is where')
    C.log('an artefact of fixed size dominates.  400 genes, half true senders.\n')
    rows = []
    C.log(f"  {'spill':>6} {'estimator':<20} {'power':>7} {'FDR':>7} {'corr truth':>11} "
          f"{'RMSE':>7}")
    for sp in SPILLS:
        acc = {n: [] for n in names}
        for r in range(nrep):
            o = one(C.SEED_SIM + 900 + 37 * r + int(1000 * sp), nperm, spill=sp,
                    fitness_sd=0.5, density_beta=0.6)
            for n in names:
                acc[n].append(o[n])
        for n in names:
            m = {k: float(np.mean([a[k] for a in acc[n]])) for k in acc[n][0]}
            sd = {k: float(np.std([a[k] for a in acc[n]])) for k in acc[n][0]}
            rows.append(dict(spill=sp, estimator=n, **m,
                             **{f'{k}_sd': v for k, v in sd.items()}))
            C.log(f"  {sp:>6.2f} {n:<20} {m['power']:>6.1%} {m['fdr']:>6.1%} "
                  f"{m['corr_truth']:>11.4f} {m['rmse']:>7.4f}")
        C.log('')
    C.jdump(dict(nrep=nrep, nperm=nperm, zb=ZB, spills=SPILLS, fitness_sd=0.5, density_beta=0.6,
                 rows=rows,
                 note=('Known spillover for half the genes, with gene-specific fitness variation '
                       'and outcome-density coupling both present, swept over TRUE effect size. '
                       'Power on true senders, FDR among calls, corr/RMSE against the true '
                       'effect on the contact band. spill=0 means every call is a false '
                       'positive.')),
            f'{outdir}/benchmark.json')
    C.log(f'\n[bench] wrote {outdir}/benchmark.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
