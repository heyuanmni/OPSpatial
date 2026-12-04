"""vNext -- nested exposure-mapping comparison.

    1  own treatment only      (no exposure at all)
    2  contact                 band 0
    3  contact + near          bands 0,1
    4  all three bands         bands 0,1,2

The exposure-mapping impossibility result rules out a UNIFORMLY consistent specification test, but
it is a minimax statement over unrestricted alternatives, and the authors say directly that an
informative test must restrict the alternative.  A nested band hierarchy is such a restriction and
it is SIGNED: a genuine contact effect must weaken as the annulus moves out while neighbour count
rises, whereas a technical gradient or residual spatial autocorrelation must strengthen.

Scored by predictive SSE on HELD-OUT PLATES, from sufficient statistics only.  This does not prove
the exposure mapping is correct and is not presented as doing so.

usage:  vn_nested.py [mode] [tag]
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; ND = J.ND


def restrict(S, bands):
    """Keep only the columns for `bands`; the rest of the model is unchanged."""
    cols = np.concatenate([np.arange(NG) * NB + b for b in bands])
    cols.sort()
    return cols


def solve_sub(Str, cols, ar, ab):
    G = Str['G'][np.ix_(cols, cols)]
    XtR = Str['XtR'][cols]; Gdn = Str['Gdn'][cols]
    Gnn = Str['Gnn']; NtR = Str['NtR']
    p = len(cols)
    scale = float(np.mean(np.diag(Str['G']))) or 1.0
    A = np.zeros((p + ND, p + ND))
    A[:p, :p] = G; A[:p, p:] = Gdn; A[p:, :p] = Gdn.T; A[p:, p:] = Gnn
    A[np.arange(p), np.arange(p)] += ar * scale
    # range penalty only couples bands that are both present and adjacent
    bset = sorted({c % NB for c in cols})
    if ab and len(bset) > 1:
        pos = {c: i for i, c in enumerate(cols)}
        for g in range(NG):
            for k in range(len(bset) - 1):
                a_, b_ = g * NB + bset[k], g * NB + bset[k + 1]
                if a_ in pos and b_ in pos:
                    ia, ib = pos[a_], pos[b_]
                    A[ia, ia] += ab * scale; A[ib, ib] += ab * scale
                    A[ia, ib] -= ab * scale; A[ib, ia] -= ab * scale
    A[p:, p:] += 1e-9 * np.eye(ND)
    import scipy.linalg as sla
    sol = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False),
                        np.vstack([XtR, NtR]), check_finite=False)
    return sol[:p], sol[p:]


def sse_sub(Ste, cols, tau, nu):
    G = Ste['G'][np.ix_(cols, cols)]; XtR = Ste['XtR'][cols]; Gdn = Ste['Gdn'][cols]
    s = float(np.trace(Ste['RtR']))
    s += -2.0 * np.sum(tau * XtR) + np.sum(tau * (G @ tau))
    s += -2.0 * np.sum(nu * Ste['NtR']) + np.sum(nu * (Ste['Gnn'] @ nu))
    s += 2.0 * np.sum(tau * (Gdn @ nu))
    return s


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    ar, ab = 3.0, 0.1
    Str = np.load(J.suff_path(mode, '_train'), allow_pickle=True)
    Ste = np.load(J.suff_path(mode, '_report'), allow_pickle=True)
    nu0 = np.linalg.solve(Str['Gnn'] + 1e-9 * np.eye(ND), Str['NtR'])
    base = J.predictive_sse(Ste, np.zeros((J.P, NCH)), nu0)

    rows = [dict(model='1_own_treatment_only', bands=[], npar=0, heldout_sse=base,
                 delta_vs_own=0.0)]
    for name, bands in [('2_contact', [0]), ('3_contact+near', [0, 1]),
                        ('4_all_three_bands', [0, 1, 2])]:
        cols = restrict(Str, bands)
        tau, nu = solve_sub(Str, cols, ar, ab)
        s = sse_sub(Ste, cols, tau, nu)
        rows.append(dict(model=name, bands=bands, npar=int(len(cols) * NCH),
                         heldout_sse=float(s), delta_vs_own=float(s - base)))
    for r in rows:
        C.log(f"  {r['model']:<24} bands={str(r['bands']):<10} "
              f"SSE {r['heldout_sse']:.8e}  delta vs own-only {r['delta_vs_own']:+.4e}")
    best = min(rows, key=lambda r: r['heldout_sse'])
    C.log(f"[nested] best by held-out SSE: {best['model']}")
    C.jdump(dict(mode=mode, alpha_ridge=ar, alpha_range=ab, rows=rows, best=best['model'],
                 note=('Held-out-plate predictive SSE. A negative delta means the exposure mapping '
                       'predicts better than own-treatment-only. This is a restricted, signed '
                       'specification test, NOT proof that the exposure mapping is correct.')),
            f'{C.VN_JOINT}/nested_{mode}.json')


if __name__ == '__main__':
    main()
