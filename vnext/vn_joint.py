"""vNext [3b] -- the joint multi-perturbation exposure-response model.

    R_i  =  sum_(g,b) Etilde_igb * tau_gb  +  nuisance(deg_ib)  +  block FE  +  eps_i

WHY JOINT RATHER THAN MARGINAL.  The baseline estimator is a neighbour MEAN, gene by gene
(s20_model.py:116): beta[g,b,f] = sum of recipient residuals over pairs whose donor patch carries
gene g, divided by the count.  A recipient touched by genes g1 and g2 contributes its FULL
residual to both, so co-exposure is never deconfounded and correlated donors borrow each other's
effect.  Solving for all (gene, band) simultaneously attributes each recipient's residual once.

    L = sum_i Huber(R_i - Rhat_i) + lam_ridge ||tau||^2
        + lam_range sum_(g,b) ||tau_{g,b+1} - tau_{g,b}||^2

The range penalty encodes the one piece of physics we are willing to assert: a real contact
effect should vary SMOOTHLY across 0-16 / 16-24 / 24-32 um, not jump.  It is a shrinkage prior,
not a constraint -- a genuinely sharp effect can still overcome it.

BLOCK FIXED EFFECTS are partialled out by within-tile centring (Frisch-Waugh), matching the tile
blocks the permutation null shuffles within.  Centring is applied to the OUTCOME and to the
degree nuisance directly; on the exposure side it enters only the Gram, via
    Etilde^T Etilde = E^T E - sum_t (1/n_t) S_t S_t^T
because Etilde^T Rtilde == E^T Rtilde exactly (within-block residuals sum to zero).

DEGREE NUISANCE.  deg_ib = sum_j q_ij K_b(d_ij) enters UNPENALIZED, so "this cell has many
neighbours" is never absorbed into "this cell has many gene-g neighbours".

Outputs, in addition to tau: the per-patch sufficient statistic U[patch, band, channel] that makes
a permutation draw a bincount rather than a second pass over 2e8 edges -- the same trick the
baseline uses, extended to the block-centred score.

usage:  vn_joint.py accumulate [mode] [resid_root] [nproc]
        vn_joint.py solve      [mode] [lam_ridge_alpha] [lam_range_alpha]
"""
import os, sys, time, json
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K

NG = len(C.genes())
P  = NG * C.NB
NCH = C.NCH
ND = C.NB                      # degree nuisance columns (one per band)


def suff_path(mode, tag):
    return f'{C.VN_JOINT}/suff_{mode}{tag}.npz'


def upath(mode, tag):
    return f'{C.VN_JOINT}/U_{mode}{tag}.npy'


# ------------------------------------------------------------------ accumulation
def accumulate(mode, resid_root, tag='', center='tile', wells=None, want_U=True):
    os.makedirs(C.VN_JOINT, exist_ok=True)
    G   = np.zeros((P, P))
    XtR = np.zeros((P, NCH)); Gdn = np.zeros((P, ND))
    Gnn = np.zeros((ND, ND)); NtR = np.zeros((ND, NCH))
    nEdge = np.zeros(P)                                  # donor pair counts per (gene, band)
    RtR = np.zeros((NCH, NCH))                           # for out-of-fold predictive MSE
    NU = len(C.idx()['UG'])
    # The per-patch permutation statistic is ~6 GB; the regularisation-selection runs do not need
    # it, only the final full-data run does.
    U = np.zeros((NU, C.NB, NCH), np.float32) if want_U else None
    wells = wells if wells is not None else C.wells()
    qtab = Q.load_q()[0] if mode == 'adaptive' else None
    t0 = time.time()

    for wi, well in enumerate(wells):
        z = np.load(f'{C.VN_EXP}_{mode}/{well}.npz')
        indptr = z['indptr']; indices = z['indices']; data = z['data'].astype(np.float64)
        deg = z['deg'].astype(np.float64); gtile = z['tile'].astype(np.int64)
        ncell = int(z['ncell'])

        rz = C.load_resid(well, require_crossfit=False, root=resid_root)
        R = rz['R'].astype(np.float64)
        n = min(len(R), ncell)
        assert n == ncell, f'{well}: residual rows {len(R)} != exposure rows {ncell}'

        # ---- block centring of the outcome and of the degree nuisance ----------------------
        if center == 'none':
            Rc, Dc = R, deg
            tl = np.zeros(ncell, np.int64); nt_cnt = np.array([ncell], float)
        else:
            tl = gtile if center == 'tile' else np.zeros(ncell, np.int64)
            ut, tl = np.unique(tl, return_inverse=True)
            nt = len(ut)
            nt_cnt = np.maximum(np.bincount(tl, minlength=nt), 1).astype(float)
            Rc = R - (np.stack([np.bincount(tl, weights=R[:, c], minlength=nt)
                                for c in range(NCH)], 1) / nt_cnt[:, None])[tl]
            Dc = deg - (np.stack([np.bincount(tl, weights=deg[:, c], minlength=nt)
                                  for c in range(ND)], 1) / nt_cnt[:, None])[tl]

        one = np.ones(ncell)
        K.csr_gram_upper(indptr, indices, data, one, G)
        K.csr_cross(indptr, indices, data, one, Rc, XtR)
        K.csr_dense_cross(indptr, indices, data, one, Dc, Gdn)
        Gnn += Dc.T @ Dc
        NtR += Dc.T @ Rc
        RtR += Rc.T @ Rc

        # ---- exposure-side centring correction:  -= sum_t (1/n_t) S_t S_t^T -----------------
        if center != 'none':
            rows = np.repeat(np.arange(ncell), np.diff(indptr))
            key = tl[rows] * P + indices.astype(np.int64)
            o = np.argsort(key, kind='stable')
            ks, ds = key[o], data[o]
            first = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
            S_val = np.add.reduceat(ds, first)
            S_key = ks[first]
            S_row = (S_key // P).astype(np.int64)
            S_col = (S_key %  P).astype(np.int32)
            sip = np.zeros(len(nt_cnt) + 1, np.int64)
            np.cumsum(np.bincount(S_row, minlength=len(nt_cnt)), out=sip[1:])
            K.csr_gram_upper(sip, S_col, S_val, -1.0 / nt_cnt, G)

        # ---- per-patch permutation statistic, from the edge list ----------------------------
        ego, alt, band, b = Q.edges(well)
        gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
        lo, hi = C.well_slice(well)
        UG = C.idx()['UG'][lo:hi].astype(np.int64)
        psize = np.bincount(pat, minlength=hi - lo).astype(np.int64)
        q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band, psize[pat[alt]], qtab)
        keep = q > 0
        ego, alt, band, q = ego[keep], alt[keep], band[keep], q[keep]
        assert abs(q.sum() - data.sum()) < 1e-3 * max(1.0, data.sum()), \
            f'{well}: edge list and stored CSR disagree on total weight'
        if want_U:
            K.edge_accumulate(ego, (pat[alt] + lo).astype(np.int64), band.astype(np.int64),
                              q, Rc, U, C.NB)
        nEdge += np.bincount(UG[pat[alt]] * C.NB + band, weights=q, minlength=P)

        C.log(f'   [{wi+1:2d}/{len(wells)}] {well} n={ncell:7d} nnz={len(data):8d} '
              f'[{time.time()-t0:.0f}s]')

    K.symmetrise(G)
    np.savez(suff_path(mode, tag), G=G, XtR=XtR, Gdn=Gdn, Gnn=Gnn, NtR=NtR, RtR=RtR,
             nEdge=nEdge, center=np.str_(center), resid_root=np.str_(resid_root),
             mode=np.str_(mode), nwells=np.int64(len(wells)))
    if want_U:
        np.save(upath(mode, tag), U)
    C.log(f'[joint] accumulated -> {suff_path(mode, tag)} and {upath(mode, tag)} '
          f'[{time.time()-t0:.0f}s]')


# ------------------------------------------------------------------ penalties and solve
def range_penalty_block(nb):
    """D^T D for the first-difference operator across bands, one gene's 3x3 block."""
    D = np.zeros((nb - 1, nb))
    for b in range(nb - 1):
        D[b, b] = -1.0; D[b, b + 1] = 1.0
    return D.T @ D


def solve(mode, alpha_ridge, alpha_range, tag='', S=None):
    S = S if S is not None else np.load(suff_path(mode, tag), allow_pickle=True)
    G, XtR, Gdn, Gnn, NtR = S['G'], S['XtR'], S['Gdn'], S['Gnn'], S['NtR']
    scale = float(np.mean(np.diag(G))) or 1.0
    lam_r = alpha_ridge * scale
    lam_b = alpha_range * scale

    A = np.zeros((P + ND, P + ND))
    A[:P, :P] = G
    A[:P, P:] = Gdn; A[P:, :P] = Gdn.T; A[P:, P:] = Gnn
    # ridge on tau only; the degree nuisance is UNPENALIZED by design
    A[np.arange(P), np.arange(P)] += lam_r
    L = range_penalty_block(C.NB) * lam_b
    for b1 in range(C.NB):
        for b2 in range(C.NB):
            if L[b1, b2]:
                idx = np.arange(NG) * C.NB
                A[idx + b1, idx + b2] += L[b1, b2]
    A[P:, P:] += 1e-9 * np.eye(ND)

    rhs = np.vstack([XtR, NtR])
    c = sla.cho_factor(A, lower=True, check_finite=False)
    sol = sla.cho_solve(c, rhs, check_finite=False)
    tau = sol[:P].reshape(NG, C.NB, NCH)
    nu = sol[P:]
    return tau, nu, dict(scale=scale, lam_ridge=lam_r, lam_range=lam_b,
                         alpha_ridge=alpha_ridge, alpha_range=alpha_range)


def predictive_sse(S_test, tau, nu):
    """sum_i ||Rtilde_i - Etilde_i tau - Dtilde_i nu||^2 from held-out sufficient statistics.

    Expands the quadratic rather than touching any cell, so model selection costs milliseconds and
    -- crucially -- never sees CORUM, STRING, the OR controls, or any downstream outcome.
    """
    G, XtR, Gdn, Gnn, NtR, RtR = (S_test['G'], S_test['XtR'], S_test['Gdn'],
                                  S_test['Gnn'], S_test['NtR'], S_test['RtR'])
    t = tau.reshape(-1, NCH)
    sse = np.trace(RtR)
    sse += -2.0 * np.sum(t * XtR) + np.sum(t * (G @ t))
    sse += -2.0 * np.sum(nu * NtR) + np.sum(nu * (Gnn @ nu))
    sse += 2.0 * np.sum(t * (Gdn @ nu))
    return float(sse)


def select_lambda(mode, grid_r, grid_b, tag_train='_train', tag_test='_report'):
    """Pick (lam_ridge, lam_range) by out-of-fold predictive SSE on HELD-OUT PLATES ONLY."""
    Str = np.load(suff_path(mode, tag_train), allow_pickle=True)
    Ste = np.load(suff_path(mode, tag_test), allow_pickle=True)
    rows = []
    for ar in grid_r:
        for ab in grid_b:
            tau, nu, meta = solve(mode, ar, ab, tag_train, S=Str)
            sse = predictive_sse(Ste, tau, nu)
            rows.append(dict(alpha_ridge=ar, alpha_range=ab, heldout_sse=sse))
            C.log(f'   ridge {ar:<9g} range {ab:<9g} held-out SSE {sse:.6e}')
    best = min(rows, key=lambda r: r['heldout_sse'])
    C.log(f'[joint] selected ridge={best["alpha_ridge"]} range={best["alpha_range"]}')
    return best, rows


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'accumulate':
        mode = sys.argv[2] if len(sys.argv) > 2 else 'hard_clone'
        root = sys.argv[3] if len(sys.argv) > 3 else C.VN_RESID
        tag  = sys.argv[4] if len(sys.argv) > 4 else ''
        cen  = sys.argv[5] if len(sys.argv) > 5 else 'tile'
        sub  = sys.argv[6] if len(sys.argv) > 6 else 'all'
        ws = {'all': C.wells(),
              'train': [w for w in C.wells() if C.is_train_well(w)],
              'report': [w for w in C.wells() if not C.is_train_well(w)]}[sub]
        C.log(f'[joint] accumulate mode={mode} resid={root} center={cen} tag={tag!r} '
              f'wells={sub}({len(ws)})')
        accumulate(mode, root, tag, cen, wells=ws, want_U=(sub == 'all'))
    elif cmd == 'select':
        mode = sys.argv[2]
        # Predeclared grid.  The first pass used 1e-4..1 and hit the boundary, so the grid was
        # widened upward ONCE, before any downstream outcome was examined; both passes are
        # reported.  Selection uses held-out-plate predictive SSE only.
        GR = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4]
        GB = [0.0, 1e-3, 1e-2, 1e-1]
        best, rows = select_lambda(mode, GR, GB)
        # tau = 0 reference: is the exposure worth anything at all out of sample?
        Str = np.load(suff_path(mode, '_train'), allow_pickle=True)
        Ste = np.load(suff_path(mode, '_report'), allow_pickle=True)
        nu0 = np.linalg.solve(Str['Gnn'] + 1e-9 * np.eye(ND), Str['NtR'])
        sse_tau0 = predictive_sse(Ste, np.zeros((P, NCH)), nu0)
        sse_fe = float(np.trace(Ste['RtR']))
        C.jdump(dict(best=best, grid=rows,
                     sse_blockFE_only=sse_fe, sse_tau0_plus_degree=sse_tau0,
                     frac_var_explained_by_degree=(sse_fe - sse_tau0) / sse_fe,
                     frac_var_explained_by_exposure=(sse_tau0 - best['heldout_sse']) / sse_tau0,
                     note=('Held-out-plate predictive SSE. The degree nuisance explains ~500x '
                           'more variance than donor gene composition, which is why it must be '
                           'unpenalized: absorbing it into tau would manufacture spatial effects '
                           'out of local density.')),
                f'{C.VN_JOINT}/lambda_{mode}.json')
    elif cmd == 'solve':
        mode = sys.argv[2]; ar = float(sys.argv[3]); ab = float(sys.argv[4])
        tag = sys.argv[5] if len(sys.argv) > 5 else ''
        t0 = time.time()
        tau, nu, meta = solve(mode, ar, ab, tag)
        np.savez(f'{C.VN_JOINT}/tau_{mode}{tag}_r{ar}_b{ab}.npz', tau=tau, nu=nu,
                 **{k: np.float64(v) for k, v in meta.items()})
        C.log(f'[joint] solved {tau.shape} in {time.time()-t0:.1f}s  {meta}')
