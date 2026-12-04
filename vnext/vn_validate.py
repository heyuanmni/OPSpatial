"""vNext -- does the frozen-information score approximation actually reproduce full refits?

The joint estimator's permutation inference freezes A = G + penalties at its OBSERVED value and
recomputes only the score.  That is a real approximation: under permutation the exposure columns
are relabelled, so the true G(pi) moves too.  This script measures how much, by doing genuine
FULL REFITS -- re-accumulating G(pi) and XtR(pi) from the edge list under permuted donor labels --
and comparing the resulting null distribution against the approximation's, on the same draws.

Run on a WELL SUBSET so a refit costs seconds rather than minutes; the question is whether the
approximation distorts the null, and that is answerable on a subset.

usage:  vn_validate.py [mode] [nwell] [ndraw]
"""
import os, sys, time
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q
import vn_kernels as K
import vn_joint as J

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; P = J.P


def gather(wells, mode, resid_root):
    """Edge list + centred outcome for a subset of wells, everything in one flat structure."""
    qtab = Q.load_q()[0] if mode == 'adaptive' else None
    EG = []; DP = []; BD = []; QQ = []; RC = []; TL = []; DEG = []
    coff = 0; toff = 0
    for w in wells:
        ego, alt, band, b = Q.edges(w)
        gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
        lo, hi = C.well_slice(w)
        ps = np.bincount(pat, minlength=hi - lo).astype(np.int64)
        q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band, ps[pat[alt]], qtab)
        k = q > 0
        ego, alt, band, q = ego[k], alt[k], band[k], q[k]
        rz = C.load_resid(w, require_crossfit=False, root=resid_root)
        R = rz['R'].astype(np.float64)
        n = len(b['gid'])
        tl = b['tile'].astype(np.int64) + toff
        ut, tli = np.unique(tl, return_inverse=True)
        cnt = np.maximum(np.bincount(tli, minlength=len(ut)), 1).astype(float)
        Rc = R[:n] - (np.stack([np.bincount(tli, weights=R[:n, c], minlength=len(ut))
                                for c in range(NCH)], 1) / cnt[:, None])[tli]
        deg = np.zeros((n, NB))
        for bb in range(NB):
            m = band == bb
            deg[:, bb] = np.bincount(ego[m], weights=q[m], minlength=n)
        dc = deg - (np.stack([np.bincount(tli, weights=deg[:, c], minlength=len(ut))
                              for c in range(NB)], 1) / cnt[:, None])[tli]
        EG.append(ego + coff); DP.append(pat[alt] + lo); BD.append(band.astype(np.int64))
        QQ.append(q); RC.append(Rc); TL.append(tli + toff); DEG.append(dc)
        coff += n; toff = int(tl.max()) + 1
    return (np.concatenate(EG), np.concatenate(DP), np.concatenate(BD), np.concatenate(QQ),
            np.vstack(RC), np.concatenate(TL), np.vstack(DEG), coff)


def fit(ego, dp, band, q, Rc, tl, deg, ncell, lab, lam_r, lam_b):
    """A genuine refit: build the design under `lab`, accumulate G, solve."""
    cols = (lab[dp] * NB + band).astype(np.int64)
    key = ego.astype(np.int64) * P + cols
    o = np.argsort(key, kind='stable'); ks, vs = key[o], q[o]
    f = np.flatnonzero(np.concatenate([[True], ks[1:] != ks[:-1]]))
    data = np.add.reduceat(vs, f); uk = ks[f]
    r = (uk // P).astype(np.int64); c = (uk % P).astype(np.int32)
    ip = np.zeros(ncell + 1, np.int64); np.cumsum(np.bincount(r, minlength=ncell), out=ip[1:])

    G = np.zeros((P, P)); XtR = np.zeros((P, NCH)); Gdn = np.zeros((P, NB))
    one = np.ones(ncell)
    K.csr_gram_upper(ip, c, data, one, G)
    K.csr_cross(ip, c, data, one, np.ascontiguousarray(Rc), XtR)
    K.csr_dense_cross(ip, c, data, one, np.ascontiguousarray(deg), Gdn)
    # exposure-side block-centring correction
    rows = np.repeat(np.arange(ncell), np.diff(ip))
    nt = int(tl.max()) + 1
    kk = tl[rows] * P + c
    o2 = np.argsort(kk, kind='stable'); k2, d2 = kk[o2], data[o2]
    f2 = np.flatnonzero(np.concatenate([[True], k2[1:] != k2[:-1]]))
    Sv = np.add.reduceat(d2, f2); Sk = k2[f2]
    Sr = (Sk // P).astype(np.int64); Sc = (Sk % P).astype(np.int32)
    cnt = np.maximum(np.bincount(tl, minlength=nt), 1).astype(float)
    sip = np.zeros(nt + 1, np.int64); np.cumsum(np.bincount(Sr, minlength=nt), out=sip[1:])
    K.csr_gram_upper(sip, Sc, Sv, -1.0 / cnt, G)
    K.symmetrise(G)

    Gnn = deg.T @ deg; NtR = deg.T @ Rc
    scale = float(np.mean(np.diag(G))) or 1.0
    A = np.zeros((P + NB, P + NB))
    A[:P, :P] = G; A[:P, P:] = Gdn; A[P:, :P] = Gdn.T; A[P:, P:] = Gnn
    A[np.arange(P), np.arange(P)] += lam_r * scale
    L = J.range_penalty_block(NB) * lam_b * scale
    for b1 in range(NB):
        for b2 in range(NB):
            if L[b1, b2]:
                idx = np.arange(NG) * NB
                A[idx + b1, idx + b2] += L[b1, b2]
    A[P:, P:] += 1e-9 * np.eye(NB)
    sol = sla.cho_solve(sla.cho_factor(A, lower=True, check_finite=False),
                        np.vstack([XtR, NtR]), check_finite=False)
    return sol[:P].reshape(NG, NB, NCH), (G, Gdn, Gnn, NtR, XtR, scale)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nwell = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    ndraw = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    lam_r, lam_b = 3.0, 0.1
    wells = C.wells()[:nwell]
    t0 = time.time()
    C.log(f'[validate] {nwell} wells, {ndraw} draws, mode={mode}')
    ego, dp, band, q, Rc, tl, deg, ncell = gather(wells, mode, C.VN_RESID)
    C.log(f'[validate] {ncell:,} cells, {len(ego):,} edges [{time.time()-t0:.0f}s]')

    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    obs, (G0, Gdn0, Gnn0, NtR0, XtR0, sc0) = fit(ego, dp, band, q, Rc, tl, deg, ncell, UG,
                                                 lam_r, lam_b)
    C.log(f'[validate] observed refit done [{time.time()-t0:.0f}s]')

    # frozen information matrix, exactly as vn_perm uses it
    A0 = np.zeros((P + NB, P + NB))
    A0[:P, :P] = G0; A0[:P, P:] = Gdn0; A0[P:, :P] = Gdn0.T; A0[P:, P:] = Gnn0
    A0[np.arange(P), np.arange(P)] += lam_r * sc0
    L = J.range_penalty_block(NB) * lam_b * sc0
    for b1 in range(NB):
        for b2 in range(NB):
            if L[b1, b2]:
                idx = np.arange(NG) * NB
                A0[idx + b1, idx + b2] += L[b1, b2]
    A0[P:, P:] += 1e-9 * np.eye(NB)
    cho0 = sla.cho_factor(A0, lower=True, check_finite=False)
    del A0

    base = np.argsort(BLOCK, kind='stable')
    rng = np.random.default_rng(C.SEED_PERM)
    FU = []; AP = []; drift = []
    for i in range(ndraw):
        key = BLOCK * (1 << 22) + (rng.random(len(UG)) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        lp = np.empty_like(UG); lp[base] = UG[o]
        full, (Gp, Gdnp, _, _, XtRp, _) = fit(ego, dp, band, q, Rc, tl, deg, ncell, lp,
                                              lam_r, lam_b)
        appr = sla.cho_solve(cho0, np.vstack([XtRp, NtR0]), check_finite=False)[:P] \
                  .reshape(NG, NB, NCH)
        FU.append(full); AP.append(appr)
        drift.append(float(np.linalg.norm(Gp - G0) / max(np.linalg.norm(G0), 1e-12)))
        if (i + 1) % 5 == 0:
            C.log(f'   draw {i+1}/{ndraw}  G-drift {drift[-1]:.4f} [{time.time()-t0:.0f}s]')

    FU = np.array(FU); AP = np.array(AP)
    ph = slice(0, C.NPC); ge = slice(C.NPC, NCH)

    def zs(D):
        mu = D.mean(0); sd = np.sqrt(np.maximum(D.var(0), 1e-300))
        return (obs - mu) / sd

    zf, za = zs(FU), zs(AP)
    ok = np.isfinite(zf) & np.isfinite(za)
    out = dict(
        mode=mode, nwell=nwell, ndraw=ndraw, ncell=int(ncell), nedge=int(len(ego)),
        lam_ridge=lam_r, lam_range=lam_b,
        G_drift_mean=float(np.mean(drift)), G_drift_max=float(np.max(drift)),
        null_sd_ratio_pheno=float(np.median(AP[:, :, :, ph].std(0) /
                                            np.maximum(FU[:, :, :, ph].std(0), 1e-30))),
        null_sd_ratio_geom=float(np.median(AP[:, :, :, ge].std(0) /
                                           np.maximum(FU[:, :, :, ge].std(0), 1e-30))),
        z_corr_pheno=float(np.corrcoef(zf[:, :, ph][ok[:, :, ph]],
                                       za[:, :, ph][ok[:, :, ph]])[0, 1]),
        z_corr_geom=float(np.corrcoef(zf[:, :, ge][ok[:, :, ge]],
                                      za[:, :, ge][ok[:, :, ge]])[0, 1]),
        lambda_full_pheno=C.genomic_lambda(zf[:, :, ph].ravel()),
        lambda_appr_pheno=C.genomic_lambda(za[:, :, ph].ravel()),
        lambda_full_geom=C.genomic_lambda(zf[:, :, ge].ravel()),
        lambda_appr_geom=C.genomic_lambda(za[:, :, ge].ravel()),
        note=('null_sd_ratio < 1 means the approximation UNDERSTATES the null spread and therefore '
              'INFLATES z. Compare per channel family: the two behave differently.'))
    C.jdump(out, f'{C.VN_PERM}/score_approx_validation_{mode}.json')
    for k, v in out.items():
        if k != 'note':
            C.log(f'   {k}: {v}')
    C.log(f'[validate] done [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
