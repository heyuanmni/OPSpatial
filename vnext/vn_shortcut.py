"""vNext -- shortcut / leakage diagnostics on the REAL data.

Three questions, each answered with a number rather than an argument:

  1. How much of the graph does hard same-guide exclusion actually DISCARD?  A "shortcut-free"
     result obtained by throwing away 40% of the edges is a different claim from one obtained by
     modelling them correctly, and the distinction has to be stated.
  2. Does the cross-fitted residual STILL predict the recipient's own guide/gene above a held-out
     baseline?  If it does, some autonomous signal survives into the outcome.
  3. Can the recipient's own perturbation be predicted from its NEIGHBOURHOOD alone, and how does
     that depend on clone handling and on how the data are split?

Zero identity information is NOT an optimisation target -- genuine receiver-specific biology may
remain.  These are diagnostics, and the trade-offs are reported.

usage:  vn_shortcut.py [nwell]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_q as Q

NCH = C.NCH


def edge_accounting(wells):
    """What each clone-handling rule keeps and discards, per band."""
    tot = np.zeros(C.NB); same_g = np.zeros(C.NB); same_p = np.zeros(C.NB)
    for w in wells:
        ego, alt, band, b = Q.edges(w)
        gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
        sg = gid[ego] == gid[alt]; sp = pat[ego] == pat[alt]
        for bb in range(C.NB):
            m = band == bb
            tot[bb] += m.sum(); same_g[bb] += (m & sg).sum(); same_p[bb] += (m & sp).sum()
    return dict(total_edges=tot.tolist(), same_guide=same_g.tolist(),
                same_patch=same_p.tolist(),
                frac_discarded_hard_clone=(same_g / np.maximum(tot, 1)).tolist(),
                frac_discarded_known_lineage=(same_p / np.maximum(tot, 1)).tolist(),
                overall_frac_discarded_hard_clone=float(same_g.sum() / max(tot.sum(), 1)),
                overall_frac_discarded_known_lineage=float(same_p.sum() / max(tot.sum(), 1)))


def residual_predicts_own(wells, root, require_crossfit=True):
    """Out-of-fold R^2 of the recipient's own GENE dummies on its residual.

    Fitted on training plates, evaluated on held-out plates, so a positive value means autonomous
    signal genuinely survived the residualisation rather than being refitted in sample.
    """
    I = C.idx()
    tr_Y = []; te_Y = []; tr_g = []; te_g = []
    for w in wells:
        z = C.load_resid(w, require_crossfit=require_crossfit, root=root)
        R = z['R'].astype(np.float64)
        b = np.load(f'{C.B14}/{w}.npz')
        lo, hi = C.well_slice(w)
        UG = I['UG'][lo:hi].astype(np.int64)
        gene = UG[b['pat'].astype(np.int64)][:len(R)]
        if C.is_train_well(w):
            tr_Y.append(R); tr_g.append(gene)
        else:
            te_Y.append(R); te_g.append(gene)
    Ytr = np.vstack(tr_Y); gtr = np.concatenate(tr_g)
    Yte = np.vstack(te_Y); gte = np.concatenate(te_g)
    NG = len(C.genes())
    n = np.bincount(gtr, minlength=NG).astype(float)
    s = np.stack([np.bincount(gtr, weights=Ytr[:, c], minlength=NG) for c in range(NCH)], 1)
    kap = 50.0
    mu = Ytr.mean(0)
    w_ = (n / (n + kap))[:, None]
    mhat = w_ * (s / np.maximum(n, 1)[:, None]) + (1 - w_) * mu[None, :]
    pred = mhat[gte]
    sse = ((Yte - pred) ** 2).sum(0)
    sst = ((Yte - Yte.mean(0)) ** 2).sum(0)
    return dict(r2_per_channel=(1 - sse / np.maximum(sst, 1e-300)).tolist(),
                r2_pooled=float(1 - sse.sum() / max(sst.sum(), 1e-300)),
                n_train=int(len(Ytr)), n_test=int(len(Yte)))


def neighbour_identity(wells, root, modes=('none', 'hard_clone', 'known_lineage', 'adaptive'),
                       nsub=40000, seed=C.SEED_SHORTCUT):
    """Predict the recipient's own gene from its NEIGHBOUR-derived representation only.

    Splits: cell-random (WRONG -- clone-mates straddle the split), patch-random, and plate.
    Compared with a patch-label permutation null.
    """
    rng = np.random.default_rng(seed)
    I = C.idx()
    qtab = Q.load_q()[0]
    out = {}
    NB_ = C.NB
    for mode in modes:
        NBrep = []; GEN = []; PAT = []; PLATE = []
        for w in wells:
            ego, alt, band, b = Q.edges(w)
            gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
            lo, hi = C.well_slice(w)
            UG = I['UG'][lo:hi].astype(np.int64)
            ps = np.bincount(pat, minlength=hi - lo).astype(np.int64)
            q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], band,
                          ps[pat[alt]], qtab if mode == 'adaptive' else None)
            k = q > 0
            e, a, qq = ego[k], alt[k], q[k]
            z = C.load_resid(w, require_crossfit=False, root=root)
            R = z['R'].astype(np.float64)
            n = len(R)
            acc = np.zeros((n, NCH)); cnt = np.zeros(n)
            for c in range(NCH):
                acc[:, c] = np.bincount(e, weights=qq * R[a, c], minlength=n)
            cnt = np.bincount(e, weights=qq, minlength=n)
            rep = acc / np.maximum(cnt, 1e-9)[:, None]
            keep = cnt > 0
            NBrep.append(rep[keep]); GEN.append(UG[pat][keep]); PAT.append(pat[keep] + lo)
            PLATE.append(np.full(keep.sum(), C.plates().index(C.plate_of(w))))
        X = np.vstack(NBrep); g = np.concatenate(GEN); p = np.concatenate(PAT)
        pl = np.concatenate(PLATE)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

        def acc1nn(tr_mask, ntr=120000, nte=12000):
            # Brute-force cosine 1-NN via BLAS.  A kd-tree is the wrong structure at 44
            # dimensions: it degenerates to a full scan with per-node overhead and the query
            # never finishes.  X is L2-normalised, so nearest neighbour == largest dot product.
            tr = np.flatnonzero(tr_mask); te = np.flatnonzero(~tr_mask)
            if len(tr) == 0 or len(te) == 0:
                return float('nan')
            if len(te) > nte:
                te = rng.choice(te, nte, replace=False)
            if len(tr) > ntr:
                tr = rng.choice(tr, ntr, replace=False)
            A = np.ascontiguousarray(X[tr]); B = np.ascontiguousarray(X[te])
            hit = 0
            for i in range(0, len(B), 2000):
                nn = np.argmax(B[i:i + 2000] @ A.T, axis=1)
                hit += int((g[tr[nn]] == g[te[i:i + 2000]]).sum())
            return float(hit / len(te))

        cell_tr = rng.random(len(X)) < 0.7
        up = np.unique(p); pm = rng.random(len(up)) < 0.7
        patch_tr = pm[np.searchsorted(up, p)]
        plate_tr = pl < 4
        gp = g.copy()
        # permutation null: relabel patches -> genes within tile, keep the graph fixed
        BLOCK = I['BLOCK'].astype(np.int64); UGa = I['UG'].astype(np.int64)
        base = np.argsort(BLOCK, kind='stable')
        key = BLOCK * (1 << 22) + (rng.random(len(UGa)) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable')
        lp = np.empty_like(UGa); lp[base] = UGa[o]
        g_save = g.copy(); g = lp[p]
        null_acc = acc1nn(patch_tr)
        g = g_save
        out[mode] = dict(cell_split=acc1nn(cell_tr), patch_split=acc1nn(patch_tr),
                         plate_split=acc1nn(plate_tr), permuted_null=null_acc,
                         chance=float(1.0 / len(np.unique(g))), n=int(len(X)))
        C.log(f'   {mode:<14} cell {out[mode]["cell_split"]:.4f}  '
              f'patch {out[mode]["patch_split"]:.4f}  plate {out[mode]["plate_split"]:.4f}  '
              f'null {out[mode]["permuted_null"]:.4f}  chance {out[mode]["chance"]:.5f}')
    return out


if __name__ == '__main__':
    nwell = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    wells = C.wells()[:nwell]
    t0 = time.time()
    C.log(f'[shortcut] {len(wells)} wells')
    ea = edge_accounting(wells)
    C.log(f"[shortcut] hard_clone discards {100*ea['overall_frac_discarded_hard_clone']:.1f}% "
          f"of candidate edges; known_lineage discards "
          f"{100*ea['overall_frac_discarded_known_lineage']:.1f}%")
    rp = residual_predicts_own(C.wells(), C.VN_RESID)
    C.log(f"[shortcut] held-out R^2 of own-gene mean on the CROSS-FITTED residual: "
          f"{rp['r2_pooled']:.5f}")
    rp_in = residual_predicts_own(C.wells(), f'{C.VN_RESID}_insample_total',
                                  require_crossfit=False)
    C.log(f"[shortcut] ... on the IN-SAMPLE residual:                              "
          f"{rp_in['r2_pooled']:.5f}")
    rp_none = residual_predicts_own(C.wells(), f'{C.VN_RESID}_none_total',
                                    require_crossfit=False)
    C.log(f"[shortcut] ... with NO autonomous removal:                             "
          f"{rp_none['r2_pooled']:.5f}")
    C.log('[shortcut] neighbour-only identity prediction:')
    ni = neighbour_identity(wells, C.VN_RESID)
    C.jdump(dict(nwell=nwell, edge_accounting=ea,
                 residual_predicts_own_gene=dict(crossfit=rp, insample=rp_in, none=rp_none),
                 neighbour_identity=ni,
                 note=('Zero identity information is NOT an optimisation target; genuine '
                       'receiver-specific biology may remain. These are diagnostics.')),
            f'{C.VN}/shortcut_diagnostics.json')
    C.log(f'[shortcut] done [{time.time()-t0:.0f}s]')
