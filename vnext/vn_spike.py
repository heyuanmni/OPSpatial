"""vNext -- minimum detectable effect, by spiking a KNOWN spillover into the REAL data.

Everything measured so far is consistent with two very different worlds: either there is no
cell-contact spillover in these screens, or there is one and this design cannot see it.  A null
result cannot distinguish them.  A spike-in can.

METHOD.  Take the real graph, the real clone structure, the real residuals, and add a synthetic
spillover to a set of randomly chosen genes:

    R_i  ->  R_i  +  delta * sum_j q_ij K_0(d_ij) 1[gene(j)=g] * v_g

with v_g a random unit direction in the 40-PC space and delta expressed in units of the per-cell
residual SD.  Then run the ORDINARY pipeline -- same permutation null, same threshold -- and ask
what fraction of spiked genes are recovered.

WHY IT IS CHEAP.  U[patch, band, channel] is LINEAR in the residual, so U(R + dR) = U(R) + U(dR).
One accumulation pass over the spike direction gives U_spike; every delta is then U_obs +
delta * U_spike, and the permutation machinery is unchanged.  A whole power curve costs one pass
plus one permutation run per delta.

The output is the sentence the project currently cannot write: "a contact spillover of X% of a
cell's phenotypic SD would have been detected in Y% of genes."

usage:  vn_spike.py [mode] [nspike] [nperm]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_joint as J
import vn_kernels as K
from scipy.stats import norm

NG = len(C.genes()); NB = C.NB; NCH = C.NCH; NPC = C.NPC
DELTAS = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'hard_clone'
    nspike = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    nperm = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    t0 = time.time()

    ref = np.load(f'{C.VN_PERM}/{mode}_marginal_block.npz', allow_pickle=True)
    nb = ref['n_band']
    adm, real = C.admit(nb[:, 0])
    rng = np.random.default_rng(C.SEED_SIM + 99)
    cand = np.flatnonzero(real)
    spike = rng.choice(cand, size=min(nspike, len(cand)), replace=False)
    is_spike = np.zeros(NG, bool); is_spike[spike] = True
    V = np.zeros((NG, NPC))
    V[spike] = rng.standard_normal((len(spike), NPC))
    V[spike] /= np.linalg.norm(V[spike], axis=1, keepdims=True)
    C.log(f'[spike] {len(spike)} spiked genes of {real.sum()} testable')

    I = C.idx(); UG = I['UG'].astype(np.int64); BLOCK = I['BLOCK'].astype(np.int64)
    NU = len(UG)

    # ---- one pass: accumulate U for the unit-delta spike direction -----------------------
    cache = f'{C.VN_JOINT}/U_spike_{mode}.npy'
    sdcache = f'{C.VN_JOINT}/spike_sd_{mode}.npy'
    if os.path.exists(cache):
        Us = np.load(cache); resid_sd = float(np.load(sdcache))
        C.log(f'[spike] cached spike statistic [{time.time()-t0:.0f}s]')
    else:
        Us = np.zeros((NU, NB, NCH), np.float32)
        ss = 0.0; nn = 0
        for w in C.wells():
            z = np.load(f'{C.VN_EXP}_{mode}/{w}.npz')
            ip, ind, dat = z['indptr'], z['indices'], z['data']
            ncell = int(z['ncell']); gtile = z['tile'].astype(np.int64)
            rz = C.load_resid(w, require_crossfit=False, root=C.VN_RESID)
            R = rz['R'].astype(np.float64)
            ss += float((R[:, :NPC] ** 2).sum()); nn += ncell * NPC

            # dR_i = sum over CONTACT-band exposures of delta_g * v_g
            rows = np.repeat(np.arange(ncell), np.diff(ip))
            band = ind % NB; gene = ind // NB
            m = band == 0
            dR = np.zeros((ncell, NCH))
            np.add.at(dR, rows[m], dat[m].astype(np.float64)[:, None] * V[gene[m]] *
                      is_spike[gene[m]][:, None] @ np.eye(NPC, NCH))
            # block-centre exactly as the real residual is centred
            ut, tl = np.unique(gtile, return_inverse=True)
            cnt = np.maximum(np.bincount(tl, minlength=len(ut)), 1).astype(float)
            dR -= (np.stack([np.bincount(tl, weights=dR[:, c], minlength=len(ut))
                             for c in range(NCH)], 1) / cnt[:, None])[tl]

            import vn_q as Q
            ego, alt, bandv, b = Q.edges(w)
            gid = b['gid'].astype(np.int64); pat = b['pat'].astype(np.int64)
            lo, hi = C.well_slice(w)
            ps = np.bincount(pat, minlength=hi - lo).astype(np.int64)
            qtab = Q.load_q()[0] if mode == 'adaptive' else None
            q = Q.apply_q(mode, gid[ego], gid[alt], pat[ego], pat[alt], bandv,
                          ps[pat[alt]], qtab)
            k = q > 0
            K.edge_accumulate(ego[k], (pat[alt[k]] + lo).astype(np.int64),
                              bandv[k].astype(np.int64), q[k],
                              np.ascontiguousarray(dR), Us, NB)
            C.log(f'   {w} [{time.time()-t0:.0f}s]')
        resid_sd = float(np.sqrt(ss / nn))
        np.save(cache, Us); np.save(sdcache, np.float64(resid_sd))
    C.log(f'[spike] per-cell residual SD = {resid_sd:.4f}')

    Uo = np.load(J.upath(mode, ''), mmap_mode='r')
    U2o = np.ascontiguousarray(np.asarray(Uo).reshape(NU, NB * NCH))
    U2s = np.ascontiguousarray(Us.reshape(NU, NB * NCH).astype(np.float64))
    W = np.load(f'{C.VN_JOINT}/pcnt_{mode}.npy')
    del Us

    ph = np.array([b * NCH + f for b in range(NB) for f in range(NPC)])
    base = np.argsort(BLOCK, kind='stable')
    rows = []
    for d in DELTAS:
        dd = d * resid_sd                       # delta in units of per-cell residual SD
        U2 = U2o + dd * U2s

        def stat(lab):
            S = np.zeros((NG, NB * NCH)); n = np.zeros((NG, NB))
            K.patch_to_gene(lab, U2, S)
            for bb in range(NB):
                K.patch_to_gene_count(lab, W[:, bb], n[:, bb])
            return (S.reshape(NG, NB, NCH) / np.maximum(n, 1)[:, :, None]).reshape(NG, -1)

        obs = stat(UG)
        rngp = np.random.default_rng(C.SEED_PERM)
        acc = np.zeros_like(obs); acc2 = np.zeros_like(obs)
        for i in range(nperm):
            key = BLOCK * (1 << 22) + (rngp.random(NU) * (1 << 22)).astype(np.int64)
            o = np.argsort(key, kind='stable')
            lp = np.empty_like(UG); lp[base] = UG[o]
            e = stat(lp); acc += e; acc2 += e * e
        mu = acc / nperm; sd = np.sqrt(np.maximum(acc2 / nperm - mu * mu, 1e-300))
        Z = (obs - mu) / sd
        zb = float(norm.isf(0.05 / (2 * real.sum() * Z.shape[1])))
        called = real & (np.abs(Z[:, ph]) > zb).any(1)
        power = float(called[is_spike & real].mean())
        fp = float(called[real & ~is_spike].mean())
        rows.append(dict(delta_sd_units=d, power=power, false_positive=fp,
                         n_spiked=int((is_spike & real).sum()),
                         n_called_spiked=int((called & is_spike).sum()),
                         n_called_total=int(called.sum())))
        C.log(f'  delta {d:>5.2f} SD   power {power:>6.1%}   background call rate {fp:>6.2%}   '
              f'({int((called&is_spike).sum())}/{int((is_spike&real).sum())} spiked genes) '
              f'[{time.time()-t0:.0f}s]')

    C.jdump(dict(mode=mode, nspike=int(len(spike)), nperm=nperm,
                 residual_sd=resid_sd, rows=rows,
                 note=('Spillover spiked into the contact band of the REAL data (real graph, real '
                       'clones, real residuals), then recovered with the ordinary pipeline. '
                       'delta is in units of the per-cell residual SD.')),
            f'{C.VN}/spike_power_{mode}.json')
    C.log(f'[spike] wrote {C.VN}/spike_power_{mode}.json [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
