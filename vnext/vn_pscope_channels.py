"""vNext -- PERISCOPE channel-resolved spatial-only neighbour statistic, for cross-screen PC hits.

Mirror of the Funk channel-resolved pass (the 58-feature block inside vn_gh2ax.py), built on
PERISCOPE's OWN native channels so each screen is analysed with everything it measures:

  Funk       DAPI / tubulin / phalloidin x 7 moments x {cell, nucleus} + 16 AreaShape   = 58
  PERISCOPE  DAPI / Phalloidin / ConA / Mito / WGA x 21 intensity moments + 20 AreaShape = 125

Identical estimator on both sides: contact band only, different-guide edges only, band-0 neighbour
degree partialled out of the site-centred outcome (label-invariant, so the randomization test stays
exact), donor patch labels permuted within site x clone-size strata, and the olfactory-receptor
cutting-control profile subtracted INSIDE every draw before standardisation.

PCA loadings are fitted once on the observed per-gene signature and every permutation draw is
projected through the SAME loadings, so PC scores carry an exact per-gene null.  Draws are projected
on the fly rather than stored (200 x 20,422 x 125 would be 2 GB).

Artefact: /mnt/PERISCOPE/vnext/channel_pc_<ds>.npz
usage: vn_pscope_channels.py [HeLa|A549] [nperm]
"""
import os, sys, re, glob, time, collections
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K

DS = sys.argv[1] if len(sys.argv) > 1 else 'HeLa'
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 200
PREP = '/mnt/PERISCOPE/step19rich/prep'
OUT = '/mnt/PERISCOPE/vnext'
PX_UM = 0.3351
CONTACT = C.BANDS_UM[0][1]
NPC_GL, NPC_CH = 10, 3
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')
CHANNELS = ['DAPI', 'Phalloidin', 'ConA', 'Mito', 'WGA']


def chan_of(f):
    hits = [c for c in CHANNELS if c.lower() in f.lower()]
    return hits[0] if len(hits) == 1 else ('cross' if len(hits) > 1 else 'shape')


def pick_feats(fn):
    sel = [f for f in fn if f.split('_')[1] in ('Intensity', 'AreaShape')]
    return [f for f in sel if chan_of(f) != 'cross']


def prep(M, code):
    M = np.asarray(M, np.float64)
    lo = np.nanquantile(M, 1e-3, axis=0); hi = np.nanquantile(M, 1 - 1e-3, axis=0)
    M = np.clip(np.nan_to_num(M), lo, hi)
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    M = M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                       for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    sd = M.std(0); sd[sd <= 0] = 1.0
    return M / sd


def partial(R, deg, code):
    nc = int(code.max()) + 1
    cnt = np.maximum(np.bincount(code, minlength=nc), 1).astype(float)
    def ctr(M):
        return M - (np.stack([np.bincount(code, weights=M[:, c], minlength=nc)
                              for c in range(M.shape[1])], 1) / cnt[:, None])[code]
    Rc = ctr(R); Dc = ctr(np.asarray(deg, np.float64).reshape(-1, 1))
    G = Dc.T @ Dc; G[np.diag_indices_from(G)] += 1e-9 * max(np.trace(G) / G.shape[0], 1e-12)
    return Rc - Dc @ np.linalg.solve(G, Dc.T @ Rc)


def main():
    t0 = time.time()
    files = sorted(glob.glob(f'{PREP}/{DS}__*.npz'))
    z0 = np.load(files[0], allow_pickle=True)
    fn = [str(x) for x in z0['featnames']]
    FE = pick_feats(fn); col = [fn.index(f) for f in FE]
    chan = np.array([chan_of(f) for f in FE])
    print(f'{DS}: {len(files)} files, {len(FE)} features '
          f'({dict(collections.Counter(chan))})', flush=True)

    genes = np.load(f'{OUT}/perm_{DS}_marginal_block.npz', allow_pickle=True)['genes'].astype(str)
    gidx = {g: i for i, g in enumerate(genes)}; NG = len(genes)

    Us, LAB, PCN = [], [], []
    for f in files:
        z = np.load(f, allow_pickle=True)
        M = np.asarray(z['feats'][:, col], np.float64)
        site = z['site'].astype(np.int64)
        us, sc = np.unique(site, return_inverse=True); sc = sc.astype(np.int64)
        R = prep(M, sc); del M
        cand, cd = z['cand'], z['cdist']; n, Kc = cand.shape
        guide = z['guide'].astype(np.int64); pat = z['patch'].astype(np.int64)
        npz_ = int(z['npatch'])
        ego = np.repeat(np.arange(n, dtype=np.int64), Kc); alt = cand.ravel().astype(np.int64)
        d = cd.ravel().astype(np.float64) * PX_UM
        inb = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < CONTACT)
        deg = np.bincount(ego[inb], minlength=n).astype(np.float64)
        R = partial(R, deg, sc)
        m = inb & (guide[np.maximum(ego, 0)] != guide[np.maximum(alt, 0)])
        e2, a2 = ego[m], alt[m]
        U = np.zeros((npz_, 1, len(FE)), np.float32)
        K.edge_accumulate(e2, pat[a2], np.zeros(len(e2), np.int64), np.ones(len(e2)),
                          np.ascontiguousarray(R), U, 1)
        lab = np.zeros(npz_, np.int64)
        lab[pat] = np.array([gidx[g] for g in z['gene'].astype(str)], np.int64)
        Us.append(U.reshape(npz_, len(FE)))
        LAB.append(lab)
        PCN.append(np.bincount(pat, minlength=npz_).astype(np.float64))   # clone size
        del U, R, z
        print(f'   {os.path.basename(f)} patches={npz_} edges={len(e2)} [{time.time()-t0:.0f}s]', flush=True)

    U = np.ascontiguousarray(np.vstack(Us).astype(np.float64)); del Us
    lab = np.concatenate(LAB).astype(np.int64)
    pcn = np.concatenate(PCN)
    # weight = number of contributing edges per patch (recomputed as edge count into that patch)
    W = np.zeros(len(lab))
    off = 0
    for f in files:
        z = np.load(f, allow_pickle=True)
        cand, cd = z['cand'], z['cdist']; n, Kc = cand.shape
        guide = z['guide'].astype(np.int64); pat = z['patch'].astype(np.int64); npz_ = int(z['npatch'])
        ego = np.repeat(np.arange(n, dtype=np.int64), Kc); alt = cand.ravel().astype(np.int64)
        d = cd.ravel().astype(np.float64) * PX_UM
        inb = (alt >= 0) & np.isfinite(d) & (d >= 0) & (d < CONTACT)
        m = inb & (guide[np.maximum(ego, 0)] != guide[np.maximum(alt, 0)])
        W[off:off + npz_] = np.bincount(pat[alt[m]], minlength=npz_)
        off += npz_; del z
    print(f'U {U.shape}  patches {len(lab)}  [{time.time()-t0:.0f}s]', flush=True)

    ORG = np.array([bool(ORPAT.match(g)) for g in genes])
    ntc = np.array([g.lower().startswith('nontarget') for g in genes])
    real = ~ORG & ~ntc

    def stat(L):
        S = np.zeros((NG, U.shape[1])); nn = np.zeros(NG)
        K.patch_to_gene(L, U, S); K.patch_to_gene_count(L, W, nn)
        E = S / np.maximum(nn, 1)[:, None]
        return E - E[ORG].mean(0, keepdims=True), nn

    obs, nobs = stat(lab)
    # site index per patch, for strata
    SITE = np.zeros(len(lab), np.int64); off = 0
    for i, f in enumerate(files):
        z = np.load(f, allow_pickle=True)
        pat = z['patch'].astype(np.int64); site = z['site'].astype(np.int64); npz_ = int(z['npatch'])
        s = np.zeros(npz_, np.int64); s[pat] = site
        SITE[off:off + npz_] = s + i * 10000; off += npz_; del z
    strat = SITE * 6 + np.digitize(pcn, [2, 3, 5, 9, 17])
    base = np.argsort(strat, kind='stable')

    # PCA loadings on observed (real genes), global and per channel
    def fit(idx, npc):
        X = obs[:, idx]; mu = X[real].mean(0)
        Uu, s, Vt = np.linalg.svd(X[real] - mu, full_matrices=False)
        return mu, Vt[:npc].T, (s ** 2 / (s ** 2).sum())[:npc]
    L = {'global': (np.arange(len(FE)), NPC_GL)}
    for c in CHANNELS + ['shape']:
        ii = np.where(chan == c)[0]
        if len(ii) >= 4:
            L[c] = (ii, NPC_CH)
    FIT = {k: fit(ii, npc) for k, (ii, npc) in L.items()}
    Pobs = {k: (obs[:, L[k][0]] - FIT[k][0]) @ FIT[k][1] for k in L}

    acc = {k: np.zeros_like(Pobs[k]) for k in L}
    acc2 = {k: np.zeros_like(Pobs[k]) for k in L}
    facc = np.zeros_like(obs); facc2 = np.zeros_like(obs)
    rng = np.random.default_rng(C.SEED_PERM_STRAT + 777)
    t1 = time.time()
    for i in range(NPERM):
        key = strat * (1 << 22) + (rng.random(len(lab)) * (1 << 22)).astype(np.int64)
        o = np.argsort(key, kind='stable'); lp = np.empty_like(lab); lp[base] = lab[o]
        e, _ = stat(lp)
        facc += e; facc2 += e * e
        for k in L:
            p = (e[:, L[k][0]] - FIT[k][0]) @ FIT[k][1]
            acc[k] += p; acc2[k] += p * p
        if (i + 1) % 25 == 0:
            print(f'   perm {i+1}/{NPERM} [{time.time()-t1:.0f}s]', flush=True)

    save = dict(genes=genes, feats=np.array(FE), chan=chan, obs=obs, n=nobs,
                is_or=ORG, is_ntc=ntc, nperm=NPERM)
    fmu = facc / NPERM; fsd = np.sqrt(np.maximum(facc2 / NPERM - fmu * fmu, 1e-300))
    save['z_feat'] = (obs - fmu) / fsd
    for k in L:
        mu = acc[k] / NPERM; sd = np.sqrt(np.maximum(acc2[k] / NPERM - mu * mu, 1e-300))
        save[f'P_{k}'] = Pobs[k]; save[f'Z_{k}'] = (Pobs[k] - mu) / sd
        save[f'V_{k}'] = FIT[k][1]; save[f've_{k}'] = FIT[k][2]; save[f'idx_{k}'] = L[k][0]
    np.savez(f'{OUT}/channel_pc_{DS}.npz', **save)
    print(f'wrote {OUT}/channel_pc_{DS}.npz [{time.time()-t0:.0f}s]')


if __name__ == '__main__':
    main()
