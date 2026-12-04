"""vNext -- synthetic positive controls: power to recover a KNOWN sender effect.

Call counts cannot adjudicate between estimators (they depend on the scoring norm and on each
estimator's conservatism, and they reverse under defensible alternatives), and split-half
reliability measures precision rather than power. With planted effects we know ground truth, so
power and false-discovery rate are both directly measurable.

DESIGN. Effects are planted exactly as the model parameterises a sender effect:

    x_i  <-  x_i  +  mean_{j in N_i} delta_{g_j}          (different-guide edges only)

so gene g's true sender contrast IS delta_g. Everything else about the data is untouched --
clonal adjacency, density structure, tile effects, support imbalance and the real biological
signal all remain, which is the point: a benchmark on synthetic data would not test the confounds
the estimators actually face.

ONE FIT GIVES THE WHOLE POWER CURVE. Each spike gene gets its own delta, so magnitudes can be
assigned to disjoint gene groups and swept simultaneously rather than one fit per level. Groups are
additionally stratified across support quintiles, because the open question is whether the learned
model's shrinkage advantage is concentrated where per-gene support is thin -- that is where PCA's
reliability collapsed (0.16 vs 0.49-0.60) and where the closed form is expected to fail first.

SCALE. Magnitudes are multiples of the observed median real sender-contrast magnitude, so "1x"
means "an effect the size of a typical real one".

Genes not spiked serve as negatives. Some of them carry real sender effects, which makes the
measured FDR conservative rather than anti-conservative -- stated rather than hidden.

usage: vn_cond_spike.py make [nper] [seed]     -- write the spike definition
       vn_cond_spike.py pca                    -- closed-form arm on spiked data
       vn_cond_spike.py score                  -- power/FDR for whatever arms exist
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
CACHE = os.environ.get('CACHE', f'{VN}/cond_cache_mknn4')
PREPLANTED = os.environ.get('PREPLANTED', '') == '1'   # raw arm: spike already inside the cache
OUTTAG = os.environ.get('OUTTAG', 'pca')
SPIKE = f'{VN}/spike_def.npz'
MAGS = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
NPC = 40
MODE = sys.argv[1] if len(sys.argv) > 1 else 'score'
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
WELLS = sorted(f for f in glob.glob(f'{CACHE}/*.npz') if not os.path.basename(f).startswith('_'))


def load_meta():
    OW, PL, EG, AL, ES, NF = [], [], [], [], [], None
    off = 0
    for f in WELLS:
        z = np.load(f); n = z['X'].shape[0]; NF = z['X'].shape[1]
        OW.append(z['own']); PL.append(np.full(n, int(z['plate']), np.int8))
        EG.append(z['ego'].astype(np.int64) + off); AL.append(z['alt'].astype(np.int64) + off)
        ES.append(z['esame']); off += n; del z
    return (np.concatenate(OW).astype(np.int64), np.concatenate(PL),
            np.concatenate(EG), np.concatenate(AL), np.concatenate(ES), NF, off)


if MODE == 'make':
    NPER = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 20260915
    own, plate, ego, alt, esame, NF, N = load_meta()
    dg = own[alt[~esame]]
    supp = np.bincount(dg, minlength=NG).astype(float)      # donor edges per gene = sender support
    ok = (~orm) & (~ntc) & (supp > 0)
    q = np.quantile(supp[ok], [.2, .4, .6, .8])
    quint = np.digitize(supp, q)
    rng = np.random.default_rng(SEED)
    # reference scale: median real sender-contrast magnitude, if a real fit exists
    ref = None
    for f in glob.glob(f'{VN}/cond_out_m1d/M1d_*.npz'):
        z = np.load(f, allow_pickle=True)
        if 'd_nbr' in z:
            v = np.linalg.norm(z['d_nbr'][:NG], axis=1); ref = float(np.median(v[ok])); break
    if ref is None:
        ref = 1.0
        print('WARNING: no real fit found, using arbitrary reference scale 1.0')
    print(f'reference sender magnitude (median real |V_g|): {ref:.4f}')
    sp_gene, sp_mag, sp_quint = [], [], []
    taken = set()
    for mi, mg in enumerate(MAGS):
        for qq in range(5):
            pool = np.where(ok & (quint == qq))[0]
            pool = np.array([g for g in pool if g not in taken])
            pick = rng.choice(pool, NPER // 5, replace=False)
            taken |= set(pick.tolist())
            sp_gene += pick.tolist(); sp_mag += [mg] * len(pick); sp_quint += [qq] * len(pick)
    sp_gene = np.array(sp_gene); sp_mag = np.array(sp_mag); sp_quint = np.array(sp_quint)
    # Plant WITHIN the top-40 PC subspace. A random direction in the full 192-d space is only
    # partly visible to a 40-component PCA, which would handicap the baseline for representational
    # rather than estimation reasons -- and real sender effects presumably do lie in high-variance
    # directions, which is why PCA works at all. This keeps the benchmark about the ESTIMATOR.
    sub_cells = []
    for f in WELLS[:6]:
        z = np.load(f); idx = rng.choice(z['X'].shape[0], 200_000, replace=False)
        sub_cells.append(np.asarray(z['X'][np.sort(idx)], np.float64)); del z
    A_ = np.concatenate(sub_cells); del sub_cells
    _u, _s, Vt = np.linalg.svd(A_ - A_.mean(0), full_matrices=False)
    B40 = Vt[:NPC]                                        # (40, NF) orthonormal rows
    D = np.zeros((NG, NF), np.float32)
    for g, mg in zip(sp_gene, sp_mag):
        c = rng.normal(size=NPC); c /= np.linalg.norm(c)
        v = c @ B40                                       # unit vector inside the PC span
        D[g] = (v / np.linalg.norm(v) * ref * mg).astype(np.float32)
    print(f'planted inside the top-{NPC} PC subspace')
    np.savez(SPIKE, delta=D, spike_gene=sp_gene, spike_mag=sp_mag, spike_quint=sp_quint,
             support=supp, quint=quint, ref=ref, mags=MAGS, basis=B40)
    print(f'planted {len(sp_gene)} spike genes: {len(MAGS)} magnitudes x 5 support quintiles '
          f'x {NPER//5} genes')
    print(f'wrote {SPIKE}')
    sys.exit(0)

S = np.load(SPIKE)
DELTA = S['delta'].astype(np.float64)
is_spike = np.zeros(NG, bool); is_spike[S['spike_gene']] = True

if MODE == 'pca':
    t0 = time.time()
    Xs, OW, PL, TI, EG, AL, ES = [], [], [], [], [], [], []
    off = 0
    for f in WELLS:
        z = np.load(f); n = z['X'].shape[0]
        Xs.append(np.asarray(z['X'], np.float32)); OW.append(z['own']); TI.append(z['tile'])
        PL.append(np.full(n, int(z['plate']), np.int8))
        EG.append(z['ego'].astype(np.int64) + off); AL.append(z['alt'].astype(np.int64) + off)
        ES.append(z['esame']); off += n; del z
    X = np.concatenate(Xs); del Xs
    own = np.concatenate(OW).astype(np.int64); tile = np.concatenate(TI).astype(np.int64)
    plate = np.concatenate(PL); ego = np.concatenate(EG); alt = np.concatenate(AL)
    esame = np.concatenate(ES)
    N, NF = X.shape
    # PLANT: x_i += mean over different-guide neighbours of delta_{g_j}
    k = ~esame
    e, a = ego[k], alt[k]
    cnt = np.bincount(e, minlength=N).astype(np.float64)
    add = np.zeros((N, NF), np.float32)
    dg = own[a]
    for c in range(NF):
        add[:, c] = (np.bincount(e, weights=DELTA[dg, c], minlength=N) /
                     np.maximum(cnt, 1)).astype(np.float32)
    if PREPLANTED:
        print('cache is pre-planted (raw arm) -- not adding again', flush=True)
    else:
        X += add
        print(f'planted post-prep; mean |added| = {np.abs(add).mean():.5f} '
              f'[{time.time()-t0:.0f}s]', flush=True)
    del add
    # ONE basis, shared by every fold. Building V separately per fold and then averaging the fold
    # contrasts averages vectors written in eight different coordinate systems, which partially
    # cancels them -- the same defect that made PCA look unreliable in vn_cond_fair.py. The basis
    # is plate-balanced and built once, so no fold's contrast is privileged and none is rotated
    # relative to the others.
    rsb = np.random.default_rng(11)
    sub = np.concatenate([rsb.choice(np.where(plate == pp)[0], 125_000, replace=False)
                          for pp in sorted(set(plate.tolist()))])
    A = X[sub].astype(np.float64); mu = A.mean(0)
    V = np.linalg.svd(A - mu, full_matrices=False)[2][:NPC].T
    del A
    print(f'  shared {NPC}-PC basis from {len(sub):,} plate-balanced cells '
          f'[{time.time()-t0:.0f}s]', flush=True)
    acc = []
    for FO in sorted(set(plate.tolist())):
        trm = plate != FO
        te = np.where(~trm)[0]
        P = np.empty((len(te), NPC))
        for b in range(0, len(te), 2_000_000):
            P[b:b+2_000_000] = (X[te[b:b+2_000_000]].astype(np.float64) - mu) @ V
        ow, tl = own[te], tile[te]
        nt = int(tl.max()) + 1; ct = np.maximum(np.bincount(tl, minlength=nt), 1)
        P -= (np.stack([np.bincount(tl, weights=P[:, c], minlength=nt)
                        for c in range(NPC)], 1) / ct[:, None])[tl]
        pos = np.full(N, -1, np.int64); pos[te] = np.arange(len(te))
        kk = (pos[ego] >= 0) & (pos[alt] >= 0) & (~esame)
        e2, a2 = pos[ego[kk]], pos[alt[kk]]; d2 = ow[a2]
        dc = np.maximum(np.bincount(d2, minlength=NG), 1)
        B = np.stack([np.bincount(d2, weights=P[e2, c], minlength=NG)
                      for c in range(NPC)], 1) / dc[:, None]
        acc.append(B - B[orm].mean(0, keepdims=True))
        print(f'  fold {FO} [{time.time()-t0:.0f}s]', flush=True)
    # Store the contrast back-projected into the 192-d feature space as well. V has orthonormal
    # columns, so ||B @ V.T|| == ||B|| exactly -- nothing is gained or lost in magnitude -- but
    # it puts PCA in the same space as the networks and the planted delta, so direction
    # recovery (cos) becomes comparable across arms instead of undefined for this one.
    C40 = np.mean(acc, 0)
    np.savez(f'{VN}/spike_{OUTTAG}.npz', contrast=C40 @ V.T, contrast_pc=C40,
             basis=V, perfold=np.stack(acc))
    print(f'wrote {VN}/spike_{OUTTAG}.npz')
    sys.exit(0)

# ---------------- scoring ----------------
own, plate, ego, alt, esame, NF, N = load_meta()
supp = S['support']; quint = S['quint']
m = (~orm) & (~ntc) & (supp > 0)
rng = np.random.default_rng(20260915)
# Arms are discovered by tag rather than hard-coded, because the spike is planted two ways and
# both have to be scored side by side: POST plants into the prepped matrix (the model's own target
# space), RAW plants into the CellProfiler table before prep(), so tile-centring and standardisation
# attenuate it exactly as they attenuate a real effect. A method that only wins on POST is winning
# in a space the real data never occupies.
def _tag(path, prefix):
    t = os.path.basename(path)[len(prefix):].split('.')[0].strip('_')
    return t or 'post'


ARMS = {}
for f in sorted(glob.glob(f'{VN}/spike_pca*.npz')):
    ARMS[f'PCA[{_tag(f, "spike_pca")}]'] = np.load(f)['contrast']
for d in sorted(glob.glob(f'{VN}/cond_out_spike*')):
    if not os.path.isdir(d):
        continue
    for arch in ('M1d', 'M1n'):
        dl = {}
        for f in glob.glob(f'{d}/{arch}_*.npz'):
            z = np.load(f, allow_pickle=True)
            if 'd_nbr' in z and int(z.get('perm', 0)) == 0:
                dl[int(z['fold'])] = np.asarray(z['d_nbr'][:NG], np.float64)
        if dl:
            ARMS[f'{arch}[{_tag(d, "cond_out_spike")}]'] = np.mean([dl[f] for f in sorted(dl)], 0)
            print(f'  {arch}[{_tag(d, "cond_out_spike")}]: {len(dl)} folds', flush=True)
if not ARMS:
    print('no spiked arms yet'); sys.exit(0)

print(f'{len(S["spike_gene"])} spike genes | magnitudes {S["mags"]} x reference '
      f'{float(S["ref"]):.4f}\n')
out = {}
for nm, C in ARMS.items():
    o = np.linalg.norm(C, axis=1)
    # The null MUST come from non-spike genes only. 2,500 of 5,050 genes carry a planted effect,
    # so a permutation over all genes builds its reference out of the signal it is meant to detect:
    # the null mean and sd absorb the spikes, every z collapses toward zero, and power reads as
    # ~0.00 even at 4x the reference magnitude while FDR reads as 0.44. Calibrating within support
    # quintile against the unspiked genes is the same stratification, minus the contamination.
    neg = m & (~is_spike)
    z = np.zeros(NG)
    for s in range(5):
        idx = np.where(quint == s)[0]
        ref = o[idx[neg[idx]]]
        if len(ref) < 20:
            continue
        z[idx] = (o[idx] - ref.mean()) / max(ref.std(), 1e-12)
    pv = 2 * stats.norm.sf(np.abs(z))
    ps = np.sort(pv[m]); M = len(ps); sig = ps <= .05 * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    called = (pv <= thr) & m
    fdr = float((called & ~is_spike).sum() / max(called.sum(), 1))
    print(f'{nm}: {int(called.sum())} calls, empirical FDR (non-spike share) {fdr:.3f}')
    print(f'{"magnitude":>10}' + ''.join(f'{f"Q{q+1}":>8}' for q in range(5)) + f'{"all":>8}')
    print('-' * 58)
    tab = {}
    for mg in S['mags']:
        row = []
        for q in range(5):
            sel = is_spike & (np.isin(np.arange(NG), S['spike_gene'])) & m
            sel = sel & np.isin(np.arange(NG), S['spike_gene'][(S['spike_mag'] == mg) &
                                                               (S['spike_quint'] == q)])
            row.append(called[sel].mean() if sel.any() else np.nan)
        allm = np.isin(np.arange(NG), S['spike_gene'][S['spike_mag'] == mg]) & m
        print(f'{mg:>10.2f}' + ''.join(f'{r:>8.2f}' for r in row) +
              f'{called[allm].mean():>8.2f}')
        tab[float(mg)] = dict(by_quintile=[float(r) for r in row], all=float(called[allm].mean()))
    # direction recovery
    # Direction recovery needs both vectors in one space. The PCA arm stores its contrast in a
    # 40-d PC basis and the networks store 192-d feature space, so cos is only defined where the
    # dimensions match. Magnitude recovery -- does the estimator rank the planted effect SIZES
    # correctly -- is defined for every arm and is reported for all of them.
    sg = S['spike_gene']
    truemag = np.linalg.norm(DELTA[sg], axis=1)
    estmag = np.linalg.norm(C[sg], axis=1)
    ok = (truemag > 0) & (estmag > 0)
    rho = float(stats.spearmanr(truemag[ok], estmag[ok])[0])
    if C.shape[1] == DELTA.shape[1]:
        num = (C[sg] * DELTA[sg]).sum(1)
        den = np.linalg.norm(C[sg], axis=1) * np.linalg.norm(DELTA[sg], axis=1)
        cosv = float(np.mean(num[den > 0] / den[den > 0]))
        print(f'   mean cos(estimated, planted): {cosv:+.3f} | '
              f'spearman(|est|,|planted|): {rho:+.3f}\n')
    else:
        cosv = None
        print(f'   cos undefined ({C.shape[1]}-d arm vs {DELTA.shape[1]}-d planted) | '
              f'spearman(|est|,|planted|): {rho:+.3f}\n')
    out[nm] = dict(calls=int(called.sum()), fdr=fdr, power=tab, cos=cosv, mag_spearman=rho)
json.dump(out, open(f'{VN}/spike_score.json', 'w'), indent=1, default=float)
print(f'wrote {VN}/spike_score.json')
