"""vNext -- does the neighbour contrast carry anything the autonomous contrast does not?

The question is narrower than "is the neighbour effect real". It is real and calibrated. The
question is whether, once you know a gene's cell-autonomous contrast, the neighbour contrast adds
reproducible information about that gene.

ESTIMAND. Of the neighbour signal that REPRODUCES across disjoint plate halves, what fraction is
predictable from the autonomous contrast, and what fraction is not.

    E_nbr  = mean_g <nbr_A, nbr_B>                       reproducible neighbour energy. Noise is
                                                         independent across halves, so it cancels.
    E_pred = mean_g <f(self_B)_g, nbr_A,g>  (and A<->B)  energy of the part f(self) explains
    new    = 1 - E_pred / E_nbr

Each half's neighbour contrast is predicted from the OTHER half's autonomous contrast. Self and
neighbour contrasts of one half come from the same cells and can share noise, which would let a
predictor "explain" neighbour signal with nothing but shared noise; crossing halves removes that.
f is cross-fitted over GENES, so no gene predicts itself.

KNOWN BIAS, stated rather than hidden. f is trained on a noisy autonomous contrast (reliability
~0.93), which attenuates its coefficients and so UNDERSTATES what the autonomous profile explains,
biasing `new` UPWARD. The simulation measures how large that is, using the real noise.

Two predictors: ridge (linear) and RBF kernel ridge (nonlinear). A nonlinear predictor removes
more, so a residual that survives it is the stronger claim; a residual that survives only the
linear one may just be a nonlinear function of the autonomous profile (the "nonlinear residual
trap" recorded earlier in this project).

Then the functional check: do complexes cohere in the RESIDUAL? Only genes with measurable signal
in both contrasts are used, so a missing residual cannot be one contrast simply being noise.

usage: vn_cond_newinfo.py
"""
import collections, json, sys, time
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import KFold

VN = '/mnt/SPATIAL/vnext'
t0 = time.time()
Z = np.load(f'{VN}/cond_halfrel.npz', allow_pickle=True)
genes = Z['genes'].astype(str); M = Z['m'].astype(bool); ORM = Z['orm'].astype(bool)
Is = np.load(f'{VN}/cond_interpret_M1n_d_self.npz', allow_pickle=True)
In = np.load(f'{VN}/cond_interpret_M1n_d_nbr.npz', allow_pickle=True)


def snr_ok(I):
    S = I['signal'].astype(float); N = I['noise'].astype(float)
    return I['m'] & ((S ** 2).sum(1) / np.maximum((N ** 2).sum(1), 1e-12) >= 2.0)


BOTH = snr_ok(Is) & snr_ok(In)
print(f'{int(M.sum()):,} scorable genes; {int(BOTH.sum()):,} measurable in BOTH contrasts', flush=True)


def ridge_fn():
    return Ridge(alpha=3.0)


def krr_fn(X):
    # Tuned by inner CV. The first run used fixed hyperparameters and the kernel predictor
    # explained LESS than the linear one, so its `new` fraction was not a stronger claim, just a
    # weaker smoother.
    from sklearn.model_selection import GridSearchCV
    d2 = np.median(((X[:300, None, :] - X[None, :300, :]) ** 2).sum(-1))
    g0 = 1.0 / (2 * max(d2, 1e-9))
    grid = {'alpha': [0.03, 0.1, 0.3, 1.0], 'gamma': [g0 * 0.25, g0, g0 * 4]}
    return lambda: GridSearchCV(KernelRidge(kernel='rbf'), grid, cv=3)


def crossfit(X, Y, idx, fn, k=5, seed=0):
    P = np.zeros((len(idx), Y.shape[1]))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(idx):
        P[te] = fn().fit(X[idx[tr]], Y[idx[tr]]).predict(X[idx[te]])
    return P


def estimate(sA, sB, nA, nB, idx, fn):
    PB = crossfit(sB, nA, idx, fn)           # other half's autonomous predicts this half's neighbour
    PA = crossfit(sA, nB, idx, fn)
    a, b = nA[idx], nB[idx]
    e_nbr = np.einsum('ij,ij->i', a, b)
    e_pr = 0.5 * (np.einsum('ij,ij->i', PB, a) + np.einsum('ij,ij->i', PA, b))
    return e_nbr, e_pr, PB, PA


def boot(e_nbr, e_pr, B=2000, seed=1):
    r = np.random.default_rng(seed); n = len(e_nbr); out = []
    for _ in range(B):
        i = r.integers(0, n, n); out.append(1 - e_pr[i].mean() / e_nbr[i].mean())
    return np.percentile(out, [2.5, 97.5])


# ------------------------------------------------------------------ 1. validate the estimator
print(f'\n{"="*92}\n1. DOES THE ESTIMATOR WORK?  simulations on the real autonomous contrast, real noise scale')
# NOISE MUST BE INDEPENDENT ACROSS HALVES. An earlier version built the halves as n+D and n-D from
# one real half-difference D, which makes the noise ANTI-correlated: <n+D, n-D> = |n|^2 - |D|^2,
# subtracting noise energy instead of cancelling it, and returned -2.49 where 0 was the answer.
# Here each half gets its own draw with per-element scale sqrt(2)*|D| (var(D) = sigma^2/2) and
# independent random signs.
est = 'pca'
sA, sB = Z[f'{est}_d_self_0'].astype(float), Z[f'{est}_d_self_1'].astype(float)
nA, nB = Z[f'{est}_d_nbr_0'].astype(float), Z[f'{est}_d_nbr_1'].astype(float)
idx = np.where(M)[0]
s_true = (sA + sB) / 2; n_obs = (nA + nB) / 2; Dn = (nA - nB) / 2
f0 = Ridge(alpha=3.0).fit(s_true[idx], n_obs[idx])
core = f0.predict(s_true); res_real = n_obs - core
rng = np.random.default_rng(7)
print(f'  {"world":42s}{"predictor":20s}{"true new":>9}{"recovered":>11}{"95% CI":>18}')
print('  ' + '-' * 100)
for lab, share in (('no new signal: neighbour = f(autonomous)', 0.0),
                   ('30% new signal planted', 0.30),
                   ('60% new signal planted', 0.60)):
    Zp = res_real[rng.permutation(len(res_real))]
    ec = np.einsum('ij,ij->i', core[idx], core[idx]).mean()
    ez = np.einsum('ij,ij->i', Zp[idx], Zp[idx]).mean()
    scale = np.sqrt(share / max(1 - share, 1e-9) * ec / ez) if share > 0 else 0.0
    nt = core + scale * Zp
    eA = np.sqrt(2) * Dn * rng.choice([-1.0, 1.0], size=nt.shape)
    eB = np.sqrt(2) * Dn * rng.choice([-1.0, 1.0], size=nt.shape)
    for pn, fn in (('ridge (linear)', ridge_fn), ('kernel ridge (tuned)', krr_fn(sB[idx]))):
        en, ep, _, _ = estimate(sA, sB, nt + eA, nt + eB, idx, fn)
        rec = 1 - ep.mean() / en.mean(); lo, hi = boot(en, ep)
        print(f'  {lab:42s}{pn:20s}{share:>9.2f}{rec:>11.3f}{f"[{lo:.3f}, {hi:.3f}]":>18}')

# ------------------------------------------------------------------ 2. the real answer
print(f'\n{"="*92}\n2. HOW MUCH OF THE REPRODUCIBLE NEIGHBOUR SIGNAL IS NEW?')
print(f'  {"arm":8s}{"predictor":18}{"gene set":24}{"n":>6}{"E_nbr":>9}{"predictable":>13}'
      f'{"NEW":>8}{"95% CI":>20}')
print('  ' + '-' * 106)
RES = {}
for est in ('pca', 'M1n'):
    sA, sB = Z[f'{est}_d_self_0'].astype(float), Z[f'{est}_d_self_1'].astype(float)
    nA, nB = Z[f'{est}_d_nbr_0'].astype(float), Z[f'{est}_d_nbr_1'].astype(float)
    for gl, gmask in (('all scorable genes', M), ('measurable in both', BOTH & M)):
        idx = np.where(gmask)[0]
        for pn, fn in (('ridge (linear)', ridge_fn), ('kernel ridge (RBF)', krr_fn(sB[idx]))):
            en, ep, PB, PA = estimate(sA, sB, nA, nB, idx, fn)
            new = 1 - ep.mean() / en.mean(); lo, hi = boot(en, ep)
            RES[f'{est}|{gl}|{pn}'] = dict(new=new, lo=lo, hi=hi, e=float(en.mean()), n=len(idx))
            print(f'  {est:8s}{pn:18s}{gl:24s}{len(idx):>6}{en.mean():>9.4f}'
                  f'{ep.mean() / en.mean():>13.2%}{new:>8.1%}{f"[{lo:.1%}, {hi:.1%}]":>20}')

# ------------------------------------------------------------------ 3. function in the residual
print(f'\n{"="*92}\n3. DO PROTEIN COMPLEXES STILL COHERE IN THE RESIDUAL?  (genes measurable in both)')
CX = collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',
          encoding='utf-8', errors='replace') as fh:
    h = fh.readline().rstrip('\n').split('\t')
    ci = [i for i, x in enumerate(h) if 'Gene name' in x][0]
    ni = [i for i, x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f = ln.rstrip('\n').split('\t')
        if len(f) > max(ci, ni):
            for x in f[ci].replace(' ', '').split(';'):
                if x: CX[f[ni]].add(x)


def coherence(V, glist, nperm=500, seed=3):
    U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    gi = {x: i for i, x in enumerate(glist)}; n = len(glist); r = np.random.default_rng(seed)
    pv, names = [], []
    for cname, mem in CX.items():
        mm = [gi[x] for x in mem if x in gi]
        if len(mm) < 4: continue
        sub = U[mm]; G = sub @ sub.T; obs = G[np.triu_indices(len(mm), 1)].mean()
        null = np.empty(nperm)
        for t in range(nperm):
            q = U[r.choice(n, len(mm), replace=False)]
            null[t] = (q @ q.T)[np.triu_indices(len(mm), 1)].mean()
        pv.append((1 + (null >= obs).sum()) / (nperm + 1)); names.append(cname)
    pv = np.array(pv); srt = np.sort(pv); K = len(pv)
    sig = srt <= 0.05 * np.arange(1, K + 1) / K
    thr = srt[np.max(np.where(sig)[0])] if sig.any() else 0.0
    return int((pv <= thr).sum()), K, [names[i] for i in np.argsort(pv)[:4]]


print(f'  {"arm":6s}{"vector scored":36s}{"complexes cohering (BH 5%)":>30}   tightest')
print('  ' + '-' * 104)
idx = np.where(BOTH & M)[0]; gl = genes[idx]
for est in ('pca', 'M1n'):
    sA, sB = Z[f'{est}_d_self_0'].astype(float), Z[f'{est}_d_self_1'].astype(float)
    nA, nB = Z[f'{est}_d_nbr_0'].astype(float), Z[f'{est}_d_nbr_1'].astype(float)
    _, _, PBk, PAk = estimate(sA, sB, nA, nB, idx, krr_fn(sB[idx]))
    _, _, PBl, PAl = estimate(sA, sB, nA, nB, idx, ridge_fn)
    tracks = {'autonomous contrast': ((sA + sB) / 2)[idx],
              'neighbour contrast': ((nA + nB) / 2)[idx],
              'neighbour RESIDUAL (linear)': (0.5 * ((nA[idx] - PBl) + (nB[idx] - PAl))),
              'neighbour RESIDUAL (kernel, tuned)': (0.5 * ((nA[idx] - PBk) + (nB[idx] - PAk)))}
    for lab, V in tracks.items():
        k, K, top = coherence(V, gl)
        print(f'  {est:6s}{lab:36s}{f"{k} of {K}":>28}   {"; ".join(t[:30] for t in top[:3])}')
json.dump(RES, open(f'{VN}/cond_newinfo.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_newinfo.json [{time.time()-t0:.0f}s]')
