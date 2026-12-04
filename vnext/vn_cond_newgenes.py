"""vNext -- analysis 1: which genes carry a neighbour effect the autonomous contrast does not explain?

Not "is there residual in aggregate" (it is ~5-17%, see vn_cond_newinfo.py) but WHICH genes carry it
and what they have in common, so it can seed hypotheses.

  R_A(g) = nbr_A(g) - f(self_B)(g)        the other half's autonomous contrast predicts this half's
  R_B(g) = nbr_B(g) - f(self_A)(g)        neighbour contrast; f linear ridge, cross-fitted over genes
  e(g)   = <R_A(g), R_B(g)>               reproducible residual energy; independent noise cancels

e(g) is scored against an EMPIRICAL null: <R_A(g), R_B(h)> over support-matched genes h != g. The
null mean is not zero -- every gene shares a dominant neighbour direction -- so a bare sign test
would call nearly everything. Calibrated on the 28 OR cutting controls before anything is read off it.

Linear f is used because the earlier test showed a tuned kernel predictor is WEAKER on these data
(it left more residual than the linear one at a true residual of zero), so it is not the tighter bound.

Enrichment is a rank test on the gene-level z (no hard threshold), over GO-slim BP/CC and CORUM, with
redundant sets (Jaccard >= 0.5) collapsed so that one finding is not counted as ten.

usage: vn_cond_newgenes.py
"""
import collections, re, json, time, os
import numpy as np
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

VN = os.environ.get('XV_VN', '/mnt/SPATIAL/vnext'); TAG = os.environ.get('XV_TAG', ''); t0 = time.time()
Z = np.load(f'{VN}/cond_guide_halves.npz', allow_pickle=True)
genes = Z['genes'].astype(str); orm = Z['orm'].astype(bool); V = Z['V']
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')
S0, S1, B0, B1 = (Z[k].astype(np.float64) for k in ('sg0', 'sg1', 'bg0', 'bg1'))
nb = np.minimum(Z['nbg0'], Z['nbg1']); ns = np.minimum(Z['nsg0'], Z['nsg1'])
H = np.load(f'{VN}/cond_halfrel.npz', allow_pickle=True)
# NOT halfrel's mask: it excludes the OR controls, which left the calibration scoring zero genes
# (lambda = nan, '0 of 0') and let an uncalibrated hit list through.
M = (nb > 0) & (ns > 0) & ~ntc
print(f'{int(M.sum()):,} scorable genes', flush=True)
for k, a in (('self', 'pca_d_self_0'), ('nbr', 'pca_d_nbr_0')):
    key = 'sg0' if k == 'self' else 'bg0'
    print(f'  check vs cond_halfrel.npz ({k}, half 0): corr over genes = '
          f'{np.corrcoef(Z[key][M].ravel(), H[a][M].ravel())[0, 1]:.4f}', flush=True)

idx = np.where(M)[0]


def crossfit(X, Y, k=5, seed=0):
    P = np.zeros((len(idx), Y.shape[1]))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(idx):
        P[te] = Ridge(alpha=3.0).fit(X[idx[tr]], Y[idx[tr]]).predict(X[idx[te]])
    return P


RA = B0[idx] - crossfit(S1, B0)          # half-0 neighbour minus prediction from half-1 self
RB = B1[idx] - crossfit(S0, B1)
e = np.einsum('ij,ij->i', RA, RB)
gi = genes[idx]; isor = orm[idx]; isn = ntc[idx]
sup = nb[idx]
print(f'residual energy: mean e = {e.mean():.4f}; raw neighbour energy '
      f'{np.einsum("ij,ij->i", B0[idx], B1[idx]).mean():.4f} [{time.time()-t0:.0f}s]', flush=True)

# ---- empirical null ------------------------------------------------------------------------
# Matched on SUPPORT, and in a second scheme also on SELF-MAGNITUDE. A linear predictor
# under-predicts the extremes of any superlinear relationship, which leaves a residual proportional
# to how strong the gene's autonomous effect is -- the "nonlinear residual trap" recorded earlier in
# this project. Strong autonomous genes would then top the residual list for that reason alone.
# Comparing a gene only with genes of similar self-magnitude removes it without a flexible predictor.
selfmag = np.linalg.norm((S0 + S1)[idx] / 2, axis=1)
pool_ok = ~isor & ~isn


def strata(by_mag):
    a_ = np.digitize(sup, np.quantile(sup[pool_ok], np.linspace(.2, .8, 4)))
    if not by_mag: return a_
    return a_ * 5 + np.digitize(selfmag, np.quantile(selfmag[pool_ok], np.linspace(.2, .8, 4)))


def null_z(lab):
    zz = np.full(len(idx), np.nan)
    for d in np.unique(lab):
        mem = np.where(lab == d)[0]; pl = np.where((lab == d) & pool_ok)[0]
        if len(pl) < 40:
            continue
        G = RA[mem] @ RB[pl].T
        for r, i in enumerate(mem):
            row = G[r][pl != i]
            zz[i] = (e[i] - row.mean()) / max(row.std(), 1e-12)
    return zz


MEDCHI2 = 0.45493642311957305
RES = {}
print(f'\n{"="*92}\nCALIBRATION on the {int(isor.sum())} OR cutting controls')
print(f'  {"null matched on":28s}{"lambda":>8}{"genes called":>14}{"OR called":>11}{"rho(z, self-magnitude)":>26}')
for tag, bm in (('support only', False), ('support x self-magnitude', True)):
    zz = null_z(strata(bm)); ok = ~np.isnan(zz)
    lam = np.median(zz[isor & ok] ** 2) / MEDCHI2
    pv = stats.norm.sf(np.where(ok, zz, -9))
    tst = np.where(pool_ok & ok)[0]; ps = np.sort(pv[tst]); K = len(ps)
    sgf = ps <= 0.05 * np.arange(1, K + 1) / K
    thr = ps[np.max(np.where(sgf)[0])] if sgf.any() else 0.0
    ht = pool_ok & ok & (pv <= thr)
    rho = stats.spearmanr(zz[pool_ok & ok], selfmag[pool_ok & ok])[0]
    RES[tag] = dict(z=zz, hit=ht, lam=lam, p=pv)
    print(f'  {tag:28s}{lam:>8.2f}{int(ht.sum()):>14}{int(((pv <= thr) & isor & ok).sum()):>8} /{int((isor & ok).sum())}'
          f'{rho:>+22.3f}')
z = RES['support x self-magnitude']['z']; hit = RES['support x self-magnitude']['hit']
lam = RES['support x self-magnitude']['lam']
print('  (the second row is used below; a clean null has rho(z, self-magnitude) near 0)')

order = np.argsort(-np.nan_to_num(z, nan=-99))
print(f'\n{"="*92}\nTOP GENES BY REPRODUCIBLE RESIDUAL  (matched on support x self-magnitude)')
print(f'{"gene":11s}{"z":>7}{"e":>9}{"support":>9}')
for i in [j for j in order if pool_ok[j]][:24]:
    print(f'{gi[i]:11s}{z[i]:>7.2f}{e[i]:>9.3f}{int(sup[i]):>9}')

# ---- enrichment ----------------------------------------------------------------------------
sets = {}
for gmt, tag in (('GO_slim_generic_BP_2026-06-15.gmt', 'BP'), ('GO_slim_generic_CC_2026-06-15.gmt', 'CC')):
    for ln in open(f'/mnt/CZB_OPS/figures/figure_5/{gmt}', encoding='utf-8', errors='replace'):
        f = ln.rstrip('\n').split('\t')
        if len(f) > 2: sets[f'{tag}: {f[0]}'] = set(f[2:])
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',
          encoding='utf-8', errors='replace') as fh:
    h = fh.readline().rstrip('\n').split('\t')
    ci = [i for i, x in enumerate(h) if 'Gene name' in x][0]
    ni = [i for i, x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f = ln.rstrip('\n').split('\t')
        if len(f) > max(ci, ni):
            s = set(x for x in f[ci].replace(' ', '').split(';') if x)
            sets.setdefault(f'CORUM: {f[ni]}', set()).update(s)
univ = {g: i for i, g in enumerate(gi) if pool_ok[i]}
rows = []
for nm, mem in sets.items():
    mm = [univ[g] for g in mem if g in univ]
    if not (5 <= len(mm) <= 300): continue
    rest = np.setdiff1d(np.array(list(univ.values())), mm)
    u = stats.mannwhitneyu(z[mm], z[rest], alternative='greater')
    rows.append((nm, len(mm), u.pvalue, np.median(z[mm]) - np.median(z[rest]), set(g for g in mem if g in univ)))
rows.sort(key=lambda r: r[2]); NT = len(rows)
kept = []
for r in rows:
    if any(len(r[4] & k[4]) / len(r[4] | k[4]) >= 0.5 for k in kept): continue
    kept.append(r)
print(f'\n{"="*92}\nENRICHMENT of the residual (rank test on z; {NT} sets tested -> {len(kept)} non-redundant)')
print(f'{"gene set":62s}{"n":>5}{"shift":>8}{"p":>10}{"BH q":>9}')
qs = {}
for rk, r in enumerate(rows, 1):
    qs[r[0]] = min(1.0, r[2] * NT / rk)
for r in kept[:14]:
    print(f'{r[0][:60]:62s}{r[1]:>5}{r[3]:>8.2f}{r[2]:>10.2e}{qs[r[0]]:>9.3f}')
print(f'\n{sum(1 for r in kept if qs[r[0]] <= 0.05)} non-redundant sets with BH q <= 0.05')

# ---- what kind of change is the residual? --------------------------------------------------
tg = np.load(f'{VN}/cond_cache_mknn4/_meta.npz', allow_pickle=True)['targets'].astype(str)
CHN = ('dapi', 'tubulin', 'gh2ax', 'phalloidin')
LV = {'int', 'mean', 'median', 'max', 'min', 'lower_quartile', 'upper_quartile'}
SP = {'std', 'mad'}; PO = {'mass_displacement', 'center_mass_r', 'center_mass_c', 'max_location_r', 'max_location_c'}


def parse(t):
    cp, rest = t.split('_', 1)
    if rest.startswith('K_'): return cp, 'coloc', 'coloc'
    for c in CHN:
        if rest.startswith(c + '_'):
            st = rest[len(c) + 1:]
            return cp, c, ('level' if st in LV else 'spread' if st in SP else
                           'position' if st in PO else 'foci' if st.startswith('foci') else 'shape')
    return cp, 'shape', 'shape'


PR = [parse(t) for t in tg]
chan = np.array([p[1] for p in PR]); cls = np.array([p[2] for p in PR])


def shares(A, B, sel, labels, names):
    out = {}
    for nme in names:
        c = labels == nme
        fa, fb = A[sel] @ V[c].T, B[sel] @ V[c].T
        out[nme] = np.einsum('ij,ij->i', fa, fb).sum()
    tot = sum(max(v, 0) for v in out.values())
    return {k: max(v, 0) / max(tot, 1e-12) for k, v in out.items()}


if hit.sum() >= 5:
    ref = np.where(pool_ok & (z > 1))[0]            # genes with some neighbour signal, for scale
    print(f'\n{"="*92}\nWHAT THE RESIDUAL IS  (cross-half energy share, residual hits vs raw neighbour signal)')
    rawA, rawB = B0[idx], B1[idx]
    for lab, names, labels in (('channel', ('dapi', 'tubulin', 'gh2ax', 'phalloidin', 'shape', 'coloc'), chan),
                               ('class', ('level', 'spread', 'position', 'shape', 'coloc', 'foci'), cls)):
        a = shares(RA, RB, np.where(hit)[0], labels, names)
        b = shares(rawA, rawB, ref, labels, names)
        print(f'  {lab:8s}' + ''.join(f'{n:>11}' for n in names))
        print(f'  {"residual":8s}' + ''.join(f'{a[n]:>11.1%}' for n in names))
        print(f'  {"raw nbr":8s}' + ''.join(f'{b[n]:>11.1%}' for n in names))
np.savez(f'{VN}/cond_newgenes{TAG}.npz', genes=gi, z=z, e=e, hit=hit, support=sup, isor=isor)
json.dump(dict(lam=float(lam), n_hits=int(hit.sum()),
               top=[gi[i] for i in [j for j in order if pool_ok[j]][:40]]),
          open(f'{VN}/cond_newgenes{TAG}.json', 'w'), indent=1)
print(f'\nwrote {VN}/cond_newgenes{TAG}.npz/.json [{time.time()-t0:.0f}s]')
