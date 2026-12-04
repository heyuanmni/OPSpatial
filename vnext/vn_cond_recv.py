"""vNext -- RECEIVER features: is a cell more or less responsive to neighbours than additive?

The additive model forces each gene's MEAN residual to ~0 -- that is precisely what U[g] absorbs --
so a receiver effect cannot appear there. What survives is a gene-specific GAIN on the neighbour
term:

    a_g = <resid_i, n_i> / <n_i, n_i>   over gene g's own held-out cells, OR-referenced

where n_i is the model's predicted neighbour contribution. a_g > 0 means cells of gene g respond
MORE strongly to their neighbourhood than the additive fit assumes; a_g < 0, less.

This is a weaker claim than the bilinear interaction (which asks WHICH neighbour gene matters, and
measured ddR2 = -1.27e-03, i.e. it actively hurts) -- a_g is one scalar per gene rather than a
5,050 x 5,050 table, so it is roughly 5,000x better powered. The specificity result does not rule
it out.

TWO THINGS THAT MUST BE CHECKED, not assumed:

  IDENTIFIABILITY. a_g divides by <n_i, n_i>, so genes whose cells sit next to low-effect
  neighbours have an unstable ratio. Genes below a support/denominator gate are excluded and the
  gate is reported, rather than letting them silently inflate the tail.

  DENSITY CONFOUND. A gene that changes how tightly its cells pack changes both how many
  neighbours they have and how much signal each contributes, so a_g could be a packing effect
  rather than a signalling one. Density's main effect is ~4x the autonomous effect, so this is
  live. Reported as the correlation of a_g with the gene's mean density, and as a_g after
  partialling density out.

usage: vn_cond_recv.py [nshuf]
"""
import os, sys, glob, re, json
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
NSH = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
FDR, MEDCHI2 = 0.05, 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')

A, C = {}, {}
for f in glob.glob(f'{VN}/cond_out_recv/M1d_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_recv' not in z:
        continue
    A[int(z['fold'])] = np.asarray(z['d_recv'][:NG], np.float64)
    C[int(z['fold'])] = np.asarray(z['cnt'][:NG], np.float64)
FO = sorted(A)
if not FO:
    print('no d_recv yet -- the M1d re-run is still going'); sys.exit(0)
a = np.mean([A[f] for f in FO], 0)
nn = np.mean([C[f] for f in FO], 0)
print(f'{len(FO)} folds\n')

# identifiability gate: drop genes with too little held-out support
gate = nn >= np.quantile(nn[(~orm) & (~ntc) & (nn > 0)], .10)
m = (~orm) & (~ntc) & (nn > 0) & gate
print(f'support gate: {int(((~orm)&(~ntc)&(nn>0)).sum() - m.sum())} genes dropped '
      f'(bottom decile of held-out cells); {int(m.sum())} scored')

# split-half reproducibility -- the first thing that matters. A receiver effect that does not
# reproduce across independent plates is not a receiver effect.
h = len(FO) // 2
a0 = np.mean([A[f] for f in FO[:h]], 0); a1 = np.mean([A[f] for f in FO[h:]], 0)
r = float(np.corrcoef(a0[m], a1[m])[0, 1])
print(f'\nsplit-half reproducibility of a_g across plate folds: r = {r:+.4f}')
print(f'   (for reference: sender contrast reaches 0.49-0.60, self 0.64-0.70)')

# density confound
rho_g = None
if os.path.exists(f'{VN}/cond_pca.npz'):
    pass
try:
    import glob as _g
    dens = np.zeros(NG); dn = np.zeros(NG)
    for f in sorted(_g.glob(f'{VN}/cond_cache_mknn4/2020*.npz'))[:12]:
        z = np.load(f)
        ow = z['own'].astype(np.int64); dg = z['rho'][:, 5].astype(np.float64)
        dens += np.bincount(ow, weights=dg, minlength=NG); dn += np.bincount(ow, minlength=NG)
        del z
    rho_g = dens / np.maximum(dn, 1)
    rc = float(np.corrcoef(a[m], rho_g[m])[0, 1])
    print(f'\ndensity confound: corr(a_g, mean graph degree of the gene) = {rc:+.4f}')
    D = np.column_stack([np.ones(m.sum()), rho_g[m], rho_g[m] ** 2])
    a_adj = a.copy()
    a_adj[m] = a[m] - D @ np.linalg.lstsq(D, a[m], rcond=None)[0]
except Exception as e:
    print('density check skipped:', e); a_adj = a

strata = np.digitize(nn, np.quantile(nn[m], [.2, .4, .6, .8]))
rng = np.random.default_rng(20260915)


def score(v, lab):
    o = np.abs(v)
    S = np.zeros((NSH, NG))
    for i in range(NSH):
        p = np.arange(NG)
        for s in np.unique(strata):
            idx = np.where(strata == s)[0]
            p[idx] = idx[rng.permutation(len(idx))]
        S[i] = o[p]
    z = (o - S.mean(0)) / S.std(0).clip(min=1e-12)
    pv = 2 * stats.norm.sf(np.abs(z)); ps = np.sort(pv[m]); M = len(ps)
    sig = ps <= FDR * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    lam = float(np.median(z[orm] ** 2) / MEDCHI2)
    top = [str(genes[i]) for i in np.argsort(-z)[:8] if m[i]][:6]
    print(f'{lab:32s}{lam:>10.3f}{int(((pv<=thr)&m).sum()):>8}{int(((pv<=thr)&orm).sum()):>10}'
          f'   {", ".join(top)}')
    return dict(lam=lam, calls=int(((pv <= thr) & m).sum()),
                or_calls=int(((pv <= thr) & orm).sum()), top=top)


print(f'\n{"contrast":32s}{"lambda_OR":>10}{"calls":>8}{"OR calls":>10}   top genes')
print('-' * 100)
out = {'recv': score(a, 'receiver gain a_g'),
       'recv_densadj': score(a_adj, 'a_g, density partialled out')}
print(f'\na_g distribution: mean {a[m].mean():+.4f}  sd {a[m].std():.4f}  '
      f'range [{a[m].min():+.3f}, {a[m].max():+.3f}]')
print('a_g = 0 means the additive model is complete; +/- means over/under-responsive to neighbours')
out['reproducibility'] = r
json.dump(out, open(f'{VN}/cond_recv.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/cond_recv.npz', genes=genes, a_g=a, a_g_densadj=a_adj, n=nn, gate=gate)
print(f'\nwrote {VN}/cond_recv.npz/.json')
