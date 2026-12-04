"""vNext -- the three questions as calibrated per-gene tests.

The model is deliberately the interpretable one:

    mu_i = b + MLP(rho_i) + Uout(U[g_i]) + Vout(agg_j V[g_j])
           ~~~~~~~~~~~~~~   ~~~~~~~~~~~~   ~~~~~~~~~~~~~~~~~~
           density          self effect    sender effect

Three additive, separately-readable terms, OR-referenced by construction. Each question is an
exact finite difference on the fitted function -- no post-hoc attribution:

  (iii) SELF     d_self(g) = mu(g_i=g,  N=empty, rho=rhobar) - mu(g_i=OR, ...)
  (i)   SENDER   d_nbr(g)  = mu(g_i=OR, N={g},   rho=rhobar) - mu(g_i=OR, N={OR}, ...)
  (ii)  DENSITY  d_dens(g) = [dmu/drho at g] - [dmu/drho at OR]   -- effect MODIFICATION, the
        well-posed estimand; conditioning on rho as a mediator is not, and rho is caused by the
        neighbours' genotypes too, so g_i -> rho <- g_j is a collider.

Null: whole-PATCH permutation within tile x clone-size strata, with the model RETRAINED on each
draw, so the null is capacity-matched -- a high-capacity arm cannot manufacture effect by widening
its own null. Calibration is read off the 28 OR cutting controls, which cut but hit nothing
expressed, so they should be null against a permutation baseline that is itself a cutting
population. nontargeting is NOT a control here: it does not cut and is the most extreme
winner-pole gene of 5,050.

usage: vn_cond_contrasts.py [arch] [fdr]
"""
import os, sys, glob, re, json, collections
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
FDR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
MEDCHI2 = 0.45493642311957305

real, null = collections.defaultdict(dict), collections.defaultdict(lambda: collections.defaultdict(dict))
for f in glob.glob(f'{VN}/cond_out_gpu/{ARCH}_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_self' not in z: continue
    p, fo = int(z.get('perm', 0)), int(z['fold'])
    tgt = real if p == 0 else null[p]
    tgt[fo] = {k: z[k] for k in ('d_self', 'd_nbr', 'd_dens')}
if not real:
    print(f'no {ARCH} contrasts yet'); sys.exit(0)
folds = sorted(real)
perms = sorted([p for p in null if set(null[p]) >= set(folds)])
print(f'{ARCH}: {len(folds)} folds real, {len(perms)} complete permutation draws\n')
if not perms:
    print('null not ready -- reporting observed contrasts only')

avg = lambda d, k: np.mean([d[f][k] for f in folds], 0)
OBS = {k: avg(real, k) for k in ('d_self', 'd_nbr', 'd_dens')}
NUL = {k: np.stack([avg(null[p], k) for p in perms]) for k in OBS} if perms else None

QN = {'d_self': '(iii) SELF   perturbed vs control',
      'd_nbr':  '(i)   SENDER neighbour of g vs neighbour of control',
      'd_dens': '(ii)  DENSITY effect modification  gamma(g)'}
rows = {}
print(f'{"question":48s}{"lambda_OR":>11}{"calls":>8}{"OR calls":>10}{"top gene":>12}')
print('-' * 90)
for k, lab in QN.items():
    o = np.linalg.norm(OBS[k], axis=1)
    if NUL is None:
        print(f'{lab:48s}{"-":>11}{"-":>8}{"-":>10}{genes[np.argmax(o)]:>12}'); continue
    n = np.linalg.norm(NUL[k], axis=2)                      # (P, G)
    mu, sd = n.mean(0), n.std(0).clip(min=1e-12)
    z = (o - mu) / sd
    keep = (~ntc)
    lam = float(np.median(z[keep & ~orm] ** 2) / MEDCHI2)
    p = 2 * stats.norm.sf(np.abs(z))
    ps = np.sort(p[keep & ~orm]); m = len(ps)
    thr = ps[np.max(np.where(ps <= FDR * np.arange(1, m + 1) / m)[0])] if (ps <= FDR*np.arange(1,m+1)/m).any() else 0.0
    calls = int(((p <= thr) & keep & ~orm).sum()); orc = int(((p <= thr) & orm).sum())
    rows[k] = dict(lam=lam, calls=calls, or_calls=orc, thr=float(thr),
                   z=z, top=[str(genes[i]) for i in np.argsort(-z)[:10] if not ntc[i]][:5])
    print(f'{lab:48s}{lam:>11.3f}{calls:>8}{orc:>10}{rows[k]["top"][0]:>12}')

if rows:
    print(f'\ntop genes per question (by z)')
    for k, lab in QN.items():
        if k in rows: print(f'   {lab:46s}{", ".join(rows[k]["top"])}')
    print(f'\ncalibration target: lambda_OR ~ 1.0 with ~0 OR control calls '
          f'(28 OR genes, so lambda has a wide CI -- PERISCOPE has 382)')
    np.savez(f'{VN}/cond_contrasts_{ARCH}.npz', genes=genes,
             **{f'obs_{k}': OBS[k] for k in OBS}, **{f'z_{k}': rows[k]['z'] for k in rows})
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'z'} for k, v in rows.items()},
              open(f'{VN}/cond_contrasts_{ARCH}.json', 'w'), indent=1, default=float)
    print(f'\nwrote {VN}/cond_contrasts_{ARCH}.npz/.json')
