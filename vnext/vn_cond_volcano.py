"""vNext -- neighbour z vs self z, within three levels of local crowding.

Does a perturbation's effect on ITSELF, and its effect on its NEIGHBOURS, depend on how crowded
the neighbourhood is? The model stores a density dose-response for the self contrast only
(d_curve), and nothing for the sender contrast, so both are recomputed here from the cells
themselves: strata of real cells, not the fitted function extrapolated along rho.

DESIGN
  Density = log1p(cells within 150 px), centred WITHIN imaging field, then cut at tertiles. Within
  field matters: a global cut would confound local crowding with which field a cell sits in, and
  fields differ in confluence.
  Each gene gets ONE reference direction per contrast, estimated from all strata pooled. The
  stratum-specific score is that gene's contrast in that stratum PROJECTED onto its own reference
  direction, so the z is signed and means "how strongly is this gene's characteristic effect
  expressed at this density", not "is something happening".
  Noise is estimated per stratum from the two disjoint training halves, pooled across genes under
  var proportional to 1/cells -- a per-gene half-difference is a 1-degree-of-freedom estimate and
  far too noisy to divide by.

THE CAVEAT, which is structural and cannot be fixed by stratifying more carefully: local density is
caused by the cell's own genotype AND by its neighbours' genotypes, so conditioning on it opens a
collider path g_i -> rho <- g_j. These are descriptive effect-modification estimates. They are not
clean causal contrasts, and the density-marginalised contrasts remain the primary estimates.

usage: vn_cond_volcano.py [npc]
"""
import os, sys, glob, re, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
FIG = '/home/unix/hni/OPSpatial/docs/figures'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
HALVES = [[0, 1, 2, 3], [4, 5, 6, 7]]
LAB = ['low density', 'mid density', 'high density']
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')

Xs, OW, PL, TI, RH, EG, AL = [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8)); RH.append(z['rho'][:, 1].astype(np.float32))
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
tile = np.concatenate(TI).astype(np.int64); dens = np.concatenate(RH).astype(np.float64)
ego = np.concatenate(EG); alt = np.concatenate(AL)
N = X.shape[0]
print(f'{N:,} cells | {len(ego):,} edges [{time.time()-t0:.0f}s]', flush=True)

rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False) for p in range(8)])
A0 = X[sub].astype(np.float64); mu = A0.mean(0)
V = np.linalg.svd(A0 - mu, full_matrices=False)[2][:NPC].T
del A0
P = np.empty((N, NPC))
for a in range(0, N, 2_000_000):
    P[a:a + 2_000_000] = (X[a:a + 2_000_000].astype(np.float64) - mu) @ V
del X
nt = int(tile.max()) + 1; ct = np.maximum(np.bincount(tile, minlength=nt), 1)
P -= (np.stack([np.bincount(tile, weights=P[:, c], minlength=nt)
                for c in range(NPC)], 1) / ct[:, None])[tile]
# density, centred within field so the strata are LOCAL crowding not field confluence
dmu = np.bincount(tile, weights=dens, minlength=nt) / ct
dz = dens - dmu[tile]
cut = np.percentile(dz, [100 / 3, 200 / 3])
strat = np.digitize(dz, cut)
print(f'density tertiles (within-field centred): ' +
      ', '.join(f'{LAB[s]} n={int((strat==s).sum()):,} '
                f'mean log1p_n150 {dens[strat==s].mean():.2f}' for s in range(3)), flush=True)


def contrasts(cells):
    """self = per-gene mean over those cells; sender = donor-keyed mean over edges INTO them"""
    keep = np.zeros(N, bool); keep[cells] = True
    ow = own[cells]
    c = np.maximum(np.bincount(ow, minlength=NG), 1)
    S = np.stack([np.bincount(ow, weights=P[cells, j], minlength=NG) for j in range(NPC)], 1) / c[:, None]
    kk = keep[ego] & keep[alt]
    e, a2 = ego[kk], alt[kk]; dg = own[a2]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[e, j], minlength=NG) for j in range(NPC)], 1) / dc[:, None]
    return S - S[orm].mean(0), B - B[orm].mean(0), np.bincount(ow, minlength=NG), dc


CACHEF = f'{VN}/cond_volcano_strata.npz'
CS, CB, NS, NB = {}, {}, {}, {}
if os.path.exists(CACHEF):
    zz = np.load(CACHEF)
    for s in range(3):
        for h in (0, 1):
            CS[(s, h)] = zz[f'CS{s}{h}']; CB[(s, h)] = zz[f'CB{s}{h}']
            NS[(s, h)] = zz[f'NS{s}{h}']; NB[(s, h)] = zz[f'NB{s}{h}']
    print(f'  loaded cached strata [{time.time()-t0:.0f}s]', flush=True)
else:
    for s in range(3):
        for h, H in enumerate(HALVES):
            cells = np.where((strat == s) & np.isin(plate, H))[0]
            CS[(s, h)], CB[(s, h)], NS[(s, h)], NB[(s, h)] = contrasts(cells)
        print(f'  {LAB[s]} done [{time.time()-t0:.0f}s]', flush=True)
    np.savez(CACHEF, **{f'CS{s}{h}': CS[(s, h)] for s in range(3) for h in (0, 1)},
             **{f'CB{s}{h}': CB[(s, h)] for s in range(3) for h in (0, 1)},
             **{f'NS{s}{h}': NS[(s, h)] for s in range(3) for h in (0, 1)},
             **{f'NB{s}{h}': NB[(s, h)] for s in range(3) for h in (0, 1)})

cnt_all = np.bincount(own, minlength=NG)
m = (~orm) & (~ntc) & (cnt_all > 0)


def unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


# CROSS-FITTED reference directions. A direction estimated from the same data it is then used to
# project CANNOT be mean-zero under the null -- the projection is guaranteed to point the way the
# noise happened to point, and every z inflates. The first version of this did exactly that and
# reported |z_self| > 3 for 91% of genes. Here each half's contrast is projected onto a direction
# built from the OTHER half only, so the two are independent and their difference is honest noise.
UDIR = {}
for C, tag in ((CS, 'self'), (CB, 'nbr')):
    for h in (0, 1):
        UDIR[(tag, h)] = unit(np.mean([C[(ss, 1 - h)] for ss in range(3)], 0))


def zscore(C, Nn, tag, s):
    """EMPIRICAL null: other genes' contrasts projected onto THIS gene's direction.

    A parametric var-proportional-to-1/n model is wrong for a projection. Every contrast lives in a
    roughly 3-dimensional space with one dominant shared direction, so a random gene projected onto
    U_g has a large non-zero mean -- the same trap as testing a cosine against zero. Scored that
    way, 46-61% of the 28 OR cutting controls cleared |z| > 3. The null here is the distribution of
    <C_h, U_g> over SUPPORT-MATCHED genes h != g, which absorbs both that shared direction and the
    support dependence. It is conservative, because the matched pool contains real effects.
    """
    a = (C[(s, 0)] * UDIR[(tag, 0)]).sum(1)     # half 0 projected on half 1's direction
    b = (C[(s, 1)] * UDIR[(tag, 1)]).sum(1)
    sig = (a + b) / 2
    Cm = (C[(s, 0)] + C[(s, 1)]) / 2
    U = unit((UDIR[(tag, 0)] + UDIR[(tag, 1)]) / 2)
    nn = np.minimum(Nn[(s, 0)], Nn[(s, 1)]).astype(float)
    ok = m & (nn >= 5)
    dec = np.digitize(nn, np.quantile(nn[ok], np.linspace(.1, .9, 9)))
    z = np.zeros(NG)
    for d in np.unique(dec):
        pool = np.where((dec == d) & (m | orm) & (nn >= 5))[0]
        if len(pool) < 40:
            continue
        Gm = Cm[pool] @ U[pool].T               # column j = pool projected on gene pool[j]'s U
        np.fill_diagonal(Gm, np.nan)            # a gene is not its own null
        mu_ = np.nanmean(Gm, 0); sd_ = np.nanstd(Gm, 0)
        z[pool] = (sig[pool] - mu_) / np.maximum(sd_, 1e-12)
    return z, ok


Z = {}
print(f'\n{"="*104}\n{"stratum":14s}{"genes":>8}{"|z_self|>3":>12}{"|z_nbr|>3":>12}'
      f'{"r(z_self,z_nbr)":>18}{"OR ctrl |z_self|>3":>21}{"OR |z_nbr|>3":>15}')
print('-' * 104)
for s in range(3):
    zs, ok1 = zscore(CS, NS, 'self', s)
    zb, ok2 = zscore(CB, NB, 'nbr', s)
    ok = ok1 & ok2
    Z[s] = (zs, zb, ok)
    oc = orm & (np.minimum(NS[(s, 0)], NS[(s, 1)]) >= 5)
    ocb = orm & (np.minimum(NB[(s, 0)], NB[(s, 1)]) >= 5)
    fs = f'{100*(np.abs(zs[oc])>3).mean():.1f}% of {int(oc.sum())}'
    fb = f'{100*(np.abs(zb[ocb])>3).mean():.1f}%'
    print(f'{LAB[s]:14s}{int(ok.sum()):>8}{int((np.abs(zs[ok])>3).sum()):>12}'
          f'{int((np.abs(zb[ok])>3).sum()):>12}'
          f'{stats.spearmanr(zs[ok], zb[ok])[0]:>18.3f}{fs:>21}{fb:>15}')

fig, ax = plt.subplots(1, 3, figsize=(19, 6.4), sharex=True, sharey=True)
for s in range(3):
    zs, zb, ok = Z[s]
    a = ax[s]
    a.axhline(0, color='0.8', lw=.8); a.axvline(0, color='0.8', lw=.8)
    for t in (-3, 3):
        a.axhline(t, color='0.85', lw=.7, ls='--'); a.axvline(t, color='0.85', lw=.7, ls='--')
    a.scatter(zs[ok], zb[ok], s=7, alpha=.35, color='0.45', linewidths=0)
    hot = ok & (np.abs(zb) > 3)
    a.scatter(zs[hot], zb[hot], s=16, alpha=.85, color='tab:red', linewidths=0,
              label=f'|z neighbour| > 3  ({int(hot.sum())})')
    top = np.where(ok)[0][np.argsort(-np.abs(zb[ok]))[:12]]
    for i in top:
        a.annotate(genes[i], (zs[i], zb[i]), fontsize=7.5, xytext=(4, 3),
                   textcoords='offset points')
    r = stats.spearmanr(zs[ok], zb[ok])[0]
    a.set_title(f'{LAB[s]}   n={int(ok.sum()):,}   ρ={r:.2f}', fontsize=12)
    a.set_xlabel('self z  (own cells)')
    a.legend(fontsize=9, frameon=False, loc='upper left')
ax[0].set_ylabel('neighbour z')
fig.suptitle('Neighbour vs self effect, within three levels of local crowding '
             '(signed projection on each gene\'s own direction)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIG}/volcano_density.png', dpi=140)
np.savez(f'{VN}/cond_volcano_density.npz', genes=genes,
         **{f'z_self_{s}': Z[s][0] for s in range(3)},
         **{f'z_nbr_{s}': Z[s][1] for s in range(3)},
         **{f'ok_{s}': Z[s][2] for s in range(3)}, cut=cut)
print(f'\nwrote {FIG}/volcano_density.png and {VN}/cond_volcano_density.npz '
      f'[{time.time()-t0:.0f}s]')
