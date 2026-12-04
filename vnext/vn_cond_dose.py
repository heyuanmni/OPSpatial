"""vNext -- analysis 2: does a guide's neighbour effect track that guide's own strength?

Across genes, neighbour effect and autonomous effect are strongly related (that is what makes the
neighbour contrast ~85-90% predictable from the autonomous one). That is a BETWEEN-gene fact and
cannot say whether the neighbour effect is a downstream consequence of how perturbed the cell is.
Each gene has ~4 guides of different strength, which gives a WITHIN-gene dose axis for free:

    shadow       neighbour effect scales with the cell's own severity, so the within-gene slope
                 matches the between-gene slope (ratio ~ 1)
    independent  neighbour effect is set by gene identity, not severity: guides of one gene differ
                 in autonomous strength but not in neighbour effect (ratio ~ 0)

DESIGN. One COMMON axis per contrast (first singular vector of the gene-level contrast), not each
gene's own direction. A per-gene direction is noisier for weak genes, which shrinks their
projections and depresses the between-gene slope relative to the within-gene one -- biasing the
ratio toward "independent". A common axis measures every gene and every guide the same way.

x (self strength) and y (neighbour strength) come from DISJOINT plate halves, so their noise is
independent. Within-gene noise in x attenuates the slope, so it is corrected instrumentally:

    beta_w = sum dy_A dx_B / sum dx_A dx_B       (and the mirror), dx = guide minus its gene's mean

because cov(x_A, x_B) = var(true within-gene x). Same construction between genes. ratio = beta_w/beta_b.

A simulation with a known ratio (0, 0.5, 1) on the real guide counts and real noise scale checks the
estimator first. It uses INDEPENDENT noise per half; an earlier simulation in this project built the
halves as +D and -D and returned nonsense.

usage: vn_cond_dose.py
"""
import json, time, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

VN = os.environ.get('XV_VN', '/mnt/SPATIAL/vnext'); FIG = '/home/unix/hni/OPSpatial/docs/figures'; TAG = os.environ.get('XV_TAG', '')
NS, NB, NGUIDE = int(os.environ.get('XV_NS', 150)), int(os.environ.get('XV_NB', 250)), 3
t0 = time.time()
Z = np.load(f'{VN}/cond_guide_halves.npz', allow_pickle=True)
genes = Z['genes'].astype(str); orm = Z['orm'].astype(bool); g2g = Z['guide2gene']
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')
S = [Z['sd0'].astype(np.float64), Z['sd1'].astype(np.float64)]
Bn = [Z['bd0'].astype(np.float64), Z['bd1'].astype(np.float64)]
nS = [Z['nsd0'], Z['nsd1']]; nB = [Z['nbd0'], Z['nbd1']]
ok = (g2g >= 0)
for h in (0, 1): ok &= (nS[h] >= NS) & (nB[h] >= NB)
ok &= ~orm[np.clip(g2g, 0, None)] & ~ntc[np.clip(g2g, 0, None)]
cnt = np.bincount(g2g[ok], minlength=len(genes))
keepg = cnt >= NGUIDE
gidx = np.where(ok & keepg[np.clip(g2g, 0, None)])[0]
ug, gg = np.unique(g2g[gidx], return_inverse=True)
Ng = len(ug)
print(f'{len(gidx):,} guides in {Ng:,} genes (>= {NGUIDE} well-measured guides each; '
      f'self cells >= {NS}, edges >= {NB} in BOTH halves)', flush=True)


def wmean(M, w):
    out = np.zeros((Ng, M.shape[1])); ww = np.zeros(Ng)
    np.add.at(out, gg, M * w[:, None]); np.add.at(ww, gg, w)
    return out / np.maximum(ww, 1)[:, None]


def topaxis(G):
    return np.linalg.svd(G, full_matrices=False)[2][0]


def project(S0, S1, B0, B1, ns, nb):
    """x,y per guide per half from COMMON axes estimated on the OTHER half"""
    Gs = [wmean(S0, ns[0]), wmean(S1, ns[1])]; Gb = [wmean(B0, nb[0]), wmean(B1, nb[1])]
    u = [topaxis(Gs[0]), topaxis(Gs[1])]; w = [topaxis(Gb[0]), topaxis(Gb[1])]
    if u[0] @ u[1] < 0: u[1] = -u[1]
    if w[0] @ w[1] < 0: w[1] = -w[1]
    if (Gs[0] @ u[0]).mean() < 0: u = [-u[0], -u[1]]
    if (Gb[0] @ w[0]).mean() < 0: w = [-w[0], -w[1]]
    xA, xB = S0 @ u[1], S1 @ u[0]          # half-0 self on the axis from half 1, and the mirror
    yA, yB = B0 @ w[1], B1 @ w[0]
    return xA, xB, yA, yB, u, w


def gstat(v):
    s = np.bincount(gg, weights=v, minlength=Ng); return s / np.maximum(np.bincount(gg, minlength=Ng), 1)


def contributions(xA, xB, yA, yB):
    mxA, mxB, myA, myB = gstat(xA), gstat(xB), gstat(yA), gstat(yB)
    dxA, dxB, dyA, dyB = xA - mxA[gg], xB - mxB[gg], yA - myA[gg], yB - myB[gg]
    bc = lambda v: np.bincount(gg, weights=v, minlength=Ng)
    return dict(num=bc(0.5 * (dyA * dxB + dyB * dxA)), den=bc(dxA * dxB),
                vA=bc(dxA * dxA), vB=bc(dxB * dxB),
                mxA=mxA, mxB=mxB, myA=myA, myB=myB, dxA=dxA, dxB=dxB, dyA=dyA, dyB=dyB)


def betas(C, wg):
    bw = (wg * C['num']).sum() / (wg * C['den']).sum()
    sw = wg.sum()
    c = lambda m: m - (wg * m).sum() / sw
    a, b, p, q = c(C['mxA']), c(C['mxB']), c(C['myA']), c(C['myB'])
    bb = 0.5 * ((wg * p * b).sum() + (wg * q * a).sum()) / (wg * a * b).sum()
    return bw, bb


def analyse(xA, xB, yA, yB, sel, nboot=1500, seed=0):
    C = contributions(xA, xB, yA, yB)
    w0 = sel.astype(float)
    bw, bb = betas(C, w0)
    r = np.random.default_rng(seed); si = np.where(sel)[0]; bs = []
    for _ in range(nboot):
        wg = np.zeros(Ng); np.add.at(wg, r.choice(si, len(si)), 1.0)
        a, b = betas(C, wg); bs.append((a, b, a / b))
    bs = np.array(bs)
    lam_w = (w0 * C['den']).sum() / np.sqrt((w0 * C['vA']).sum() * (w0 * C['vB']).sum())
    return dict(bw=bw, bb=bb, ratio=bw / bb, ci_w=np.percentile(bs[:, 0], [2.5, 97.5]),
                ci_b=np.percentile(bs[:, 1], [2.5, 97.5]), ci_r=np.percentile(bs[:, 2], [2.5, 97.5]),
                lam_w=lam_w, n=int(sel.sum()), C=C)


S0, S1 = S[0][gidx], S[1][gidx]; B0, B1 = Bn[0][gidx], Bn[1][gidx]
ns = [nS[0][gidx].astype(float), nS[1][gidx].astype(float)]
nb = [nB[0][gidx].astype(float), nB[1][gidx].astype(float)]
xA, xB, yA, yB, u, w = project(S0, S1, B0, B1, ns, nb)
C0 = contributions(xA, xB, yA, yB)
stat = C0['mxA'] * C0['mxB']                      # cross-half self strength of the gene, for selection


def pick(q):
    return stat >= np.quantile(stat, 1 - q)


# ---------------------------------------------------------------- simulation
print(f'\n{"="*92}\n1. DOES THE ESTIMATOR RECOVER A KNOWN RATIO?  (real guide counts, independent real-scale noise)')
rng = np.random.default_rng(5)
uref = (u[0] + u[1]); uref /= np.linalg.norm(uref); wref = (w[0] + w[1]); wref /= np.linalg.norm(wref)
xt = 0.5 * (S0 + S1) @ uref; mxt = gstat(xt)[gg]
real = analyse(xA, xB, yA, yB, pick(0.5), nboot=10)
c = real['bb']
D = 0.5 * (B0 - B1)
print(f'  {"world":38s}{"true ratio":>11}{"recovered":>11}{"95% CI":>20}')
print('  ' + '-' * 82)
for lab, rho in (('neighbour set by gene, not severity', 0.0),
                 ('half severity-dependent', 0.5),
                 ('fully severity-dependent', 1.0)):
    yt = c * (rho * xt + (1 - rho) * mxt)
    e0 = np.sqrt(2) * D * rng.choice([-1.0, 1.0], D.shape)
    e1 = np.sqrt(2) * D * rng.choice([-1.0, 1.0], D.shape)
    sB0 = yt[:, None] * wref + e0; sB1 = yt[:, None] * wref + e1
    sx = project(S0, S1, sB0, sB1, ns, nb)
    r = analyse(*sx[:4], pick(0.5), nboot=600)
    ci_txt = '[%.2f, %.2f]' % (r['ci_r'][0], r['ci_r'][1])
    print('  %-38s%11.2f%11.2f%20s' % (lab, rho, r['ratio'], ci_txt))

# ---------------------------------------------------------------- the real answer
print(f'\n{"="*92}\n2. WITHIN-GENE vs BETWEEN-GENE SLOPE, real data')
print(f'  {"genes (by self strength)":26s}{"n":>6}{"within-gene reliability of x":>30}{"beta within [95% CI]":>26}'
      f'{"beta between":>14}{"RATIO [95% CI]":>22}')
print('  ' + '-' * 124)
R = {}
for lab, q in (('top 20%', 0.2), ('top 50%', 0.5), ('all genes', 1.0)):
    r = analyse(xA, xB, yA, yB, pick(q)); R[lab] = r
    bw_txt = '%+.3f [%+.3f,%+.3f]' % (r['bw'], r['ci_w'][0], r['ci_w'][1])
    rt_txt = '%.2f [%.2f,%.2f]' % (r['ratio'], r['ci_r'][0], r['ci_r'][1])
    print('  %-26s%6d%30.3f%26s%+14.3f%22s' % (lab, r['n'], r['lam_w'], bw_txt, r['bb'], rt_txt))

# binned within-gene dose-response (x and y from opposite halves)
r = R['top 50%']; C = r['C']; sel = pick(0.5)[gg]
xs = np.concatenate([C['dxA'][sel], C['dxB'][sel]]); ys = np.concatenate([C['dyB'][sel], C['dyA'][sel]])
edges = np.quantile(xs, np.linspace(0, 1, 6)); bins = np.digitize(xs, edges[1:-1])
bm = np.array([ys[bins == b].mean() for b in range(5)]); bx = np.array([xs[bins == b].mean() for b in range(5)])
gsel = gg[sel]; gcat = np.concatenate([gsel, gsel]); r2 = np.random.default_rng(2); ug2 = np.unique(gsel)
boots = []
for _ in range(400):
    pick_g = r2.choice(ug2, len(ug2)); wgt = np.bincount(pick_g, minlength=Ng)[gcat]
    boots.append([np.average(ys[bins == b], weights=wgt[bins == b]) if wgt[bins == b].sum() > 0 else np.nan
                  for b in range(5)])
lo, hi = np.nanpercentile(boots, [2.5, 97.5], axis=0)
print(f'\n  within-gene dose-response, top 50% (self strength deviation -> neighbour strength deviation)')
print(f'  {"quintile of guide self-strength":34s}' + ''.join(f'{i+1:>9}' for i in range(5)))
print(f'  {"mean x (deviation from gene mean)":34s}' + ''.join(f'{v:>9.3f}' for v in bx))
print(f'  {"mean y, neighbour":34s}' + ''.join(f'{v:>9.4f}' for v in bm))
print('  %-34s' % '  95% CI' + ''.join('%9s' % ('[%.3f,%.3f]' % (a, b)) for a, b in zip(lo, hi)))

# figure
plt.rcParams.update({'font.size': 12, 'axes.edgecolor': '#C9D0D9'})
fig, ax = plt.subplots(1, 2, figsize=(13.6, 5.4))
a0 = ax[0]; s5 = pick(0.5)
a0.scatter(C['mxA'][s5], C['myB'][s5], s=9, c='#2F6FD0', alpha=.35, linewidths=0)
qb = np.quantile(C['mxA'][s5], np.linspace(0, 1, 9)); bi = np.digitize(C['mxA'][s5], qb[1:-1])
a0.plot([C['mxA'][s5][bi == k].mean() for k in range(8)], [C['myB'][s5][bi == k].mean() for k in range(8)],
        'o-', c='#10203A', lw=2, ms=6)
a0.set_title('Between genes', fontsize=14, fontweight='bold', color='#10203A', loc='left')
a0.set_xlabel('gene mean self strength (half A)'); a0.set_ylabel('gene mean neighbour strength (half B)')
a1 = ax[1]
xx = np.linspace(bx.min(), bx.max(), 20)
a1.plot(xx, r['bb'] * xx, '--', c='#D9703D', lw=2, label=f'if neighbour tracked severity: slope {r["bb"]:+.3f}')
a1.errorbar(bx, bm, yerr=[bm - lo, hi - bm], fmt='o', c='#10203A', ms=7, capsize=3, lw=1.6,
            label=f'observed within genes: slope {r["bw"]:+.3f}')
a1.axhline(0, c='#C9D0D9', lw=.8)
a1.set_title('Within genes, across guides', fontsize=14, fontweight='bold', color='#10203A', loc='left')
a1.set_xlabel('guide self strength minus its gene mean'); a1.set_ylabel('guide neighbour strength minus gene mean')
a1.legend(frameon=False, fontsize=11)
for a in ax:
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.suptitle('Does a guide’s neighbour effect follow its own strength?', fontsize=16,
             fontweight='bold', color='#10203A', x=.07, ha='left')
plt.tight_layout(rect=[0, 0, 1, .93]); plt.savefig(f'{FIG}/dose_guides{TAG}.png', dpi=160, facecolor='white')
json.dump({k: dict(bw=float(v['bw']), bb=float(v['bb']), ratio=float(v['ratio']),
                   ci_r=[float(x) for x in v['ci_r']], lam_w=float(v['lam_w']), n=v['n'])
           for k, v in R.items()}, open(f'{VN}/cond_dose{TAG}.json', 'w'), indent=1)
print(f'\nwrote {FIG}/dose_guides.png [{time.time()-t0:.0f}s]')
