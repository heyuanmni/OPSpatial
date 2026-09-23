"""vNext -- Figure 5: the structure of the non-cell-autonomous signal.

Row 1  a PC1 x PC2 of top-300 sender signatures (uncentred: origin = no effect)
       b channel energy of PC1/PC2 + loser-axis alignment   c distance decay (by channel, by module)
Row 2  d receiver susceptibility vs the average gene, and loser-dose response
       e within-complex coherence vs a magnitude-matched null
Row 3  f core subunits vs name-alike regulators vs random weak genes   g PPP1R12A vs RHOA
       h paralog pairs

Every panel quantity is recomputed here from artefacts:
  funk_shared_z.npz, hit_polarity.npz        (shared 44-feature basis, contact band)
  fig5_shared_bands.npz  (vn_fig5_data.py)   (band-resolved effects + receiver cells, SAME basis)
  CORUM (corum_complexes_filtered.tsv)
Numbers printed to stdout and written to /mnt/SPATIAL/vnext/fig5_numbers.json.

usage: vn_fig5.py [outdir]
"""
import os, sys, csv, json, itertools
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C

MM = 1 / 25.4; W2 = 183 * MM
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 6, 'axes.labelsize': 6.5, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 5.5, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 1.0, 'legend.frameon': False, 'figure.dpi': 300, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'svg.fonttype': 'none'})
# channel colours are those of Fig. 4; module colours are separate Okabe-Ito hues + marker shape
ACT = '#56B4E9'; DNA = '#009E73'; SHP = '#E69F00'; GREY = '#BBBBBB'; INK = '#333333'
RIB = '#0072B2'; PRO = '#CC79A7'; ARP = '#D55E00'; RHO = '#555555'
CORUM = '/mnt/QPROF/groundtruth/corum_complexes_filtered.tsv'
STRONG = 2.5


def lab(ax, s, x=-0.30, y=1.14):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='top', ha='left')


def cosv(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def corum(gi):
    cx = {}
    with open(CORUM) as fh:
        r = csv.DictReader(fh, delimiter='\t')
        for row in r:
            cx[row['complex_name']] = [g for g in row['genes'].split(';') if g in gi]
    return cx


def channel_groups(feats):
    return {'shape': [i for i, f in enumerate(feats) if 'dapi' not in f and 'phalloidin' not in f],
            'DNA': [i for i, f in enumerate(feats) if 'dapi' in f],
            'actin': [i for i, f in enumerate(feats) if 'phalloidin' in f]}


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else f'{C.VN}/figures'
    os.makedirs(outdir, exist_ok=True)
    NUM = {}
    zs = np.load(f'{C.VN}/funk_shared_z.npz', allow_pickle=True)
    Z = zs['Z'].astype(float); genes = np.array([str(g) for g in zs['genes']])
    feats = [str(f) for f in zs['feats']]; gi = {g: i for i, g in enumerate(genes)}
    CH = channel_groups(feats)
    mag = np.sqrt(np.mean(Z ** 2, 1))
    hp = np.load(f'{C.VN}/hit_polarity.npz', allow_pickle=True)
    lax = hp['loser_axis'].astype(float)
    cx = corum(gi)
    MOD = {'ribosome (40S)': (cx['40S ribosomal subunit, cytoplasmic'], RIB, 'o'),
           'proteasome (20S+19S)': (sorted(set(cx['20S proteasome']) | set(cx['PA700 complex'])), PRO, 's'),
           'Arp2/3': (cx['Arp2/3 protein complex'], ARP, 'D'),
           'Rho / growth TFs': (['RHOA', 'MED23', 'KLF5', 'ELOB', 'GRB2', 'JUNB'], RHO, '^')}

    fig = plt.figure(figsize=(W2, 6.2))
    gs = GridSpec(3, 24, figure=fig, hspace=1.0, wspace=0.0, left=0.06, right=0.99, top=0.95, bottom=0.07)

    # ---------------- a: PCA of top-300 sender signatures ----------------
    top = np.argsort(-mag)[:300]
    X = Z[top]; Xc = X - X.mean(0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ve = S ** 2 / np.sum(S ** 2); pr = np.sum(S ** 2) ** 2 / np.sum(S ** 4)
    if np.dot(Vt[0], lax) < 0: Vt[0] *= -1
    P = Z @ Vt[:2].T                       # uncentred projection: the origin is "no neighbour effect"
    import re
    isOR = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
    nt = gi['nontargeting']; pol = hp['polarity'].astype(float)
    NUM['a'] = dict(ve_pc1=ve[0], ve_pc2=ve[1], pr=pr, n_top=300,
                    nontargeting_pc1=float(P[nt, 0]), nontargeting_polarity=float(pol[nt]),
                    nontargeting_polarity_rank_from_top=int((pol > pol[nt]).sum()) + 1, n_genes=len(pol),
                    OR_n=int(isOR.sum()), OR_pc1_median=float(np.median(P[isOR, 0])),
                    OR_polarity_median=float(np.median(pol[isOR])), all_polarity_median=float(np.median(pol)),
                    cos_nontargeting_loser=cosv(Z[nt], lax))
    aA = fig.add_subplot(gs[0, 0:8]); lab(aA, 'a', x=-0.16)
    rest = np.setdiff1d(top, [gi[g] for m in MOD.values() for g in m[0]])
    aA.scatter(P[rest, 0], P[rest, 1], s=3, c=GREY, lw=0, rasterized=True, label='other top-300')
    for nm, (gl, col, mk) in MOD.items():
        idx = [gi[g] for g in gl if g in gi]
        aA.scatter(P[idx, 0], P[idx, 1], s=9, c=col, marker=mk, lw=0.3, edgecolors='white', label=nm, zorder=3)
    aA.scatter(P[isOR, 0], P[isOR, 1], s=8, facecolors='white', edgecolors='k', lw=0.5, zorder=4,
               label='OR cutting controls')
    aA.scatter(P[nt, 0], P[nt, 1], s=55, marker='*', c='k', edgecolors='white', lw=0.4, zorder=5,
               label='non-targeting (uncut)')
    aA.axhline(0, color=GREY, lw=0.4, zorder=0); aA.axvline(0, color=GREY, lw=0.4, zorder=0)
    aA.set_xlabel(f'PC1  competition polarity ({100*ve[0]:.0f}%)   winner ← → loser')
    aA.set_ylabel(f'PC2  neighbour size ({100*ve[1]:.0f}%)')
    aA.set_title(f'~2-D: participation ratio {pr:.1f} of 44', fontsize=6, pad=2)
    aA.legend(loc='upper left', bbox_to_anchor=(1.0, 1.02), handletextpad=0.2, borderaxespad=0.2,
              markerscale=1.1, fontsize=4.8, labelspacing=0.35)

    # ---------------- b: channel energy of PC1/PC2 + axis alignment ----------------
    aB = fig.add_subplot(gs[0, 13:15]); lab(aB, 'b', x=-1.2)
    cos1 = abs(float(np.dot(Vt[0], lax)))
    NUM['b'] = dict(cos_pc1_loser=cos1)
    for k in range(2):
        e = Vt[k] ** 2; bottom = 0
        for cn, col in (('actin', ACT), ('DNA', DNA), ('shape', SHP)):
            v = e[CH[cn]].sum() / e.sum()
            aB.bar(k, v, 0.62, bottom=bottom, color=col, edgecolor='white', lw=0.6,
                   label=cn if k == 0 else None)
            if v > 0.08: aB.text(k, bottom + v / 2, f'{cn}\n{100*v:.0f}%', ha='center', va='center',
                                 fontsize=4.4, linespacing=0.9, color='white' if cn != 'shape' else INK)
            bottom += v
            NUM['b'][f'PC{k+1}_{cn}'] = v
    aB.set_xticks([0, 1]); aB.set_xticklabels(['PC1', 'PC2']); aB.set_ylim(0, 1.0)
    aB.set_ylabel('share of loading energy'); aB.set_yticks([0, 0.5, 1])
    aB.set_title(f'PC1·loser\ncos {cos1:.2f}', fontsize=6, pad=2)

    # ---------------- c: distance decay (shared basis, stratified null, noise-debiased) -----------
    fb = np.load(f'{C.VN}/fig5_shared_bands.npz', allow_pickle=True)
    obs, mu, sd, nE = fb['obs'], fb['mu'], fb['sd'], fb['n']
    assert [str(f) for f in fb['feats']] == feats
    eff2 = (obs - mu) ** 2 - sd ** 2          # noise-debiased squared effect, per gene/band/feat
    zb = (obs - mu) / sd
    ok = nE[:, 0] > 50
    def energy(rows, cols):
        e = eff2[rows][:, :, cols].mean(axis=(0, 2))
        return np.sqrt(np.maximum(e, 0))
    bands = ['0–16', '16–24', '24–32']
    aC1 = fig.add_subplot(gs[0, 17:20]); lab(aC1, 'c', x=-0.75)
    NUM['c'] = {}
    strong = np.where(ok & (mag >= STRONG))[0]; allg = np.where(ok)[0]
    for cn, col in (('actin', ACT), ('DNA', DNA), ('shape', SHP)):
        e = energy(strong, CH[cn]); r = e / e[0]
        aC1.plot([0, 1, 2], r, '-o', color=col, ms=2.5, label=cn)
        NUM['c'][f'strong_{cn}'] = r.tolist()
        eg = energy(allg, CH[cn]); NUM['c'][f'genome_{cn}'] = (eg / eg[0]).tolist()
    aC1.set_xticks([0, 1, 2]); aC1.set_xticklabels(bands, fontsize=5)
    aC1.set_ylabel('effect size / contact'); aC1.set_ylim(0, 1.1)
    aC1.set_xlabel('band (µm)', fontsize=5.5)
    aC1.set_title(f'by channel\n(strong senders, n={len(strong)})', fontsize=6, pad=2)
    aC1.legend(loc='upper right', handlelength=1.0, fontsize=5)
    aC2 = fig.add_subplot(gs[0, 21:24])
    eg = energy(allg, list(range(len(feats)))); rg = eg / eg[0]
    aC2.plot([0, 1, 2], rg, '-', color=GREY, lw=2.2, label='all genes', zorder=1)
    NUM['c']['genome_all'] = rg.tolist()
    for nm, (gl, col, mk) in MOD.items():
        idx = [gi[g] for g in gl if g in gi and ok[gi[g]]]
        e = energy(idx, list(range(len(feats)))); r = e / e[0]
        aC2.plot([0, 1, 2], r, '-', marker=mk, color=col, ms=2.5, label=nm.split(' (')[0])
        NUM['c'][f'module_{nm}'] = r.tolist()
    aC2.set_xticks([0, 1, 2]); aC2.set_xticklabels(bands, fontsize=5); aC2.set_ylim(0, 1.1)
    aC2.set_xlabel('band (µm)', fontsize=5.5); aC2.set_yticklabels([])
    aC2.set_title('by module\n(all 44 features)', fontsize=6, pad=2)
    aC2.legend(loc='lower left', handlelength=1.0, fontsize=4.4, labelspacing=0.2, handletextpad=0.3)
    # band detectability: fraction of strong senders with any |z|>5 per band
    NUM['c']['frac_strong_with_maxz_gt5'] = [(np.abs(zb[strong, b]).max(1) > 5).mean() for b in range(3)]

    # ---------------- d: receiver susceptibility (shared basis) ----------------
    GI = fb['GI'].astype(np.int64); PU = fb['PU'].astype(float); RE = fb['RE'].astype(float)
    DE = fb['DE'].astype(float); NG = len(genes)
    rd = lambda x, d: x - (x.mean() + (np.cov(d, x)[0, 1] / np.var(d)) * (d - d.mean()))
    PUr = rd(PU, DE); REr = rd(RE, DE)
    Sx = np.bincount(GI, PUr, NG); Sy = np.bincount(GI, REr, NG); Sxy = np.bincount(GI, PUr * REr, NG)
    Sxx = np.bincount(GI, PUr * PUr, NG); Syy = np.bincount(GI, REr * REr, NG)
    n = np.bincount(GI, minlength=NG).astype(float); nn = np.maximum(n, 1)
    cxx = Sxx - Sx * Sx / nn; cxy = Sxy - Sx * Sy / nn; cyy = Syy - Sy * Sy / nn
    slope = cxy / np.maximum(cxx, 1e-9)
    se = np.sqrt(((cyy - slope * cxy) / np.maximum(n - 2, 1)) / np.maximum(cxx, 1e-9))
    okr = (n > 300) & np.isfinite(se) & (se > 0)
    w = 1 / se[okr] ** 2; wbar = float(np.sum(w * slope[okr]) / np.sum(w))
    zc = (slope[okr] - wbar) / se[okr]; p = 2 * norm.sf(np.abs(zc))
    ps = np.sort(p); m_ = len(ps); bh = ps <= np.arange(1, m_ + 1) / m_ * 0.05
    nsig = int(np.where(bh)[0].max() + 1) if bh.any() else 0
    Q = float(np.sum(w * (slope[okr] - wbar) ** 2)); I2 = max(0.0, (Q - (m_ - 1)) / Q)
    z0 = wbar / np.sqrt(1 / np.sum(w))
    ntz = float((slope[nt] - wbar) / se[nt])
    NUM['d'] = dict(n_cells=int(len(GI)), n_genes=int(okr.sum()), pooled_slope=wbar, pooled_slope_z=z0,
                    bh_vs_average=nsig, I2=I2, sd_z_vs_avg=float(np.std(zc)), nontargeting_z=ntz)
    aD1 = fig.add_subplot(gs[1, 0:6]); lab(aD1, 'd', x=-0.3)
    lim = max(6, float(np.ceil(np.abs(zc).max())))
    bins = np.linspace(-lim, lim, 61)
    aD1.hist(zc, bins=bins, color=GREY, edgecolor='white', lw=0.3)
    xx = np.linspace(-lim, lim, 300)
    aD1.plot(xx, norm.pdf(xx) * len(zc) * (bins[1] - bins[0]), color=INK, lw=0.8, label='N(0,1)')
    aD1.axvline(ntz, color='k', lw=0.6, ls=':'); aD1.text(ntz, aD1.get_ylim()[1] * 0.95, ' non-\n targeting',
                                                        fontsize=4.8, va='top')
    aD1.set_xlabel('recipient slope, z vs average gene'); aD1.set_ylabel('recipient genes')
    aD1.set_title(f'receiver-general: {nsig}/{okr.sum()} recipient\ngenes differ from average (BH 5%)', fontsize=6, pad=2)
    aD1.legend(loc='upper left', handlelength=1.0, fontsize=5)

    aD2 = fig.add_subplot(gs[1, 8:14])
    # within-recipient-gene centred response vs loser-surroundedness decile
    gm = np.bincount(GI, RE, NG) / nn; REc = RE - gm[GI]
    qs = np.quantile(PU, np.linspace(0, 1, 11)); dec = np.clip(np.digitize(PU, qs[1:-1]), 0, 9)
    for sel, col, nm in ((np.ones(len(PU), bool), GREY, 'all recipients'),
                         (DE >= 6, INK, 'degree ≥ 6')):
        mres = np.array([REc[sel & (dec == k)].mean() for k in range(10)])
        sem = np.array([REc[sel & (dec == k)].std() / np.sqrt((sel & (dec == k)).sum()) for k in range(10)])
        mpu = np.array([PU[sel & (dec == k)].mean() for k in range(10)])
        aD2.errorbar(mpu, mres, yerr=1.96 * sem, fmt='-o', ms=2.2, color=col, lw=0.9, elinewidth=0.5,
                     capsize=0, label=nm)
        NUM['d'][f'dose_{nm}'] = dict(x=mpu.tolist(), y=mres.tolist())
    aD2.axhline(0, color=GREY, lw=0.4)
    aD2.set_xlabel('loser-surroundedness\n(mean donor polarity)'); aD2.set_ylabel('response on loser axis')
    aD2.set_title('dose-response\n(deciles, 95% CI)', fontsize=6, pad=2)
    aD2.legend(loc='upper left', handlelength=1.0, fontsize=5)

    # ---------------- e: coherence vs magnitude-matched null ----------------
    Zn = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
    qb = np.digitize(mag, np.quantile(mag, [.2, .4, .6, .8])); byq = {q: np.where(qb == q)[0] for q in range(5)}
    rng = np.random.default_rng(0)
    def coh(idx):
        Cm = Zn[idx] @ Zn[idx].T; iu = np.triu_indices(len(idx), 1); return float(Cm[iu].mean())
    rows = []
    for name, gl in cx.items():
        idx = [gi[g] for g in gl]
        if len(idx) < 3 or sum(mag[i] >= STRONG for i in idx) < 3: continue
        o = coh(idx); nl = np.array([coh([rng.choice(byq[qb[i]]) for i in idx]) for _ in range(1000)])
        hs = [i for i in idx if mag[i] >= STRONG]
        rows.append((name, len(idx), o, nl.mean(), nl.std(), (o - nl.mean()) / nl.std(), coh(hs), len(hs)))
    rows.sort(key=lambda r: r[6])
    NUM['e'] = [dict(complex=r[0], n=r[1], coherence=r[2], null_mean=r[3], null_sd=r[4], z=r[5],
                     coherence_strong=r[6], n_strong=r[7]) for r in rows]
    aE = fig.add_subplot(gs[1, 18:24]); lab(aE, 'e', x=-0.62)
    y = np.arange(len(rows))
    aE.errorbar([r[3] for r in rows], y, xerr=[2 * r[4] for r in rows], fmt='|', color=GREY, ms=5,
                elinewidth=2.5, label='null ±2 s.d.')
    aE.scatter([r[2] for r in rows], y, s=14, facecolors='white', edgecolors=INK, lw=0.7, zorder=3,
               label='all')
    aE.scatter([r[6] for r in rows], y, s=14, c=INK, zorder=4, label='strong only')
    SHORT = {'40S ribosomal subunit, cytoplasmic': '40S ribosome', 'PA700 complex': 'PA700 (19S)',
             'EIF3 complex (EIF3B, EIF3G, EIF3I)': 'eIF3 (B/G/I)', 'CAND1-CUL3-RBX1 complex': 'CAND1-CUL3-RBX1',
             'RNA polymerase II core complex': 'RNA Pol II core', 'Arp2/3 protein complex': 'Arp2/3',
             'TNF-alpha/NF-kappa B signaling complex 6': 'TNF/NF-κB cx 6'}
    short = lambda s: SHORT.get(s, s.split(' (')[0].replace(' containing complex', '').replace(' complex', ''))[:22]
    aE.set_yticks(y); aE.set_yticklabels([f'{short(r[0])} ({r[7]}/{r[1]})' for r in rows], fontsize=5)
    for yy, r in zip(y, rows): aE.text(1.02, yy, f'z={r[5]:.0f}', va='center', fontsize=4.8,
                                       transform=aE.get_yaxis_transform())
    aE.set_xlim(-0.62, 1.0); aE.set_xticks([0, 0.5, 1.0]); aE.set_xlabel('within-complex coherence\n(mean pairwise cosine)')
    aE.set_title(f'strong subunits cohere ≥{min(r[6] for r in rows):.2f}\nin every complex (n strong/all)', fontsize=6, pad=2)
    aE.legend(loc='lower left', fontsize=4.6, handlelength=1.0, labelspacing=0.2)

    # ---------------- e': cores vs name-alike regulators ----------------
    aE2 = fig.add_subplot(gs[2, 0:8]); lab(aE2, 'f', x=-0.2)
    groups = [('40S ribosome', cx['40S ribosomal subunit, cytoplasmic'],
               ['RPS6KA1', 'RPS6KA4', 'RPS6KB1', 'RPS27L'], RIB),
              ('proteasome', sorted(set(cx['20S proteasome']) | set(cx['PA700 complex'])),
               ['PSMF1', 'PSME1', 'PSME2', 'PSME3', 'PSMG2'], PRO),
              ('Arp2/3', ['ACTR2', 'ACTR3', 'ARPC2', 'ARPC4'], ['ARPC3'], ARP)]
    NUM["e'"] = {}
    weak = np.where((mag > 0.5) & (mag < 1.7))[0]          # magnitude range of the regulators
    for k, (nm, core, regs, col) in enumerate(groups):
        cidx = [gi[g] for g in core if g in gi and mag[gi[g]] >= STRONG]
        loo = [cosv(Z[i], Z[[j for j in cidx if j != i]].mean(0)) for i in cidx]
        cen = Z[cidx].mean(0)
        nullc = np.array([cosv(Z[i], cen) for i in weak])
        bp = aE2.boxplot(nullc, positions=[k + 0.22], widths=0.22, showfliers=False, patch_artist=True,
                         whis=(5, 95), medianprops=dict(color=INK, lw=0.6),
                         boxprops=dict(facecolor='#EEEEEE', edgecolor=GREY, lw=0.5),
                         whiskerprops=dict(color=GREY, lw=0.5), capprops=dict(color=GREY, lw=0.5))
        jit = (np.random.default_rng(k).random(len(loo)) - 0.5) * 0.25
        aE2.scatter(np.full(len(loo), k) + jit - 0.2, loo, s=6, c=col, lw=0, alpha=0.9)
        rr = [(g, cosv(Z[gi[g]], cen), mag[gi[g]], float((nullc <= cosv(Z[gi[g]], cen)).mean()))
              for g in regs if g in gi]
        ty = -9.0
        for j, (g, c, mg, pn) in enumerate(sorted(rr, key=lambda t: t[1])):
            aE2.scatter(k + 0.22, c, s=10, marker='x', c=INK, lw=0.7, zorder=4)
            ty = max(c, ty + 0.11)                          # stagger labels so they never overlap
            aE2.text(k + 0.37, ty, g, fontsize=4.2, va='center')
        NUM["e'"][nm] = dict(core_loo_median=float(np.median(loo)), core_n=len(loo),
                             null_weak_genes=dict(n=len(weak), median=float(np.median(nullc)),
                                                  p5=float(np.quantile(nullc, .05))),
                             regulators={g: dict(cos=c, mag=mg, null_quantile=pn) for g, c, mg, pn in rr})
    aE2.axhline(0, color=GREY, lw=0.4)
    aE2.set_xticks(range(3)); aE2.set_xticklabels([g[0] for g in groups], fontsize=5.5)
    aE2.set_xlim(-0.5, 2.95); aE2.set_ylim(-1.05, 1.1)
    aE2.set_ylabel('cosine to strong-core centroid')
    aE2.set_title('core subunits (dots) vs regulators (×)\nagainst random weak genes (box, 5–95%)',
                  fontsize=6, pad=2)

    # ---------------- f: PPP1R12A vs RHOA ----------------
    aF = fig.add_subplot(gs[2, 10:15]); lab(aF, 'g', x=-0.4)
    a_, b_ = gi['PPP1R12A'], gi['RHOA']
    for cn, col in (('shape', SHP), ('DNA', DNA), ('actin', ACT)):
        aF.scatter(Z[a_, CH[cn]], Z[b_, CH[cn]], s=7, c=col, lw=0, label=cn)
    L = np.abs(np.r_[Z[a_], Z[b_]]).max() * 1.08
    aF.plot([-L, L], [L, -L], color=GREY, lw=0.5, ls='--', zorder=0)
    aF.axhline(0, color=GREY, lw=0.4, zorder=0); aF.axvline(0, color=GREY, lw=0.4, zorder=0)
    aF.set_xlim(-L, L); aF.set_ylim(-L, L)
    cpr = cosv(Z[a_], Z[b_])
    NUM['f'] = dict(cos_PPP1R12A_RHOA=cpr, mag_PPP1R12A=float(mag[a_]), mag_RHOA=float(mag[b_]))
    aF.set_xlabel('PPP1R12A (MYPT1) neighbour z'); aF.set_ylabel('RHOA neighbour z')
    aF.set_title(f'MYPT1 vs RhoA: cos {cpr:+.2f}', fontsize=6, pad=2)
    aF.legend(loc='upper right', handlelength=0.6, fontsize=5, handletextpad=0.2)

    # ---------------- f': paralog pairs ----------------
    aF2 = fig.add_subplot(gs[2, 19:24]); lab(aF2, 'h', x=-0.62)
    pairs = [('RAC1', 'RAC3'), ('CFL1', 'CFL2'), ('RHOA', 'RHOC'), ('RPL22', 'RPL22L1'),
             ('RPL39', 'RPL39L'), ('RPS27', 'RPS27L'), ('RPL7', 'RPL7L1'), ('EIF4E', 'EIF4E2'),
             ('PSME1', 'PSME2'), ('ACTB', 'ACTG1')]
    NUM["f'"] = {}
    yy = 0; ylabels = []
    for g1, g2 in pairs:
        m1 = mag[gi[g1]] if g1 in gi else np.nan; m2 = mag[gi[g2]] if g2 in gi else np.nan
        c = cosv(Z[gi[g1]], Z[gi[g2]]) if (g1 in gi and g2 in gi) else np.nan
        NUM["f'"][f'{g1}/{g2}'] = dict(mag1=None if np.isnan(m1) else float(m1),
                                      mag2=None if np.isnan(m2) else float(m2),
                                      cos=None if np.isnan(c) else c)
        hi_, lo_ = (m1, m2) if not np.isnan(m1) else (m2, m1)
        if not np.isnan(m1) and not np.isnan(m2):
            aF2.plot([min(m1, m2), max(m1, m2)], [yy, yy], color=GREY, lw=1.2, zorder=1)
        if not np.isnan(m1): aF2.scatter(m1, yy, s=10, c=INK, zorder=2)
        if not np.isnan(m2): aF2.scatter(m2, yy, s=10, facecolors='white', edgecolors=INK, lw=0.6, zorder=2)
        txt = 'absent' if np.isnan(c) else f'cos {c:+.2f}'
        aF2.text(8.4, yy, txt, fontsize=4.6, va='center')
        ylabels.append(f'{g1} / {g2}'); yy += 1
    aF2.axvline(STRONG, color=GREY, lw=0.5, ls=':')
    aF2.set_yticks(range(len(pairs))); aF2.set_yticklabels(ylabels, fontsize=4.8); aF2.invert_yaxis()
    aF2.set_xlim(0, 8.3); aF2.set_xlabel('signature magnitude (RMS z)')
    aF2.set_title('paralog pairs: first (●) / second (○);\nnone opposes above the floor (⋯)',
                  fontsize=6, pad=2)

    for ext in ('svg', 'png', 'pdf'):
        fig.savefig(f'{outdir}/figure5.{ext}')
    json.dump(NUM, open(f'{C.VN}/fig5_numbers.json', 'w'), indent=1, default=float)
    print(json.dumps(NUM, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
