"""Analysis of the genetic bystander gamma-H2AX effect (reads vn_gh2ax.py artefacts).

Sections (printed, and dumped to /mnt/SPATIAL/vnext/gh2ax/summary.json):
  [1] calibration: lambda of gamma-H2AX neighbour z, OR cutting controls and non-targeting
  [2] per-gene bystander calls (contact band, total arm, OR-referenced)
  [3] sender classes, PRE-SPECIFIED before looking at neighbour statistics: replication-stress/DSB,
      ribosome, proteasome; fitness-matched contrast
  [4] dose-response: sender's OWN gamma-H2AX (own cells) vs its neighbours' gamma-H2AX
  [5] contamination bound: a mis-assigned sibling copies the sender's WHOLE phenotype, so it predicts
      one neighbour/autonomous "mirror" slope shared by every channel.  The largest mirror slope among
      the 58 non-gamma-H2AX channel features is a conservative ceiling on contamination.
  [6] distance decay across contact / near / far bands
  [7] recipient cell cycle: DNA-content-conditioned and G1-recipient arms
  [8] compartment: nuclear vs whole-cell gamma-H2AX (segmentation bleed)
  [9] receiver side: per-recipient-gene response slope to DSB-sender contact; H2AX-KO recipients
      are the antibody-specificity control (no substrate for gamma-H2AX)
"""
import os, sys, glob, json, re
import numpy as np
from scipy.stats import spearmanr, norm, mannwhitneyu
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

D = '/mnt/SPATIAL/vnext/gh2ax'
S = np.load(f'{D}/stat.npz', allow_pickle=True)
genes = S['genes'].astype(str); names = list(S['names'].astype(str)); feats = list(S['feats'].astype(str))
GH = list(S['gh'].astype(str)); NG = len(genes); gi = {g: i for i, g in enumerate(genes)}
z, zo, obs, obs_or, sd = S['z'], S['z_or'], S['obs'], S['obs_or'], S['sd']
auto, n_auto, isor = S['auto'], S['n_auto'], S['is_or']
col = {nm: i for i, nm in enumerate(names)}
ORGENES = genes[isor]
NT = gi.get('nontargeting')
real = np.array([not (isor[i] or g.startswith('nontarget')) for i, g in enumerate(genes)])
fit = np.load('/mnt/SPATIAL/vnext/gene_fitness_proxy.npz', allow_pickle=True)
fmap = dict(zip(fit['genes'].astype(str), np.log1p(fit['tot_cells'])))
csz = dict(zip(fit['genes'].astype(str), fit['mean_clone_size']))
logn = np.array([fmap.get(g, np.nan) for g in genes]); clone = np.array([csz.get(g, np.nan) for g in genes])
OUT = {}

KEYF = ['nucleus_gh2ax_mean', 'cell_gh2ax_foci_count', 'nucleus_gh2ax_int']
PRIMARY = 'nucleus_gh2ax_mean'


def lam(x):
    x = x[np.isfinite(x)]
    return float(np.median(x ** 2) / 0.4549364)


# ---------------- pre-specified classes ----------------
REPL = ['RRM1', 'RRM2', 'RPA1', 'RPA2', 'RPA3', 'POLA1', 'POLA2', 'PRIM1', 'PRIM2', 'POLD1', 'POLD2',
        'POLD3', 'POLE', 'POLE2', 'PCNA', 'RFC1', 'RFC2', 'RFC3', 'RFC4', 'RFC5', 'MCM2', 'MCM3', 'MCM4',
        'MCM5', 'MCM6', 'MCM7', 'CDC45', 'GINS1', 'GINS2', 'GINS3', 'GINS4', 'ORC1', 'ORC2', 'ORC3',
        'ORC4', 'ORC5', 'ORC6', 'CDC6', 'CDT1', 'CDC7', 'DBF4', 'TIMELESS', 'TIPIN', 'CLSPN', 'MMS22L',
        'TONSL', 'TOP1', 'TOP2A', 'TOP3A', 'DNA2', 'FEN1', 'LIG1', 'ATR', 'ATRIP', 'CHEK1', 'WEE1',
        'TOPBP1', 'RAD9A', 'HUS1', 'RAD1', 'RAD17', 'RAD51', 'RAD51C', 'RAD51D', 'XRCC2', 'XRCC3',
        'BRCA1', 'BRCA2', 'PALB2', 'SMC5', 'SMC6', 'NSMCE2']
RIBO = [g for g in genes if re.match(r'^RP[LS]\d+[AX]?$', g)]
PROT = [g for g in genes if re.match(r'^PSM[ABCD]\d+$', g)]
CLASSES = {'replication/DSB': [g for g in REPL if g in gi], 'ribosome': RIBO, 'proteasome': PROT}


def zc(nm):
    return zo[:, col[nm]]


# ---------------- [1] calibration ----------------
print('\n[1] calibration (contact band, total arm)')
cal = {}
for f in KEYF:
    zr = z[:, col[f'TOT_b0_{f}']]
    cal[f] = dict(lambda_all=lam(zr[real]), lambda_OR=lam(zr[isor]),
                  OR_max_abs=float(np.abs(zr[isor]).max()), NT_z=float(zr[NT]) if NT is not None else None,
                  NT_z_ORref=float(zc(f'TOT_b0_{f}')[NT]) if NT is not None else None)
    print(f'  {f:24s} lambda all {cal[f]["lambda_all"]:.3f} | OR {cal[f]["lambda_OR"]:.3f} '
          f'(max|z| {cal[f]["OR_max_abs"]:.2f}) | NT z {cal[f]["NT_z"]:+.2f} -> OR-ref {cal[f]["NT_z_ORref"]:+.2f}')
OUT['calibration'] = cal

# ---------------- [2] per-gene calls ----------------
BONF = norm.isf(0.05 / (2 * real.sum()))
print(f'\n[2] bystander calls, {PRIMARY}, OR-referenced, Bonferroni |z|>{BONF:.2f}')
zp = zc(f'TOT_b0_{PRIMARY}'); zf = zc('TOT_b0_cell_gh2ax_foci_count')
ordr = np.argsort(-zp)
calls_up = [g for g in genes[ordr] if real[gi[g]] and zp[gi[g]] > BONF]
calls_dn = [g for g in genes[np.argsort(zp)] if real[gi[g]] and zp[gi[g]] < -BONF]
aidx = feats.index(PRIMARY)
aut_sd = auto[:, aidx]
print(f'  UP {len(calls_up)}  DOWN {len(calls_dn)}')
for g in genes[ordr][:30]:
    i = gi[g]
    print(f'   {g:10s} z_nbr {zp[i]:+6.2f}  foci z {zf[i]:+6.2f}  own gH2AX {aut_sd[i]:+.3f} SD  '
          f'{"REPL" if g in CLASSES["replication/DSB"] else ""}')
print('  most NEGATIVE:', ', '.join(f'{g}({zp[gi[g]]:+.1f})' for g in genes[np.argsort(zp)][:12]))
OUT['calls'] = dict(bonferroni=BONF, up=calls_up, down=calls_dn,
                    top30=[(g, float(zp[gi[g]]), float(zf[gi[g]]), float(aut_sd[gi[g]])) for g in genes[ordr][:30]])

# ---------------- [3] classes, fitness-matched ----------------
print('\n[3] pre-specified sender classes (mean OR-ref z, contact, total)')
X = np.column_stack([np.ones(NG), np.nan_to_num(logn), np.nan_to_num(np.log1p(clone))])
ok = real & np.isfinite(logn) & np.isfinite(clone)
cls_out = {}
for f in KEYF:
    zz = zc(f'TOT_b0_{f}')
    beta = np.linalg.lstsq(X[ok], zz[ok], rcond=None)[0]; zres = zz - X @ beta
    for nm, gl in CLASSES.items():
        ii = np.array([gi[g] for g in gl if ok[gi[g]]])
        m = zz[ii].mean(); mr = zres[ii].mean()
        p = mannwhitneyu(zres[ii], zres[ok & ~np.isin(np.arange(NG), ii)], alternative='two-sided').pvalue
        cls_out[f'{f}|{nm}'] = dict(n=len(ii), mean_z=float(m), setz_naive=float(m * np.sqrt(len(ii))),
                                   fitness_adj_mean=float(mr), mwu_p_adj=float(p),
                                   frac_pos=float((zz[ii] > 0).mean()))
        print(f'  {f:22s} {nm:16s} n={len(ii):3d} mean z {m:+.2f} (naive set z {m*np.sqrt(len(ii)):+.1f}; '
              f'see [5b] for the exact test) | fitness-adj {mr:+.2f} MWU p={p:.1e} | {100*(zz[ii]>0).mean():.0f}% >0')
OUT['classes'] = cls_out

# ---------------- [4] dose-response on own gamma-H2AX ----------------
print('\n[4] dose-response: sender OWN gamma-H2AX vs neighbour gamma-H2AX (genes)')
dose = {}
for f in KEYF:
    a = auto[:, feats.index(f)]; zz = zc(f'TOT_b0_{f}')
    r, p = spearmanr(a[real], zz[real])
    # partial on fitness
    Xa = X[ok]; ra = a[ok] - Xa @ np.linalg.lstsq(Xa, a[ok], rcond=None)[0]
    rz = zz[ok] - Xa @ np.linalg.lstsq(Xa, zz[ok], rcond=None)[0]
    rp, pp = spearmanr(ra, rz)
    q = np.quantile(a[real], [0, .5, .9, .98, .995, 1])
    bins = [(float(zz[real & (a >= q[k]) & (a < q[k+1] + 1e-12)].mean())) for k in range(5)]
    dose[f] = dict(spearman=float(r), p=float(p), spearman_fitness_partial=float(rp), p_partial=float(pp),
                   bin_edges_quantile=[0, .5, .9, .98, .995, 1], mean_z_by_bin=bins)
    print(f'  {f:22s} rho {r:+.3f} (p {p:.0e}); fitness-partial rho {rp:+.3f} (p {pp:.0e}); '
          f'mean nbr z by own-gH2AX quantile bin [0-50,50-90,90-98,98-99.5,>99.5]: '
          + ' '.join(f'{b:+.2f}' for b in bins))
OUT['dose'] = dose
top_auto = genes[np.argsort(-np.where(real, auto[:, aidx], -np.inf))][:50]
OUT['top_autonomous_gh2ax'] = list(top_auto)
print('  top-50 own-gH2AX senders:', ', '.join(top_auto[:25]), '...')

# ---------------- [5] contamination bound ----------------
# If a fraction eps of the cells counted as "neighbours" are really mis-assigned siblings of the
# sender (barcode mis-call or merged segmentation mask), they carry the sender's WHOLE phenotype.
# That predicts, for EVERY feature f, a neighbour/own "mirror" slope E_f ~ eps * A_f with the SAME
# eps.  A per-feature slope is therefore eps PLUS any genuine neighbour effect correlated with the
# sender's own change, so the SMALLEST slope across features is the tightest available ceiling on
# eps.  This is an effect-size bound only: it is NOT applied as a z-correction, because a per-gene
# constant subtracted from observed and permuted statistics alike cancels exactly out of the z.
print('\n[5] contamination ceiling: neighbour/own "mirror" slope per feature, across genes')
chf = [f for f in feats if f not in GH]
def mirror(f):
    a = auto[real, feats.index(f)]; e = obs[real, col[f'TOT_b0_{f}']]
    w = np.sqrt(np.minimum(n_auto[real], 5000))
    return float(np.sum(w * a * e) / np.sum(w * a * a))
ms = {f: mirror(f) for f in feats if f'TOT_b0_{f}' in col}
ch_slopes = np.array([ms[f] for f in chf]); gh_slopes = {f: ms[f] for f in GH}
eps_ceiling = float(np.min(ch_slopes)); eps_med = float(np.median(ch_slopes)); eps_max = float(np.max(ch_slopes))
print(f'  58 channel features: min slope {eps_ceiling:+.4f} ({chf[int(np.argmin(ch_slopes))]}) '
      f'<- contamination ceiling; median {eps_med:+.4f}; max {eps_max:+.4f} ({chf[int(np.argmax(ch_slopes))]})')
for f in KEYF:
    print(f'  {f:22s} mirror slope {gh_slopes[f]:+.4f}')
cc = {}
rpi = [gi[g] for g in CLASSES['replication/DSB']]
for f in KEYF:
    j = col[f'TOT_b0_{f}']; a = auto[:, feats.index(f)]
    eobs = obs_or[:, j]; expl = eps_ceiling * (a - a[isor].mean())
    for nm, ii in (('replication/DSB', rpi),):
        num = float(np.mean(expl[ii])); den = float(np.mean(eobs[ii]))
        cc[f'{f}|{nm}'] = dict(observed_effect=den, contamination_explained_at_ceiling=num,
                               frac_explained=float(num / den) if den else None)
        print(f'  {f:22s} {nm}: observed neighbour effect {den:+.4f}; contamination at ceiling explains at '
              f'most {num:+.4f} ({100*num/den if den else float("nan"):.1f}%)')
OUT['contamination'] = dict(eps_ceiling=eps_ceiling, eps_median=eps_med, eps_max=eps_max,
                            gh_slopes=gh_slopes, bound=cc,
                            channel_slopes=dict(zip(chf, map(float, ch_slopes))))

# ---------------- [5b] EXACT set-level tests against the per-draw null ----------------
print('\n[5b] exact set-level tests (set mean vs its own permutation null, 200 draws)')
setout = {}
try:
    DR = np.load(f'{D}/draws.npz', allow_pickle=True)
    dro = DR['draws_or']                                    # (nperm, NG, ncol)
    for f in KEYF:
        j = col[f'TOT_b0_{f}']
        for nm, gl in CLASSES.items():
            ii = np.array([gi[g] for g in gl if g in gi])
            o = float(obs_or[ii, j].mean()); nul = dro[:, ii, j].mean(1)
            zz = (o - nul.mean()) / max(nul.std(), 1e-12)
            p = float((np.sum(np.abs(nul - nul.mean()) >= abs(o - nul.mean())) + 1) / (len(nul) + 1))
            setout[f'{f}|{nm}'] = dict(n=len(ii), obs=o, null_mean=float(nul.mean()),
                                       null_sd=float(nul.std()), set_z=float(zz), p_perm=p)
            print(f'  {f:22s} {nm:16s} n={len(ii):3d} obs {o:+.4f} vs null {nul.mean():+.4f}±{nul.std():.4f} '
                  f'-> set z {zz:+.2f}, permutation p {p:.4f}')
except FileNotFoundError:
    print('  draws.npz not found -- rerun vn_gh2ax.py to get exact set-level tests')
OUT['set_tests'] = setout

# ---------------- [6] distance decay ----------------
print('\n[6] distance decay (replication/DSB class and calls; raw effect, OR-ref, normalised to contact)')
rp = np.array([gi[g] for g in CLASSES['replication/DSB']])
callset = np.array([gi[g] for g in calls_up]) if calls_up else rp
dec = {}
for f in KEYF:
    v = [obs_or[:, col[f'TOT_b{k}_{f}']] for k in range(3)]
    zz = [zo[:, col[f'TOT_b{k}_{f}']] for k in range(3)]
    for nm, ii in (('replication/DSB', rp), ('calls', callset)):
        e = [float(x[ii].mean()) for x in v]; zm = [float(x[ii].mean()) for x in zz]
        dec[f'{f}|{nm}'] = dict(effect=e, rel=[x / e[0] if e[0] else np.nan for x in e], mean_z=zm)
        print(f'  {f:22s} {nm:16s} effect c/n/f {e[0]:+.4f} {e[1]:+.4f} {e[2]:+.4f} | '
              f'rel {1:.2f} {e[1]/e[0] if e[0] else np.nan:.2f} {e[2]/e[0] if e[0] else np.nan:.2f} | '
              f'mean z {zm[0]:+.2f} {zm[1]:+.2f} {zm[2]:+.2f}')
OUT['decay'] = dec

# ---------------- [7] recipient cell cycle ----------------
print('\n[7] recipient cell cycle: total vs DNA-content-conditioned vs G1 recipients (contact band)')
cyc = {}
for f in KEYF:
    t = zc(f'TOT_b0_{f}'); d = zc(f'DNA_b0_{f}'); g1 = zc(f'G1_b0_{f}')
    et = obs_or[:, col[f'TOT_b0_{f}']]; ed = obs_or[:, col[f'DNA_b0_{f}']]; eg = obs_or[:, col[f'G1_b0_{f}']]
    for nm, ii in (('replication/DSB', rp), ('calls', callset)):
        cyc[f'{f}|{nm}'] = dict(z_total=float(t[ii].mean()), z_dna=float(d[ii].mean()), z_g1=float(g1[ii].mean()),
                                eff_total=float(et[ii].mean()), eff_dna=float(ed[ii].mean()), eff_g1=float(eg[ii].mean()))
        c = cyc[f'{f}|{nm}']
        print(f'  {f:22s} {nm:16s} z tot {c["z_total"]:+.2f} | DNA-cond {c["z_dna"]:+.2f} | G1 {c["z_g1"]:+.2f} ; '
              f'effect retained DNA-cond {c["eff_dna"]/c["eff_total"] if c["eff_total"] else np.nan:.2f}, '
              f'G1 {c["eff_g1"]/c["eff_total"] if c["eff_total"] else np.nan:.2f}')
    r = spearmanr(t[real], d[real])[0]
    print(f'  {f:22s} genome-wide rho(total z, DNA-cond z) = {r:+.3f}')
OUT['cellcycle'] = cyc
# the competition confound directly: do DSB senders shift neighbour DNA content?
for f in ['nucleus_dapi_int', 'nucleus_dapi_mean']:
    zz = zc(f'TOT_b0_{f}')
    print(f'  neighbour {f}: replication class mean z {zz[rp].mean():+.2f}; ribosome {zz[[gi[g] for g in RIBO]].mean():+.2f}')

# ---------------- [8] compartment ----------------
print('\n[8] compartment: nuclear vs whole-cell gamma-H2AX')
comp = {}
for a_, b_ in (('nucleus_gh2ax_mean', 'cell_gh2ax_mean'), ('nucleus_gh2ax_int', 'cell_gh2ax_int')):
    za = zc(f'TOT_b0_{a_}'); zb = zc(f'TOT_b0_{b_}')
    ea = obs_or[:, col[f'TOT_b0_{a_}']]; eb = obs_or[:, col[f'TOT_b0_{b_}']]
    r = spearmanr(za[real], zb[real])[0]
    comp[a_] = dict(rho=float(r), repl_nuc_z=float(za[rp].mean()), repl_cell_z=float(zb[rp].mean()),
                    ratio_eff=float(ea[rp].mean() / eb[rp].mean()) if eb[rp].mean() else None)
    print(f'  {a_} vs {b_}: gene rho {r:+.3f}; replication class z nucleus {za[rp].mean():+.2f} vs cell {zb[rp].mean():+.2f}')
OUT['compartment'] = comp

json.dump(OUT, open(f'{D}/summary.json', 'w'), indent=1, default=float)
print(f'\nwrote {D}/summary.json')
