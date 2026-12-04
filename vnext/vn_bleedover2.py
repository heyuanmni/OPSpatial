"""vNext -- bleedover analysis, part 2: gene-level discordance, band profile, and plausibility.

Reads bleedover.npz (matched autonomous/spatial in the identical 58-feature space) and the
band-resolved shared-basis statistic.  Thresholds are percentile-based because both sides are in
within-tile SD units, not z.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

B = np.load('/mnt/SPATIAL/vnext/bleedover.npz', allow_pickle=True)
A, S = B['A'], B['S']; gg = B['gene_real'].astype(str)
feats = B['feats'].astype(str); chan = B['chan'].astype(str); comp = B['comp'].astype(str)
beta = B['beta']; eps_pool = float(B['eps_pooled'])
NG, NF = A.shape
R = {}


def slope(a, s):
    d = float(a @ a)
    return float(a @ s) / d if d > 0 else np.nan


am = np.sqrt((A ** 2).mean(1)); sm = np.sqrt((S ** 2).mean(1))
EPS_CEIL = 0.0203          # nucleus-compartment floor from part 1

print('[4b] sign concordance, restricted to genes with real autonomous signal')
for q in (0.50, 0.90, 0.98):
    thr = np.quantile(am, q); k = am >= thr
    conc = np.array([(np.sign(A[k, f]) == np.sign(S[k, f])).mean() for f in range(NF)])
    print(f'     top {100*(1-q):4.0f}% by |A| (n={k.sum():4d}, |A|rms>{thr:.3f}): '
          f'median concordance {np.median(conc):.3f}  '
          f'features <50%: {(conc<0.5).sum()}/{NF}')
    R[f'conc_q{q}'] = dict(n=int(k.sum()), median=float(np.median(conc)),
                           n_disc=int((conc < 0.5).sum()))

print('\n[6b] per-gene mirror slope among genes with BOTH strong autonomous and strong spatial')
k = (am >= np.quantile(am, 0.90)) & (sm >= np.quantile(sm, 0.90))
pg = np.array([slope(A[g], S[g]) for g in range(NG)])
print(f'     n={k.sum()} genes; median slope {np.median(pg[k]):+.4f}, '
      f'IQR {np.percentile(pg[k],25):+.4f}..{np.percentile(pg[k],75):+.4f}')
print(f'     spread across genes is {np.percentile(pg[k],75)-np.percentile(pg[k],25):.4f} wide -- '
      f'contamination predicts a single value for every gene')
neg = k & (pg < 0)
print(f'     strong genes ANTI-correlated with their own autonomous profile: {neg.sum()}')
if neg.sum():
    o = np.argsort(pg[neg])
    print('       ' + ', '.join(f'{g}({v:+.3f})' for g, v in zip(gg[neg][o][:14], pg[neg][o][:14])))
R['per_gene_strong'] = dict(n=int(k.sum()), median=float(np.median(pg[k])),
                            iqr=[float(np.percentile(pg[k], 25)), float(np.percentile(pg[k], 75))],
                            n_anti=int(neg.sum()),
                            anti=[[str(g), float(v)] for g, v in zip(gg[neg], pg[neg])][:40])

print('\n[6c] per-gene: how much of each hit\'s spatial signature survives removing eps*A?')
for nm, e in (('plausible eps (nucleus floor)', EPS_CEIL), ('pooled eps (all mirror)', eps_pool)):
    res = S - e * A
    frac = (res[k] ** 2).sum(1) / np.maximum((S[k] ** 2).sum(1), 1e-12)
    print(f'     {nm:30s} eps={e:.4f}: median retained {100*np.median(frac):.1f}% '
          f'(worst gene {100*frac.min():.1f}%)')
    R[f'retain_{"ceil" if e==EPS_CEIL else "pool"}'] = float(100 * np.median(frac))
res = S - EPS_CEIL * A
fr = (res[k] ** 2).sum(1) / np.maximum((S[k] ** 2).sum(1), 1e-12)
o = np.argsort(fr)
print('     most contamination-explainable strong genes: ' +
      ', '.join(f'{g}({100*v:.0f}%)' for g, v in zip(gg[k][o][:10], fr[o][:10])))
print('     most contamination-RESISTANT strong genes:   ' +
      ', '.join(f'{g}({100*v:.0f}%)' for g, v in zip(gg[k][o][-10:], fr[o][-10:])))
R['gene_retained_ceiling'] = {str(g): float(100 * v) for g, v in zip(gg[k], fr)}

print('\n[8] band-resolved mirror slope (44 shared features; contamination via miscalled siblings')
print('    is clonal so it is contact-weighted; the same-gene route is NOT distance-dependent)')
bb = np.load('/mnt/SPATIAL/vnext/fig5_shared_bands.npz', allow_pickle=True)
sf = [str(x) for x in bb['feats']]; obs = bb['obs']
gall = bb['genes'].astype(str)
import re
isor_all = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in gall])
ntc_all = np.array([g.startswith('nontarget') for g in gall])
real_all = ~isor_all & ~ntc_all
fi = [list(feats).index(f) for f in sf]
Ash = np.zeros((real_all.sum(), len(sf)))
idx_real = np.where(real_all)[0]
gmap = {g: i for i, g in enumerate(gg)}
keep = np.array([i for i, g in enumerate(gall) if real_all[i] and g in gmap])
Ash = A[[gmap[gall[i]] for i in keep]][:, fi]
rows = []
for b in range(3):
    O = obs[:, b, :]
    O = O - O[isor_all].mean(0, keepdims=True)
    Sb = O[keep]
    bet = np.array([slope(Ash[:, f], Sb[:, f]) for f in range(len(sf))])
    rows.append(dict(band=b, median=float(np.median(bet)), q05=float(np.quantile(bet, .05)),
                     max=float(bet.max())))
    print(f'     band {b} ({["0-16","16-24","24-32"][b]} um): median slope {np.median(bet):+.4f}  '
          f'5th pct {np.quantile(bet,.05):+.4f}  max {bet.max():+.4f}')
r0, r2 = rows[0]['median'], rows[2]['median']
print(f'     contact/far ratio of median slope: {r0/r2:.2f}x')
R['bands'] = rows

print('\n[9] plausibility: what miscall rate would be needed to explain the whole mirror?')
print(f'     pooled mirror slope eps_hat = {eps_pool:.4f}  -> {100*eps_pool:.1f}% of the neighbour')
print(f'     statistic would have to come from self-contamination.')
print(f'     nucleus-compartment floor  = {EPS_CEIL:.4f}  -> {100*EPS_CEIL:.1f}%, which bounds the')
print(f'     component that behaves like uniform contamination.')
tot = float((S ** 2).sum())
print(f'     at eps={EPS_CEIL:.4f}: {100*float(((S-EPS_CEIL*A)**2).sum())/tot:.1f}% of the spatial '
      f'signal survives.')
json.dump(R, open('/mnt/SPATIAL/vnext/bleedover2.json', 'w'), indent=1, default=float)
print('\nwrote bleedover2.json')
