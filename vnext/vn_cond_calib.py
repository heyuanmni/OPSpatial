"""vNext -- calibrated per-gene tests, with two independent nulls and two independent control sets.

WHY THIS EXISTS. The first pass calibrated the three contrasts against a whole-clone label
permutation and got lambda_OR = 129 with 28/28 OR controls called. That is a hard failure, and
4,699 of 5,021 genes being called says the inflation is not specific to the control set.

Hypothesis (H1): a label-permutation null COLLAPSES for an embedding model. Under permuted labels
there is no learnable gene signal, so weight decay and the optimiser shrink the embeddings toward
zero. The null distribution concentrates near 0 rather than preserving magnitude and randomising
direction, so z = (obs - mu)/sd inflates for every gene including the controls.

Hypothesis (H2, raised by the user): the 28 OR cutting controls are internally HETEROGENEOUS.
They cut at 28 different loci in different chromatin contexts with different efficiencies, so they
may carry reproducible gene-specific structure and not be a null set at all.

These are distinguishable, and the design below distinguishes them rather than arguing.

TWO NULLS
  fold   -- fold-to-fold variation of the contrast across the 8 held-out plates. Needs no
            retraining, cannot collapse, and tests the right question: is this gene's effect
            REPRODUCIBLE across independent plates. This is the same logic as the project's
            split-half whitening (W = cov(S0-S1)/2).
  perm   -- the 20 whole-clone label permutations, retrained. Kept as a secondary so the two can
            be compared; if they disagree, H1 is supported.

TWO CONTROL SETS
  OR     -- 28 olfactory-receptor cutting controls, OR-referenced. Sensitive to BOTH H1 and H2.
  NTCps  -- non-targeting pseudo-genes built by splitting the NTC guides, NTC-referenced.
            Sensitive to H1 ALONE, because they are homogeneous by construction.

  inflated on BOTH   -> H1: the null is at fault, the control set is irrelevant
  inflated on OR ONLY-> H2: OR heterogeneity, and the fix is a trimmed OR set

NOTE on referencing: OR stays the reference for the contrasts themselves (it subtracts the DSB
response, which NTC structurally cannot do -- NTC guides do not cut, which is why `nontargeting`
is the most extreme winner-pole gene of 5,050 here). NTC pseudo-genes are used only as a second
calibration yardstick, referenced to their own mean so they are null by construction.

usage: vn_cond_calib.py [arch] [fdr]
"""
import os, sys, glob, re, json, collections
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
FDR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
MEDCHI2 = 0.45493642311957305
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
real, null = {}, collections.defaultdict(dict)
for f in glob.glob(f'{VN}/cond_out_gpu/{ARCH}_*.npz'):
    z = np.load(f, allow_pickle=True)
    if 'd_self' not in z: continue
    p, fo = int(z.get('perm', 0)), int(z['fold'])
    d = {k: z[k] for k in ('d_self', 'd_nbr', 'd_dens')}
    if p == 0: real[fo] = d
    else: null[p][fo] = d
FO = sorted(real)
# Reals may carry appended NTC pseudo-gene rows that the permutation nulls (run earlier) lack.
# Keep the full-width reals for the fold null and the NTC yardstick; truncate to the common width
# only where real and null are compared directly.
if FO:
    ws = {real[f]['d_self'].shape[0] for f in FO}
    if len(ws) > 1:
        w = min(ws)
        print(f'real folds have mixed widths {sorted(ws)} -> truncating all to {w}')
        for f in FO: real[f] = {k: v[:w] for k, v in real[f].items()}
PM = sorted([p for p in null if set(null[p]) >= set(FO)])
NW_ = min([real[FO[0]]['d_self'].shape[0]] +
          ([null[PM[0]][FO[0]]['d_self'].shape[0]] if PM else [])) if FO else 0
cut = lambda d: {k: v[:NW_] for k, v in d.items()}
# With NTCPSEUDO=k the model carries k extra pseudo-gene rows appended after the 5,050 real ones,
# so the contrast arrays are longer than the gene masks. Pad the masks rather than truncating the
# contrasts -- the pseudo-gene rows are the second calibration yardstick.
if FO:
    NROW = real[FO[0]]['d_self'].shape[0]
    if NROW > len(genes):
        k = NROW - len(genes)
        pad = lambda v, fill=False: np.concatenate([v, np.full(k, fill, bool)])
        orm, ntc = pad(orm), pad(ntc)
        genes = np.concatenate([genes, np.array([f'NTCps{i:03d}' for i in range(k)])])
        print(f'{k} NTC pseudo-gene rows appended (model NG={NROW})')
print(f'{ARCH}: {len(FO)} real folds {FO} | {len(PM)} permutation draws\n')
KEYS = ('d_self', 'd_nbr', 'd_dens')
QN = {'d_self': '(iii) SELF    perturbed vs control',
      'd_nbr':  '(i)   SENDER  neighbour of g vs of control',
      'd_dens': '(ii)  DENSITY effect modification gamma(g)'}

# ---------------- H1: does the permutation null collapse? ----------------
m = (~orm) & (~ntc)
if PM and FO:
    print('H1  does the permutation null COLLAPSE rather than randomise?')
    print(f'{"contrast":10s}{"||real||":>11}{"||null||":>11}{"ratio":>8}   verdict')
    print('-' * 64)
    for k in KEYS:
        ro = np.linalg.norm(np.mean([real[f][k][:NW_] for f in FO], 0), axis=1)
        nu = np.stack([np.linalg.norm(np.mean([null[p][f][k][:NW_] for f in FO], 0), axis=1)
                       for p in PM])
        mm = m[:NW_]
        r = nu[:, mm].mean() / max(ro[mm].mean(), 1e-12)
        print(f'{k:10s}{ro[mm].mean():>11.4f}{nu[:, mm].mean():>11.4f}{r:>8.3f}   '
              f'{"COLLAPSED -> null invalid" if r < 0.5 else "magnitude preserved"}')

# ---------------- H2: are the OR controls heterogeneous? ----------------
if len(FO) >= 2:
    print('\nH2  are the OR controls internally HETEROGENEOUS?')
    print('    split-half across plate folds -- heterogeneity reproduces, noise does not')
    h = len(FO) // 2
    A, B = FO[:h], FO[h:]
    print(f'{"contrast":10s}{"OR split-half r":>18}{"real-gene split-half r":>25}')
    print('-' * 55)
    for k in KEYS:
        a = np.mean([real[f][k] for f in A], 0); b = np.mean([real[f][k] for f in B], 0)
        def cr(s):
            x, y = a[s] - a[s].mean(0), b[s] - b[s].mean(0)
            return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])
        print(f'{k:10s}{cr(orm):>18.3f}{cr(m):>25.3f}')
    print('    OR r ~ 0        -> ORs are noise, a valid yardstick (supports H1)')
    print('    OR r comparable -> ORs carry reproducible structure (supports H2)')

# ---------------- the two z constructions ----------------
def z_fold(k):
    """reproducibility across independent plates: mean / SE over folds. Cannot collapse."""
    S = np.stack([real[f][k] for f in FO])                     # (F, G, NF)
    mu = S.mean(0); se = S.std(0, ddof=1) / np.sqrt(len(FO))
    t = mu / np.maximum(se, 1e-12)
    return np.sqrt((t ** 2).sum(1) / t.shape[1])               # RMS t over features

def z_perm(k):
    o = np.linalg.norm(np.mean([real[f][k][:NW_] for f in FO], 0), axis=1)
    n = np.stack([np.linalg.norm(np.mean([null[p][f][k][:NW_] for f in FO], 0), axis=1) for p in PM])
    z = (o - n.mean(0)) / n.std(0).clip(min=1e-12)
    out = np.zeros(len(genes)); out[:NW_] = z; return out

def report(name, zf, ctrl, ctrl_name):
    lam = float(np.median(zf[ctrl] ** 2) / MEDCHI2)
    p = 2 * stats.norm.sf(np.abs(zf))
    ps = np.sort(p[m]); M = len(ps)
    sig = ps <= FDR * np.arange(1, M + 1) / M
    thr = ps[np.max(np.where(sig)[0])] if sig.any() else 0.0
    return lam, int(((p <= thr) & m).sum()), int(((p <= thr) & ctrl).sum())

NTCps = None
if FO:
    NROW = real[FO[0]]['d_self'].shape[0]
    if os.path.exists(f'{VN}/ntc_pseudogenes.npz'):
        mk = np.load(f'{VN}/ntc_pseudogenes.npz')['mask']
        if len(mk) == NROW and mk.sum() > 1:
            NTCps = mk
    if NTCps is None and NROW > 5050:          # fall back to "rows past the real gene list"
        NTCps = np.zeros(NROW, bool); NTCps[5050:] = True

print(f'\nCALIBRATION 2x2   (target: lambda ~ 1, ~0 control calls)')
print(f'{"question":42s}{"null":>7}{"control":>9}{"lambda":>9}{"calls":>8}{"ctrl calls":>12}')
print('-' * 88)
out = {}
for k, lab in QN.items():
    for nn, zf in (('fold', z_fold(k)),) + ((('perm', z_perm(k)),) if PM else ()):
        for cn, cm in (('OR', orm),) + ((('NTCps', NTCps),) if NTCps is not None else ()):
            lam, ca, cc = report(k, zf, cm, cn)
            print(f'{lab:42s}{nn:>7}{cn:>9}{lam:>9.3f}{ca:>8}{cc:>12}')
            out[f'{k}|{nn}|{cn}'] = dict(lam=lam, calls=ca, ctrl_calls=cc)
        if nn == 'fold':
            top = [str(genes[i]) for i in np.argsort(-zf)[:8] if m[i]][:5]
            out[f'{k}|top'] = top
print(f'\ntop genes by the FOLD-REPRODUCIBILITY z (the null that cannot collapse)')
for k, lab in QN.items():
    if f'{k}|top' in out: print(f'   {lab:42s}{", ".join(out[f"{k}|top"])}')
json.dump(out, open(f'{VN}/cond_calib_{ARCH}.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/cond_calib_{ARCH}.npz', genes=genes,
         **{f'zfold_{k}': z_fold(k) for k in KEYS},
         **({f'zperm_{k}': z_perm(k) for k in KEYS} if PM else {}))
print(f'\nwrote {VN}/cond_calib_{ARCH}.npz/.json')
