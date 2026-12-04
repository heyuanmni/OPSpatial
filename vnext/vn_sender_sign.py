"""vNext -- is the SpatialProp SENDER signature just the autonomous profile, and with which sign?

f(A[g]) is a function of A[g] by construction, so the question is not WHETHER it tracks A but HOW:
a positive copy (neighbours do the same as the perturbed cell -- consistent with leakage or shared
microenvironment) or a sign-flipped one (neighbours do the OPPOSITE -- consistent with competition
for space/nutrients, the perturbed cell shrinking and its neighbours expanding).

Both signatures are z-scored per feature across genes before comparison, because SENDER lives in
the standardised target space and A in raw feature units; without that the cosine is dominated by
the scale mismatch rather than the direction.

The estimator's own measured spatial signature is carried through the same analysis, since that is
the quantity the paper reports and the one where a flip would be a biological claim rather than a
property of a learned map.

usage: vn_sender_sign.py [sig.npz]
"""
import sys, re, json
import numpy as np

VN = '/mnt/SPATIAL/vnext'
SIG = sys.argv[1] if len(sys.argv) > 1 else f'{VN}/sp_signature_mknn4-gene.npz'
H = np.load(f'{VN}/halfsplit.npz', allow_pickle=True)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = H['genes'].astype(str); feats = F['feats'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')
ok = ~orm & ~ntc & (H['n0'] > 100) & (H['n1'] > 100)
ctr = lambda X: X - X[orm].mean(0, keepdims=True)


def zf(X):
    """z-score each FEATURE across genes, so direction is comparable across spaces"""
    X = np.asarray(X, float)[ok]
    return (X - X.mean(0)) / np.maximum(X.std(0), 1e-12)


A = zf(ctr(F['auto']))
Mest = zf(0.5 * (ctr(H['S0']) + ctr(H['S1'])))
Z = np.load(SIG)
Msnd = zf(0.5 * (ctr(Z['S0'].astype(float)) + ctr(Z['S1'].astype(float))))
Mrcv = zf(0.5 * (ctr(Z['R0'].astype(float)) + ctr(Z['R1'].astype(float))))
gk = genes[ok]
amag = np.linalg.norm(A, axis=1)
strong = amag >= np.quantile(amag, 0.90)          # genes with a real autonomous phenotype
print(f'{ok.sum()} genes | {len(feats)} features | {strong.sum()} genes in the top decile of |A|\n')


def report(name, M):
    cs = (M * A).sum(1) / np.maximum(np.linalg.norm(M, axis=1) * amag, 1e-12)   # per-gene cosine
    b = (M * A).sum(1) / np.maximum((A * A).sum(1), 1e-12)                      # per-gene slope
    pf = np.array([np.corrcoef(M[:, j], A[:, j])[0, 1] for j in range(M.shape[1])])
    row = dict(name=name,
               cos_all=float(np.mean(cs)), cos_strong=float(np.mean(cs[strong])),
               med_cos_strong=float(np.median(cs[strong])),
               pct_pos_strong=float(100 * (cs[strong] > 0).mean()),
               slope_strong=float(np.median(b[strong])),
               feat_r_mean=float(pf.mean()), pct_feat_neg=float(100 * (pf < 0).mean()),
               pf=pf, cs=cs)
    return row


rows = [report('estimator spatial', Mest), report('sp SENDER', Msnd), report('sp RECEIVED', Mrcv)]
print(f'{"signature":20s}{"cos(all)":>10}{"cos(top|A|)":>13}{"median":>9}'
      f'{"% pos":>8}{"slope":>9}{"mean feat r":>13}{"% feats neg":>13}')
print('-' * 95)
for r in rows:
    print(f'{r["name"]:20s}{r["cos_all"]:>+10.3f}{r["cos_strong"]:>+13.3f}{r["med_cos_strong"]:>+9.3f}'
          f'{r["pct_pos_strong"]:>8.1f}{r["slope_strong"]:>+9.3f}{r["feat_r_mean"]:>+13.3f}'
          f'{r["pct_feat_neg"]:>13.1f}')

print('\n--- features where the SENDER most strongly FLIPS sign vs autonomous ---')
pf = rows[1]['pf']; o = np.argsort(pf)
print(f'{"feature":52s}{"SENDER r":>10}{"estimator r":>13}')
for j in o[:12]:
    print(f'{feats[j][:50]:52s}{pf[j]:>+10.3f}{rows[0]["pf"][j]:>+13.3f}')
print(f'\n--- features where it most strongly AGREES ---')
for j in o[-8:][::-1]:
    print(f'{feats[j][:50]:52s}{pf[j]:>+10.3f}{rows[0]["pf"][j]:>+13.3f}')

# is the flip concentrated in a coherent direction? compare leading axes
ua, sa, _ = np.linalg.svd(A - A.mean(0), full_matrices=False)
us, ss, _ = np.linalg.svd(Msnd - Msnd.mean(0), full_matrices=False)
print(f'\nleading-axis alignment (gene scores): PC1 r = '
      f'{np.corrcoef(ua[:,0], us[:,0])[0,1]:+.3f}   PC2 r = {np.corrcoef(ua[:,1], us[:,1])[0,1]:+.3f}')
json.dump({r['name']: {k: v for k, v in r.items() if k not in ('pf', 'cs')} for r in rows},
          open(f'{VN}/sender_sign.json', 'w'), indent=1)
np.savez(f'{VN}/sender_sign.npz', genes=gk, feats=feats,
         **{f'pf_{i}': r['pf'] for i, r in enumerate(rows)},
         **{f'cos_{i}': r['cs'] for i, r in enumerate(rows)})
print(f'\nwrote {VN}/sender_sign.json and .npz')
