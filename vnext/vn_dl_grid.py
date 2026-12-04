"""vNext -- does a learned readout beat PCA on the SAME primary features?

Four outcome representations, one estimator, one retrieval metric:

  raw202        the 202 deposited features, as vn_fullfeat.py produced them
  pca80         the SAME features linearly compressed to 80 dims.  Because the estimator is
                linear in the outcome, the gene-level signature of R@V is exactly
                (gene-level signature of R)@V, so this is obtained by projecting raw202 through
                the top-80 eigenvectors of the CELL-LEVEL residual covariance -- the matched
                linear control for the encoder, not a gene-level PCA (which would be a different
                and much easier problem).
  learn80_real  the channel-factored encoder, trained to detect module contact
  learn80_perm  the identical encoder trained on donor labels permuted within tile x clone-size
                strata.  Same architecture, same class balance, same degree structure, same
                clonal geometry -- the only thing removed is the true donor identity.

learn80_perm is the arm that decides the claim.  A learned readout can beat PCA simply by being a
better non-linear basis for the autonomous phenotype, which would improve mAP while telling us
nothing about neighbour effects.  If learn80_perm matches learn80_real, that is what happened.

usage: vn_dl_grid.py
"""
import os, sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

VN = '/mnt/SPATIAL/vnext'
WS = (0.05, 0.1, 0.2, 0.35, 0.5)

F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = F['genes'].astype(str)
S202, A202, nobs = F['obs'], F['auto'], F['n']
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
real = ~orm & ~ntc & (nobs > 200)

cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and real[i]])
gk = genes[keep]
gts = L.all_gts(gk)


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X):
    Cm = L.cos(prp(X))
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, adj)[1])) for gn, adj in gts.items()}


def orref(X):
    return X - X[orm].mean(0, keepdims=True)


arms = {}
arms['raw202'] = (orref(A202)[keep], orref(S202)[keep])

dl = {}
for a in ('real', 'perm'):
    p = f'{VN}/dl_sig_{a}.npz'
    if os.path.exists(p):
        dl[a] = np.load(p, allow_pickle=True)

if dl:
    G = list(dl.values())[0]['gram']                  # cell-level residual covariance, 202x202
    ev, V = np.linalg.eigh(G)
    V80 = V[:, np.argsort(-ev)[:80]]
    ve = float(np.sort(ev)[::-1][:80].sum() / ev.sum())
    print(f'cell-level PCA-80 captures {100*ve:.1f}% of residual variance')
    arms['pca80'] = (orref(A202 @ V80)[keep], orref(S202 @ V80)[keep])
    for a, z in dl.items():
        arms[f'learn80_{a}'] = (orref(z['auto'])[keep], orref(z['obs'])[keep])
else:
    print('NOTE: no dl_sig_*.npz yet -- running raw202 only')

print(f'{len(gk)} genes | median {np.median(nobs[keep]):.0f} edges/gene\n')
rows, summ = [], {}
for tag, (A, S) in arms.items():
    An, Sn = prp(A), prp(S)
    Sp, _r2c, pooled = L.crossfit_resid(Sn, An)
    Spn = prp(Sp)
    for arm, X in (('A', An), ('S', Sn), ('S_perp', Spn)):
        rows.append((tag, arm, '-', mAP(X)))
    for nm, B in (('A+S', Sn), ('A+S_perp', Spn)):
        best = None
        for w in WS:
            m = mAP(L.coembed(An, B, w))
            if best is None or m['CORUM_filtered'] > best[1]['CORUM_filtered']:
                best = (w, m)
        rows.append((tag, nm, f'w={best[0]}', best[1]))
    summ[tag] = dict(dim=int(S.shape[1]), auto_explains_spatial_R2=float(pooled))

print(f'{"repr":<15}{"arm":<10}{"w":<8}' + ''.join(f'{k:>17}' for k in gts))
print('-' * 84)
for tag, arm, w, m in rows:
    print(f'{tag:<15}{arm:<10}{w:<8}' + ''.join(f'{m[k]:>17.4f}' for k in gts))

print('\n=== SPATIAL-ONLY mAP (CORUM_filtered): the benchmark the encoder has to win ===')
base = [r for r in rows if r[0] == 'raw202' and r[1] == 'S'][0][3]['CORUM_filtered']
for tag in arms:
    s = [r for r in rows if r[0] == tag and r[1] == 'S'][0][3]['CORUM_filtered']
    print(f'   {tag:<15} S={s:.4f}  ({100*(s-base)/base:+.1f}% vs raw202)   '
          f'dim={summ[tag]["dim"]}  autonomous explains {100*summ[tag]["auto_explains_spatial_R2"]:.1f}% of it')

if 'learn80_real' in arms and 'learn80_perm' in arms:
    r = [x for x in rows if x[0] == 'learn80_real' and x[1] == 'S'][0][3]['CORUM_filtered']
    p = [x for x in rows if x[0] == 'learn80_perm' and x[1] == 'S'][0][3]['CORUM_filtered']
    print(f'\n   REAL minus PERM supervision: {r:.4f} - {p:.4f} = {r-p:+.4f} '
          f'({100*(r-p)/max(p,1e-12):+.1f}%)')
    print('   (anything the permuted encoder also achieves is a better non-linear basis for the')
    print('    autonomous phenotype, not evidence of neighbour signal)')

print('\n=== does spatial still add nothing to autonomous? ===')
for tag in arms:
    a = [x for x in rows if x[0] == tag and x[1] == 'A'][0][3]['CORUM_filtered']
    s = [x for x in rows if x[0] == tag and x[1] == 'A+S'][0][3]['CORUM_filtered']
    sp = [x for x in rows if x[0] == tag and x[1] == 'A+S_perp'][0][3]['CORUM_filtered']
    print(f'   {tag:<15} A={a:.4f}  A+S={s:.4f} ({100*(s-a)/a:+.1f}%)  '
          f'A+S_perp={sp:.4f} ({100*(sp-a)/a:+.1f}%)')

json.dump({'rows': [[t, a, w, m] for t, a, w, m in rows], 'summary': summ},
          open(f'{VN}/dl_grid.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/dl_grid.json')
