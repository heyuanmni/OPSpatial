"""vNext -- does the SPATIAL block add anything to the AUTONOMOUS one, at 58 vs 202 features?

The project's central negative result is A+S ~= A: spatial signatures re-measure autonomous axes
rather than adding orthogonal functional information.  That was established on 58 features.  The
202-feature deposit gave +12% spatial mAP on its own, so this re-runs the decisive comparison with
everything the deposit offers on BOTH sides.

Arms (all with identical preprocessing and the same retrieval metric):
  A      autonomous only
  S      spatial only
  A+S    co-embedded, spatial share w swept
  S_perp spatial residualised on autonomous, cross-fitted across genes
  A+S_perp
"""
import numpy as np, sys, json
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

F = np.load('/mnt/SPATIAL/vnext/fullfeat.npz', allow_pickle=True)
genes = F['genes'].astype(str); feats = F['feats'].astype(str)
S202 = F['obs']; A202 = F['auto']; sub = F['sub_idx']; nobs = F['n']
import re
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
real = ~orm & ~ntc & (nobs > 200)
S202 = S202 - S202[orm].mean(0, keepdims=True)
A202 = A202 - A202[orm].mean(0, keepdims=True)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ga = cp['genes'].astype(str); CP = cp['median_Z']; ai = {g: i for i, g in enumerate(ga)}
keep = np.array([i for i, g in enumerate(genes) if g in ai and real[i]])
gk = genes[keep]; CPk = CP[[ai[g] for g in gk]]
print(f'{len(gk)} genes | {len(feats)} features | median {np.median(nobs[keep]):.0f} edges/gene\n')


def prp(X):
    X = np.nan_to_num(np.asarray(X, float)); return L.blockprep(X / L.mad_scale(X), 'mag')


gts = L.all_gts(gk)
def mAP(X):
    Cm = L.cos(prp(X)); out = {}
    for gn, adj in gts.items():
        q, ap = L.ap_per_gene(Cm, adj); out[gn] = float(np.nanmean(ap))
    return out


blocks = {}
for tag, A, S in (('58', A202[keep][:, sub], S202[keep][:, sub]),
                  ('202', A202[keep], S202[keep])):
    An, Sn = prp(A), prp(S)
    Sp, _r2, _pool = L.crossfit_resid(Sn, An)
    blocks[tag] = dict(A=An, S=Sn, Sp=prp(Sp))
_cpA = prp(CPk); _cpS = prp(S202[keep])
_cpSp, _, _cpr2 = L.crossfit_resid(_cpS, _cpA)
blocks['CP473'] = dict(A=_cpA, S=_cpS, Sp=prp(_cpSp))
print(f'cross-fit R2 of autonomous->spatial (CP473): {_cpr2:.3f}')

rows = []
for tag, b in blocks.items():
    for arm, X in (('A', b['A']), ('S', b['S']), ('S_perp', b['Sp'])):
        rows.append((tag, arm, '-', mAP(X)))
    best = {}
    for w in (0.05, 0.1, 0.2, 0.35, 0.5):
        m = mAP(L.coembed(b['A'], b['S'], w))
        if not best or m['CORUM_filtered'] > best[1]['CORUM_filtered']: best = (w, m)
    rows.append((tag, 'A+S', f'w={best[0]}', best[1]))
    bestp = {}
    for w in (0.05, 0.1, 0.2, 0.35, 0.5):
        m = mAP(L.coembed(b['A'], b['Sp'], w))
        if not bestp or m['CORUM_filtered'] > bestp[1]['CORUM_filtered']: bestp = (w, m)
    rows.append((tag, 'A+S_perp', f'w={bestp[0]}', bestp[1]))

print(f'{"features":<9}{"arm":<10}{"w":<8}' + ''.join(f'{k:>17}' for k in gts))
print('-' * 78)
for tag, arm, w, m in rows:
    print(f'{tag:<9}{arm:<10}{w:<8}' + ''.join(f'{m[k]:>17.4f}' for k in gts))
print()
for tag in ('58', '202', 'CP473'):
    a = [r for r in rows if r[0] == tag and r[1] == 'A'][0][3]['CORUM_filtered']
    s = [r for r in rows if r[0] == tag and r[1] == 'A+S'][0][3]['CORUM_filtered']
    sp = [r for r in rows if r[0] == tag and r[1] == 'A+S_perp'][0][3]['CORUM_filtered']
    print(f'{tag:>6}: A={a:.4f}  A+S={s:.4f} ({100*(s-a)/a:+.1f}%)  '
          f'A+S_perp={sp:.4f} ({100*(sp-a)/a:+.1f}%)')
json.dump([[t, a, w, m] for t, a, w, m in rows],
          open('/mnt/SPATIAL/vnext/as_grid.json', 'w'), indent=1)
print('\nwrote as_grid.json')
