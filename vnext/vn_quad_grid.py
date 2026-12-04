"""vNext -- score the hand-built non-linear readout against the linear one, same basis.

quad_sig.npz holds one gene-level signature over 88 columns: 20 linear autonomous-PC scores, their
20 squares, 28 cross-products of the top 8, and 20 absolute values.  Because the gene-level
statistic is a MEAN over edges, the square columns are neighbour VARIANCE responses and the cross
columns are neighbour COVARIANCE responses -- precisely what a mean-only linear estimator cannot
represent.

Every sub-block is scored with the identical retrieval metric, so `lin20` is an exact linear
control: same cells, same edges, same basis, same normalisation, only the extra columns differ.

usage: vn_quad_grid.py
"""
import sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

VN = '/mnt/SPATIAL/vnext'
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
Qd = np.load(f'{VN}/quad_sig.npz', allow_pickle=True)
genes = F['genes'].astype(str); nobs = F['n']
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
real = ~orm & ~ntc & (nobs > 200)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and real[i]])
gk = genes[keep]; gts = L.all_gts(gk)
NP_ = int(Qd['npc']); NX = int(Qd['n_cross'])


def prp(X):
    X = np.nan_to_num(np.asarray(X, float))
    return L.blockprep(X / L.mad_scale(X), 'mag')


def mAP(X):
    Cm = L.cos(prp(X))
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, adj)[1])) for gn, adj in gts.items()}


def orref(X):
    return X - X[orm].mean(0, keepdims=True)


S = orref(Qd['obs']); A = orref(Qd['auto'])
blocks = {
    'lin20':      np.arange(0, NP_),
    'sq_only':    np.arange(NP_, 2 * NP_),
    'cross_only': np.arange(2 * NP_, 2 * NP_ + NX),
    'abs_only':   np.arange(2 * NP_ + NX, 2 * NP_ + NX + NP_),
    'lin+sq':     np.arange(0, 2 * NP_),
    'lin+sq+x':   np.arange(0, 2 * NP_ + NX),
    'all88':      np.arange(0, 2 * NP_ + NX + NP_),
}
raw = mAP(orref(F['obs'])[keep])['CORUM_filtered']
print(f'{len(gk)} genes | raw202 spatial mAP (CORUM_filtered) = {raw:.4f}\n')
print(f'{"block":<12}{"dim":>5}' + ''.join(f'{k:>17}' for k in gts) + f'{"vs lin20":>12}')
print('-' * 80)
res = {}
lin = None
for nm, ix in blocks.items():
    m = mAP(S[keep][:, ix])
    if nm == 'lin20':
        lin = m['CORUM_filtered']
    d = 100 * (m['CORUM_filtered'] - lin) / lin if lin else 0.0
    res[nm] = dict(dim=int(len(ix)), **m, vs_lin20_pct=float(d))
    print(f'{nm:<12}{len(ix):>5}' + ''.join(f'{m[k]:>17.4f}' for k in gts) + f'{d:>+11.1f}%')

print(f'\nlinear control lin20 = {lin:.4f}   raw202 = {raw:.4f}')
best = max(((k, v['CORUM_filtered']) for k, v in res.items() if k != 'lin20'), key=lambda x: x[1])
print(f'best non-linear block: {best[0]} = {best[1]:.4f} '
      f'({100*(best[1]-lin)/lin:+.1f}% vs lin20, {100*(best[1]-raw)/raw:+.1f}% vs raw202)')
if best[1] <= max(lin, raw):
    print('\n=> non-linearity in the READOUT buys nothing here.  Since a mean over squares IS a')
    print('   variance response, this says the neighbour effect is a mean shift, not a change in')
    print('   the spread or shape of the recipient distribution -- which bounds what any learned')
    print('   per-cell encoder can recover by the same route.')
json.dump(dict(raw202=raw, blocks=res), open(f'{VN}/quad_grid.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/quad_grid.json')
