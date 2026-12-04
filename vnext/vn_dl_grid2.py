"""vNext -- does ANY learned readout beat the linear one, on held-out genes?

Every learned arm here is gene-disjoint by construction: a gene's signature is built only by the
fold model that never trained on it.  So the whole 5,021-gene set is out-of-fold and the numbers
are directly comparable to the raw202 baseline.

Arms and the linear control each one has to beat:

  raw202    the 202 deposited features (the published estimator)            S = 0.0338
  pcaV20    raw202 projected onto the SAME 20 autonomous PCs the supervised encoders predict into
            -- the exact linear analogue: same output space, linear map instead of a network
  pca80     raw202 compressed to 80 dims by cell-level PCA -- the linear analogue of the AE
  donor20   per-cell regression to the donor's profile
  agg20     same, plus the cross-plate aggregation-aware InfoNCE term
  perm20    donor arm with donor genes shuffled: the null every learned arm must clear
  ae80      unsupervised autoencoder, never sees a label

usage: vn_dl_grid2.py
"""
import os, sys, re, json
import numpy as np
sys.path.insert(0, '/mnt/SPATIAL/step16')
import s16_lib as L

VN = '/mnt/SPATIAL/vnext'
WS = (0.05, 0.1, 0.2, 0.35, 0.5)
F = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
genes = F['genes'].astype(str); S202, A202, nobs = F['obs'], F['auto'], F['n']
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.startswith('nontarget') for g in genes])
real = ~orm & ~ntc & (nobs > 200)
cp = np.load('/mnt/SPATIAL/step16/cp_profiles.npz', allow_pickle=True)
ai = {g: i for i, g in enumerate(cp['genes'].astype(str))}
keep = np.array([i for i, g in enumerate(genes) if g in ai and real[i]])
gk = genes[keep]; gts = L.all_gts(gk)
B = np.load(f'{VN}/dl_cache2/_basis.npz', allow_pickle=True)


def prp(X):
    return L.blockprep(np.nan_to_num(np.asarray(X, float)) /
                       L.mad_scale(np.nan_to_num(np.asarray(X, float))), 'mag')


def mAP(X):
    Cm = L.cos(prp(X))
    return {gn: float(np.nanmean(L.ap_per_gene(Cm, adj)[1])) for gn, adj in gts.items()}


def orref(X):
    return X - X[orm].mean(0, keepdims=True)


arms = {'raw202': (orref(A202)[keep], orref(S202)[keep])}
V = B['V']                                              # 202 x 20 autonomous-PC basis
arms['pcaV20'] = (orref(A202 @ V)[keep], orref(S202 @ V)[keep])

sig = {}
for a in ('donor', 'agg', 'perm', 'ae'):
    p = f'{VN}/dl2_sig_{a}.npz'
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True); sig[a] = z
        arms[f'{a}{int(z["dim"])}'] = (orref(z['auto'])[keep], orref(z['obs'])[keep])
# hand-built non-linear readouts, scored as arms alongside the learned ones
for fn, key, blocks in (
        ('quad_sig.npz', 'quad', None),
        ('robust_sig.npz', 'robust', None)):
    pth = f'{VN}/{fn}'
    if not os.path.exists(pth):
        continue
    z = np.load(pth, allow_pickle=True)
    npc = int(z['npc']); S_ = orref(z['obs']); A_ = orref(z['auto'])
    if key == 'quad':
        nx = int(z['n_cross'])
        sub = {'q_lin20': np.arange(0, npc),
               'q_sq': np.arange(npc, 2 * npc),
               'q_cross': np.arange(2 * npc, 2 * npc + nx),
               'q_all88': np.arange(0, 3 * npc + nx)}
    else:
        nb = len(z['blocks'])
        names = [str(x) for x in z['blocks']]
        sub = {f'r_{nm}': np.arange(i * npc, (i + 1) * npc) for i, nm in enumerate(names)}
        sub['r_all'] = np.arange(0, nb * npc)
    for nm, ix in sub.items():
        arms[nm] = (A_[keep][:, ix], S_[keep][:, ix])

if sig:
    G = list(sig.values())[0]['gram']
    ev, Vc = np.linalg.eigh(G); ordr = np.argsort(-ev)
    for d in (80,):
        Vd = Vc[:, ordr[:d]]
        arms[f'pca{d}'] = (orref(A202 @ Vd)[keep], orref(S202 @ Vd)[keep])
print(f'{len(gk)} genes (all out-of-fold) | arms: {", ".join(arms)}\n')

RANKS = (5, 10, 20, 40, 80, 160)


def best_rank(S, keepi, realm):
    """mAP after projecting onto the signature's OWN top-k PCs, swept over k.

    PC projection is a fixed linear map applied AFTER aggregation, so it is available to every
    arm equally -- the linear estimator gains +16% from it (0.0338 -> 0.0393 at rank 40).  Scoring
    each arm only at its raw dimension would therefore hand the linear baseline an advantage it
    does not actually have, so every arm is swept and reported at its own best rank."""
    mu = S[realm].mean(0)
    _u, _s, Vt = np.linalg.svd(S[realm] - mu, full_matrices=False)
    out = {}
    for k in RANKS:
        if k > min(S.shape[1], Vt.shape[0]):
            continue
        out[k] = mAP(((S - mu) @ Vt[:k].T)[keepi])['CORUM_filtered']
    return out


print('=== mAP after PC denoising, swept over rank (the "vNext on PCs" benchmark) ===')
print(f'{"repr":<12}{"dim":>5}' + ''.join(f'{k:>9}' for k in RANKS) + f'{"best":>9}')
rank_tbl = {}
for tag, (A, S) in arms.items():
    Sfull = np.zeros((len(genes), S.shape[1]))
    Sfull[keep] = S
    curve = best_rank(Sfull, keep, real)
    bk = max(curve, key=curve.get)
    rank_tbl[tag] = dict(curve=curve, best_rank=int(bk), best=float(curve[bk]))
    print(f'{tag:<12}{S.shape[1]:>5}' +
          ''.join((f'{curve[k]:>9.4f}' if k in curve else f'{"-":>9}') for k in RANKS) +
          f'{curve[bk]:>9.4f}')
bl = rank_tbl['raw202']['best']
print(f'\nlinear PC benchmark to beat: raw202 best = {bl:.4f} at rank {rank_tbl["raw202"]["best_rank"]}')
for tag in arms:
    if tag != 'raw202':
        d = rank_tbl[tag]
        print(f'   {tag:<12} best {d["best"]:.4f} at rank {d["best_rank"]:<4} '
              f'({100*(d["best"]-bl)/bl:+.1f}% vs linear PC benchmark)'
              + ('   <-- BEATS IT' if d['best'] > bl else ''))
print()

rows, summ = [], {}
for tag, (A, S) in arms.items():
    An, Sn = prp(A), prp(S)
    Sp, _r2c, pooled = L.crossfit_resid(Sn, An); Spn = prp(Sp)
    for arm, X in (('A', An), ('S', Sn), ('S_perp', Spn)):
        rows.append((tag, arm, '-', mAP(X)))
    for nm, Bk in (('A+S', Sn), ('A+S_perp', Spn)):
        best = None
        for w in WS:
            m = mAP(L.coembed(An, Bk, w))
            if best is None or m['CORUM_filtered'] > best[1]['CORUM_filtered']:
                best = (w, m)
        rows.append((tag, nm, f'w={best[0]}', best[1]))
    summ[tag] = dict(dim=int(S.shape[1]), auto_explains_spatial_R2=float(pooled))

print(f'{"repr":<12}{"arm":<10}{"w":<8}' + ''.join(f'{k:>17}' for k in gts))
print('-' * 81)
for tag, arm, w, m in rows:
    print(f'{tag:<12}{arm:<10}{w:<8}' + ''.join(f'{m[k]:>17.4f}' for k in gts))

base = [r for r in rows if r[0] == 'raw202' and r[1] == 'S'][0][3]['CORUM_filtered']
print(f'\n=== SPATIAL-ONLY mAP (CORUM_filtered).  raw202 baseline = {base:.4f} ===')
for tag in arms:
    s = [r for r in rows if r[0] == tag and r[1] == 'S'][0][3]['CORUM_filtered']
    sp = [r for r in rows if r[0] == tag and r[1] == 'S_perp'][0][3]['CORUM_filtered']
    print(f'   {tag:<12} S={s:.4f} ({100*(s-base)/base:+6.1f}%)   S_perp={sp:.4f}   '
          f'dim={summ[tag]["dim"]:<4} autonomous explains {100*summ[tag]["auto_explains_spatial_R2"]:.1f}%')

print('\n=== head-to-head, learned vs its matched linear control ===')
pairs = [('donor20', 'pcaV20'), ('agg20', 'pcaV20'), ('perm20', 'pcaV20'), ('ae80', 'pca80')]
for a, b in pairs:
    if a in arms and b in arms:
        sa = [r for r in rows if r[0] == a and r[1] == 'S'][0][3]['CORUM_filtered']
        sb = [r for r in rows if r[0] == b and r[1] == 'S'][0][3]['CORUM_filtered']
        print(f'   {a:<9} {sa:.4f}  vs  {b:<8} {sb:.4f}   delta {sa-sb:+.4f} ({100*(sa-sb)/sb:+.1f}%)')
if 'perm20' in arms:
    for a in ('donor20', 'agg20'):
        if a in arms:
            sa = [r for r in rows if r[0] == a and r[1] == 'S'][0][3]['CORUM_filtered']
            sp = [r for r in rows if r[0] == 'perm20' and r[1] == 'S'][0][3]['CORUM_filtered']
            print(f'   {a:<9} {sa:.4f}  vs  perm20   {sp:.4f}   delta {sa-sp:+.4f}  '
                  f'<- supervision effect')

print('\n=== does spatial add to autonomous? ===')
for tag in arms:
    a = [x for x in rows if x[0] == tag and x[1] == 'A'][0][3]['CORUM_filtered']
    s = [x for x in rows if x[0] == tag and x[1] == 'A+S'][0][3]['CORUM_filtered']
    print(f'   {tag:<12} A={a:.4f}  A+S={s:.4f} ({100*(s-a)/a:+.1f}%)')
json.dump({'rows': [[t, a, w, m] for t, a, w, m in rows], 'summary': summ,
           'rank_sweep': rank_tbl},
          open(f'{VN}/dl_grid2.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/dl_grid2.json')
