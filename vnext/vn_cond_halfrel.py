"""vNext -- HONEST split-half reliability: train on disjoint plate halves.

The reliability numbers in vn_cond_fair.py compared unlike things, and the comparison decided
which estimator we preferred, so it has to be redone.

d_self/d_nbr are finite-difference counterfactuals read off the FITTED MODEL's embedding tables
(vn_cond_sweep.py:170-172), not estimates from held-out cells. Under leave-one-plate-out, every
fold's model trains on 7 of 8 plates, so the fold-0-3 mean and the fold-4-7 mean come from models
that shared the overwhelming majority of their training data. Their agreement is largely
training-set overlap. PCA's contrast, by contrast, is computed from the HELD-OUT plate's cells
only, so its fold halves really are independent. Comparing the two answered "which estimator
reuses more training data", not "which estimator is more reliable".

Here both estimators are given the same, genuinely disjoint design: everything in half A is
computed from plates 0-3 alone and everything in half B from plates 4-7 alone, so no cell and no
gradient is shared. Both halves are scored in ONE shared basis -- vn_cond_fair used a different
per-fold PCA basis for each fold, which mixes coordinate systems and deflates every correlation.
The shared basis is built from a plate-balanced subsample and is never selected on the contrast.

usage: vn_cond_halfrel.py [npc]
"""
import os, sys, glob, re, json, time
import numpy as np

VN = os.environ.get('VNROOT', '/mnt/SPATIAL/vnext')
CACHE = os.environ.get('CACHE', f'{VN}/cond_cache_mknn4')
HALFOUT = os.environ.get('HALFOUT', f'{VN}/cond_out_half')
LOOOUT = {a: f'{VN}/{d}/{a}_*.npz' for a, d in
          zip(('M1d', 'M1n'), os.environ.get('LOODIRS', 'cond_out_m1d,cond_out_gpu').split(','))}
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
# Screen-agnostic: Funk is 8 plates split 4/4, PERISCOPE 9 plates split 5/4. Both halves must be
# the SAME plates the disjoint-half fits were trained on, or the DL and PCA arms stop matching.
HALVES = [[int(x) for x in g.split(',')] for g in
          os.environ.get('HALVES', '0,1,2,3;4,5,6,7').split(';')]
WGLOB = os.environ.get('WGLOB', '2020*.npz')
t0 = time.time()

if os.path.exists(f'{VN}/fullfeat.npz') and not os.environ.get('GENESRC'):
    genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
else:
    genes = np.load(os.environ.get('GENESRC', f'{CACHE}/_meta.npz'),
                    allow_pickle=True)['genes'].astype(str)
NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')

Xs, OW, PL, TI, EG, AL = [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/{WGLOB}')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    k = ~z['esame']                                  # clone exclusion is load-bearing; keep it
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
tile = np.concatenate(TI).astype(np.int64)
ego = np.concatenate(EG); alt = np.concatenate(AL)
N, NF = X.shape
print(f'{N:,} cells | {len(ego):,} edges | {NF} feats [{time.time()-t0:.0f}s]', flush=True)

# one shared basis, plate-balanced, never selected on the contrast
rs = np.random.default_rng(11)
NPLATE = sorted(set(plate.tolist()))
sub = np.concatenate([rs.choice(np.where(plate == p)[0],
                                min(125_000, int((plate == p).sum())), replace=False)
                      for p in NPLATE])
A = X[sub].astype(np.float64); mu = A.mean(0)
V = np.linalg.svd(A - mu, full_matrices=False)[2][:NPC].T
print(f'shared {NPC}-PC basis from {len(sub):,} plate-balanced cells [{time.time()-t0:.0f}s]',
      flush=True)


def pca_contrasts(sel):
    """PCA self/sender computed from ONE plate half's cells only."""
    P = np.empty((len(sel), NPC))
    for a in range(0, len(sel), 2_000_000):
        P[a:a + 2_000_000] = (X[sel[a:a + 2_000_000]].astype(np.float64) - mu) @ V
    ow, tl = own[sel], tile[sel]
    nt = int(tl.max()) + 1; ct = np.maximum(np.bincount(tl, minlength=nt), 1)
    P -= (np.stack([np.bincount(tl, weights=P[:, c], minlength=nt)
                    for c in range(NPC)], 1) / ct[:, None])[tl]
    cnt = np.maximum(np.bincount(ow, minlength=NG), 1)
    S = np.stack([np.bincount(ow, weights=P[:, c], minlength=NG)
                  for c in range(NPC)], 1) / cnt[:, None]
    pos = np.full(N, -1, np.int64); pos[sel] = np.arange(len(sel))
    kk = (pos[ego] >= 0) & (pos[alt] >= 0)
    e, a2 = pos[ego[kk]], pos[alt[kk]]; dg = ow[a2]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[e, c], minlength=NG)
                  for c in range(NPC)], 1) / dc[:, None]
    return {'d_self': S - S[orm].mean(0), 'd_nbr': B - B[orm].mean(0)}, np.bincount(ow, minlength=NG)


ACC = {'pca': {}}
NNh = []
for hi, H in enumerate(HALVES):
    sel = np.where(np.isin(plate, H))[0]
    c, nn_ = pca_contrasts(sel); NNh.append(nn_)
    for k in c:
        ACC['pca'].setdefault(k, []).append(c[k])
    print(f'  pca half {hi} ({len(sel):,} cells) [{time.time()-t0:.0f}s]', flush=True)
NN = np.minimum(*NNh)
m = (~orm) & (~ntc) & (NN > 0)
print(f'{int(m.sum()):,} genes present in BOTH halves\n', flush=True)

for a in ('M1d', 'M1n'):
    fs = {}
    for f in sorted(glob.glob(f'{HALFOUT}/{a}_*.npz')):
        z = np.load(f, allow_pickle=True)
        if int(z.get('perm', 0)) == 0:
            fs[int(z['fold'])] = z
    if len(fs) < 2:
        print(f'  {a}: only {len(fs)} disjoint-half fits -- skipping'); continue
    ACC[a] = {k: [np.asarray(fs[i][k][:NG], np.float64) @ V for i in (0, 1)]
              for k in ('d_self', 'd_nbr')}
    for k in ACC[a]:
        ACC[a][k] = [v - v[orm].mean(0) for v in ACC[a][k]]
    print(f'  {a}: disjoint-half fits loaded, R2 {[float(fs[i]["R2"]) for i in (0,1)]}', flush=True)


def rr(A_, B_, sel):
    x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


print(f'\n{"="*84}\nHONEST RELIABILITY -- disjoint plate halves, one shared {NPC}-PC basis')
print(f'{"contrast":10s}{"estimator":11s}{"r(all)":>11}{"r(top decile)":>16}')
print('-' * 48)
OUT = {}
for k in ('d_self', 'd_nbr'):
    for est in ('pca', 'M1d', 'M1n'):
        if est not in ACC or k not in ACC[est]:
            continue
        A_, B_ = ACC[est][k]
        mag = np.linalg.norm((A_ + B_) / 2, axis=1)
        strong = m & (mag >= np.quantile(mag[m], .9))
        r_all, r_st = rr(A_, B_, m), rr(A_, B_, strong)
        OUT[f'{k}|{est}'] = dict(all=r_all, strong=r_st)
        print(f'{k if est == "pca" else "":10s}{est:11s}{r_all:>11.4f}{r_st:>16.4f}')
    print()

# how much did the leave-one-out design inflate the DL numbers?
print(f'{"="*84}\nINFLATION from the confounded design (same fits, same basis)')
print(f'{"contrast":10s}{"arch":6s}{"LOO fold-halves":>18}{"disjoint halves":>18}{"inflation":>12}')
print('-' * 66)
for k in ('d_self', 'd_nbr'):
    for a in ('M1d', 'M1n'):
        fs = {}
        for f in sorted(glob.glob(LOOOUT[a])):
            z = np.load(f, allow_pickle=True)
            if 'd_self' in z and int(z.get('perm', 0)) == 0 and int(z.get('rank', 0)) == 0 \
               and str(z.get('edge', 'exclude')) == 'exclude':
                fs[int(z['fold'])] = np.asarray(z[k][:NG], np.float64) @ V
        if len(fs) < 4 or f'{k}|{a}' not in OUT:
            continue
        FO = sorted(fs); h = len(FO) // 2
        A_ = np.mean([fs[i] for i in FO[:h]], 0); B_ = np.mean([fs[i] for i in FO[h:]], 0)
        A_ -= A_[orm].mean(0); B_ -= B_[orm].mean(0)
        loo = rr(A_, B_, m); dis = OUT[f'{k}|{a}']['all']
        print(f'{k if a == "M1d" else "":10s}{a:6s}{loo:>18.4f}{dis:>18.4f}{loo - dis:>+12.4f}')
    print()

json.dump(OUT, open(f'{VN}/cond_halfrel.json', 'w'), indent=1, default=float)
np.savez(f'{VN}/cond_halfrel.npz', genes=genes, orm=orm, m=m,
         **{f'{est}_{k}_{i}': ACC[est][k][i].astype(np.float32)
            for est in ACC for k in ACC[est] for i in (0, 1)})
print(f'wrote {VN}/cond_halfrel.json/.npz [{time.time()-t0:.0f}s]')
