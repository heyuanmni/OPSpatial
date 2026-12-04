"""vNext -- separate SGD noise from estimation noise in the disjoint-half reliability.

The disjoint-half comparison still tilts against the networks. PCA is deterministic: refit it on
the same cells and you get the same answer. A network refit on the same cells with a different SGD
trajectory does not, so its half-A-vs-half-B correlation is degraded by optimisation noise that
PCA simply does not have. Until that is divided out, "PCA is more reliable" may partly mean
"PCA has no random seed".

Decomposition. Write each estimate as T + D_half + S_seed, independent:

    corr(A_seed1, A_seed2) = (varT + varD) / total      -- same cells, different SGD
    corr(A_seed1, B_seed1) = varT / total               -- different cells, same SGD  [observed]
    ratio                  = varT / (varT + varD)       -- reliability with SGD removed

The ratio is the number to compare against PCA, because it is what the network would achieve if
its optimiser were deterministic. If the ratio barely moves, SGD noise was not the story and
PCA's advantage on Funk is real.

usage: vn_cond_seedrel.py [npc]
"""
import os, sys, glob, re, json, time
import numpy as np

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
S1, S2 = f'{VN}/cond_out_half', f'{VN}/cond_out_half_s2'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')

Xs, OW, PL = [], [], []
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); PL.append(np.full(n, int(z['plate']), np.int8)); del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
# identical basis to vn_cond_halfrel.py (same rng seed, same per-plate count) so numbers line up
rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False)
                      for p in sorted(set(plate.tolist()))])
A = X[sub].astype(np.float64); mu = A.mean(0)
V = np.linalg.svd(A - mu, full_matrices=False)[2][:NPC].T
del A, X
NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
print(f'basis + {int(m.sum()):,} genes [{time.time()-t0:.0f}s]', flush=True)


def load(d, arch, fold, k):
    f = glob.glob(f'{d}/{arch}_*_f{fold}.npz')
    if not f:
        return None
    z = np.load(f[0], allow_pickle=True)
    C = np.asarray(z[k][:NG], np.float64) @ V
    return C - C[orm].mean(0)


def rr(A_, B_, sel=None):
    sel = m if sel is None else sel
    x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


PCAREL = {'d_self': 0.9443, 'd_nbr': 0.3688}    # from vn_cond_halfrel.py, same basis, same halves
print(f'\n{"="*96}\nSGD NOISE vs ESTIMATION NOISE  (Funk, disjoint halves, shared {NPC}-PC basis)')
print(f'{"contrast":10s}{"arch":6s}{"seed-only A":>13}{"seed-only B":>13}'
      f'{"observed":>11}{"SGD-corrected":>16}{"PCA":>9}')
print('-' * 78)
OUT = {}
for k in ('d_self', 'd_nbr'):
    for a in ('M1d', 'M1n'):
        A1, A2 = load(S1, a, 0, k), load(S2, a, 0, k)
        B1, B2 = load(S1, a, 1, k), load(S2, a, 1, k)
        if any(v is None for v in (A1, A2, B1, B2)):
            print(f'{k:10s}{a:6s}  missing fits'); continue
        sA, sB = rr(A1, A2), rr(B1, B2)
        obs = rr(A1, B1)
        corr = obs / np.sqrt(max(sA, 1e-9) * max(sB, 1e-9))
        OUT[f'{k}|{a}'] = dict(seed_A=sA, seed_B=sB, observed=obs, sgd_corrected=float(corr),
                               pca=PCAREL[k])
        print(f'{k if a == "M1d" else "":10s}{a:6s}{sA:>13.4f}{sB:>13.4f}'
              f'{obs:>11.4f}{corr:>16.4f}{PCAREL[k]:>9.4f}')
    print()
json.dump(OUT, open(f'{VN}/cond_seedrel.json', 'w'), indent=1, default=float)
print(f'wrote {VN}/cond_seedrel.json [{time.time()-t0:.0f}s]')
