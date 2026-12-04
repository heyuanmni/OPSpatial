"""vNext -- the paired, gene-clustered ddR2 primary, with a pre-registered equivalence test.

Why paired. An unpaired between-arm difference has SE ~4.2e-5 on this data, so the MDE at 80%
power is ~1.2e-4 -- 63% of the entire 1.9e-4 sender effect -- and with 2 cross-fit directions
there is df=1 and no usable variance estimate at all. Pairing at GENE level on identical held-out
cells cancels the shared target noise that dominates that floor and converts n=2 into n~2,500
paired units.

    ddR2(A,B) = sum_g [ SSE_A(g) - SSE_B(g) ] / sum_g SST(g)

bootstrapped over GENES (the cluster), not cells. Negative favours A.

Equivalence. The likely outcome is a tie -- four independent measurements in this repo bound the
true between-arm differences at ~1e-5-3e-5, and Ahlmann-Eltze et al. (Nat Methods 2025) found no
deep model beats simple linear baselines for perturbation prediction. So a TOST margin is declared
in advance: |ddR2| < MARGIN means EQUIVALENT, which is an informative result rather than a null.

usage: vn_cond_eval.py [margin] [nboot]
"""
import os, sys, glob, json, re, itertools
import numpy as np

VN = '/mnt/SPATIAL/vnext'; OUT = f'{VN}/cond_out'
MARGIN = float(sys.argv[1]) if len(sys.argv) > 1 else 3e-5
NBOOT = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(genes, 'nontarget')

cfg = {}
for f in sorted(glob.glob(f'{OUT}/*.npz')):
    z = np.load(f, allow_pickle=True)
    key = (str(z['arch']), str(z['edge']), str(z['agg']), int(z['rank']))
    cfg.setdefault(key, {})[int(z['fold'])] = (z['sse'], z['sst'], z['cnt'])
if not cfg:
    print('no results yet'); sys.exit(0)
folds = sorted(set(itertools.chain.from_iterable(v.keys() for v in cfg.values())))
common = [k for k, v in cfg.items() if set(v) == set(folds)]
print(f'{len(cfg)} configs, {len(common)} complete across folds {folds}\n')

POOL = {}
for k in common:
    S = sum(cfg[k][f][0] for f in folds); T = sum(cfg[k][f][1] for f in folds)
    C = sum(cfg[k][f][2] for f in folds)
    POOL[k] = (S, T, C)
_, T0, C0 = POOL[common[0]]
ok = (~orm) & (~ntc) & (C0 > 0) & (T0 > 0)
print(f'{ok.sum()} genes with held-out cells (OR and NTC excluded from the scored set)\n')

print(f'{"config":34s}{"R2":>11}{"params":>11}')
print('-' * 56)
for k in sorted(common):
    S, T, _ = POOL[k]
    print(f'{"/".join(map(str,k)):34s}{1-S[ok].sum()/T[ok].sum():>11.6f}'
          f'{"":>11}')

rng = np.random.default_rng(20260915)
gi = np.where(ok)[0]
BOOT = rng.integers(0, len(gi), size=(NBOOT, len(gi)))     # one gene resample, shared by all pairs


def ddr2(A, B):
    SA, T, _ = POOL[A]; SB, _, _ = POOL[B]
    d = (SA - SB)[gi]; t = T[gi]
    pt = d.sum() / t.sum()
    bs = np.array([d[b].sum() / t[b].sum() for b in BOOT])
    return pt, bs


print(f'\nPAIRED ddR2  (negative favours A)   margin +/-{MARGIN:.1e}, {NBOOT} gene-clustered boots')
print(f'{"A  vs  B":46s}{"ddR2":>11}{"95% CI":>22}{"verdict":>14}')
print('-' * 93)
rows = []
for A, B in itertools.combinations(sorted(common), 2):
    pt, bs = ddr2(A, B)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    if hi < -MARGIN: v = 'A better'
    elif lo > MARGIN: v = 'B better'
    elif lo > -MARGIN and hi < MARGIN: v = 'EQUIVALENT'
    else: v = 'inconclusive'
    nm = f'{"/".join(map(str,A))}  vs  {"/".join(map(str,B))}'
    print(f'{nm:46s}{pt:>+11.2e}{f"[{lo:+.2e},{hi:+.2e}]":>22}{v:>14}')
    rows.append(dict(A=list(A), B=list(B), ddr2=float(pt), lo=float(lo), hi=float(hi), verdict=v))
json.dump(dict(margin=MARGIN, nboot=NBOOT, n_genes=int(ok.sum()), rows=rows,
               R2={"/".join(map(str,k)): float(1-POOL[k][0][ok].sum()/POOL[k][1][ok].sum())
                   for k in common}),
          open(f'{VN}/cond_eval.json', 'w'), indent=1)
print(f'\nwrote {VN}/cond_eval.json')
