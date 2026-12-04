"""vNext -- neighbour effects measured ONLY on control-guide recipients.

Perturb-FISH (Cell 2025) identifies intercellular effects by restricting the analysis to cells that
received a control guide and asking what their perturbed neighbours do to them.  That is a cleaner
identification than ours: if the recipient is always a control cell, its own genotype cannot
correlate with the donor's, so the clonal confound this project spends most of its machinery
correcting simply does not arise.

This runs that design on our data as a no-correction check. Recipients are restricted to the 28
olfactory-receptor cutting controls plus the non-targeting guide; donors are any other gene. The
cost is power: control guides carry ~2.9% of contact edges, so the median gene drops from ~4,345
supporting edges to ~125, a 35x loss in n and ~5.9x in standard error. Per-gene calls are therefore
not expected to survive; the test is at SET level, on the two arms established in the full
analysis (proteasome -> neighbour actin/tubulin, ribosome -> neighbour DNA content).

Signatures are accumulated separately for the two plate groups so the effect can be checked for
consistency across independent batches rather than only against a permutation null.

usage: vn_ctrl_recipient.py
"""
import glob, re, json, sys
import numpy as np

VN = '/mnt/SPATIAL/vnext'
GROUP = np.array([0, 0, 0, 0, 1, 1, 1, 1])
B = np.load(f'{VN}/dl_cache2/_basis.npz', allow_pickle=True)
genes = B['genes'].astype(str); FE = [str(x) for x in B['feats']]
NG, NF = len(genes), len(FE)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.array([g.lower().startswith('nontarget') for g in genes])
ctrl = orm | ntc
print(f'{int(ctrl.sum())} control guides as recipients | {NF} features', flush=True)

S = [np.zeros((NG, NF)) for _ in range(2)]
W = [np.zeros(NG) for _ in range(2)]
for f in sorted(glob.glob(f'{VN}/full_cache/*.npz')):
    z = np.load(f)
    grp = int(GROUP[int(z['plate'])])
    X = z['X'].astype(np.float32)
    own = z['own_gene'].astype(np.int64); diff = z['diff']
    e = z['ego'].astype(np.int64)[diff]; a = z['alt'].astype(np.int64)[diff]
    k = ctrl[own[e]]                        # recipient is a control-guide cell
    if not k.any():
        del z; continue
    e, dg = e[k], own[a][k]
    R = X[e].astype(np.float64)
    for c in range(NF):
        S[grp][:, c] += np.bincount(dg, weights=R[:, c], minlength=NG)
    W[grp] += np.bincount(dg, minlength=NG)
    del z, X, R
S0 = S[0] / np.maximum(W[0], 1)[:, None]
S1 = S[1] / np.maximum(W[1], 1)[:, None]
# reference to OR-donor edges, as everywhere else in the project
S0 -= S0[orm].mean(0, keepdims=True); S1 -= S1[orm].mean(0, keepdims=True)
n0, n1 = W[0], W[1]
M = (S0 * n0[:, None] + S1 * n1[:, None]) / np.maximum(n0 + n1, 1)[:, None]
np.savez(f'{VN}/ctrl_recipient.npz', genes=genes, feats=np.array(FE),
         S0=S0, S1=S1, n0=n0, n1=n1, M=M)
print(f'edges kept: group0 {int(n0.sum()):,}  group1 {int(n1.sum()):,}', flush=True)

# ---- set-level tests on the arms established in the full analysis ----
MOD = {'proteasome': r'^PSM[ABCD]\d+$|^POMP$',
       'ribosome':   r'^RP[LS]\d+[AX]?$'}
CH = {'phalloidin': [i for i, f in enumerate(FE) if 'phalloidin' in f],
      'tubulin':    [i for i, f in enumerate(FE) if 'tubulin' in f],
      'dapi_int':   [i for i, f in enumerate(FE) if 'dapi' in f and f.endswith('_int')],
      'dapi_all':   [i for i, f in enumerate(FE) if 'dapi' in f]}
real = ~ctrl & (n0 + n1 >= 40)
rng = np.random.default_rng(20260915)
out = {}
print(f'\n{"set":<11}{"channel":<11}{"n_gene":>7}{"effect":>10}{"z":>8}{"p":>10}'
      f'{"grp0":>9}{"grp1":>9}')
print('-' * 76)
for mn, pat in MOD.items():
    mem = np.array([bool(re.match(pat, g)) for g in genes]) & real
    for cn, cols in CH.items():
        if not cols:
            continue
        v = np.abs(M[:, cols]).mean(1)                      # magnitude across that channel
        obs = float(v[mem].mean())
        pool = np.where(real & ~mem)[0]
        null = np.array([v[rng.choice(pool, int(mem.sum()), replace=False)].mean()
                         for _ in range(4000)])
        zz = (obs - null.mean()) / max(null.std(), 1e-12)
        p = float((null >= obs).mean())
        g0 = float(np.abs(S0[:, cols]).mean(1)[mem].mean())
        g1 = float(np.abs(S1[:, cols]).mean(1)[mem].mean())
        out[f'{mn}|{cn}'] = dict(n=int(mem.sum()), obs=obs, z=float(zz), p=p, g0=g0, g1=g1)
        print(f'{mn:<11}{cn:<11}{int(mem.sum()):>7}{obs:>10.4f}{zz:>8.2f}{p:>10.4f}'
              f'{g0:>9.4f}{g1:>9.4f}')
json.dump(out, open(f'{VN}/ctrl_recipient.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/ctrl_recipient.npz and .json')
