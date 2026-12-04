"""vNext -- subunits that go with their complex on one contrast but not the other.

For each subunit of each CORUM complex, how well does it match its OWN complex's consensus
direction, separately in the autonomous and the neighbour contrast?

    coh(i, C) = cos( d_i , mean of d over C \\ {i} )        leave-one-out, so a member cannot
                                                            define the consensus it is scored on

Scored in the 192-d contrast space, not the 2-D embedding, which discards most of the geometry.

THE NULL MATTERS AND IS NOT ZERO. Both contrast spaces are roughly 3-dimensional with one dominant
shared direction, so a random gene already has a large cosine to any consensus -- the same trap
that made an earlier alignment analysis call almost everything. Each cosine is therefore z-scored
against MAGNITUDE-MATCHED genes scored on that same consensus:

    dz(i, C) = z_self(i, C) - z_nbr(i, C)

dz > 0: the subunit tracks its complex autonomously but diverges from it in what it does to
neighbours. dz < 0: the reverse -- a shared neighbour effect without a shared cell-autonomous one,
which is the more surprising direction and the one worth checking hardest.

Only genes with measurable signal in BOTH contrasts are used, so a divergence cannot be one
contrast simply being noise.

usage: vn_cond_divergent.py [snrmin]
"""
import os, sys, time, collections, json
import numpy as np
import pandas as pd
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
SNRMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
NMIN, NDEC = 4, 10
t0 = time.time()

CX = collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',
          encoding='utf-8', errors='replace') as fh:
    h = fh.readline().rstrip('\n').split('\t')
    ci = [i for i, x in enumerate(h) if 'Gene name' in x][0]
    ni = [i for i, x in enumerate(h) if x.lower().startswith('complexname')][0]
    for ln in fh:
        f = ln.rstrip('\n').split('\t')
        if len(f) > max(ci, ni):
            for x in f[ci].replace(' ', '').split(';'):
                if x: CX[f[ni]].add(x)

C = {}
for WHICH in ('d_self', 'd_nbr'):
    z = np.load(f'{VN}/cond_interpret_M1n_{WHICH}.npz', allow_pickle=True)
    g = z['genes'].astype(str); S = z['signal'].astype(np.float64)
    N = z['noise'].astype(np.float64); m = z['m']
    snr = (S ** 2).sum(1) / np.maximum((N ** 2).sum(1), 1e-12)
    keep = m & (snr >= SNRMIN)
    C[WHICH] = dict(genes=g, sig=S, keep=keep)
both = C['d_self']['keep'] & C['d_nbr']['keep']
gl = C['d_self']['genes']
idx = np.where(both)[0]
gs = gl[idx]; gi = {x: i for i, x in enumerate(gs)}
A = C['d_self']['sig'][idx]; B = C['d_nbr']['sig'][idx]
nA = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
nB = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-12)
magA = np.linalg.norm(A, axis=1); magB = np.linalg.norm(B, axis=1)
decA = np.digitize(magA, np.quantile(magA, np.linspace(.1, .9, NDEC - 1)))
decB = np.digitize(magB, np.quantile(magB, np.linspace(.1, .9, NDEC - 1)))
n = len(gs)
print(f'{n:,} genes measurable in BOTH contrasts at SNR>={SNRMIN} [{time.time()-t0:.0f}s]',
      flush=True)


def zcos(U, dec, members, i):
    """LOO cosine of member i to its complex consensus, z-scored vs magnitude-matched genes"""
    rest = [j for j in members if j != i]
    cons = U[rest].mean(0)
    cn = np.linalg.norm(cons)
    if cn < 1e-12: return np.nan
    cons = cons / cn
    obs = float(U[i] @ cons)
    pool = np.where((dec == dec[i]))[0]
    pool = pool[~np.isin(pool, members)]
    if len(pool) < 30: return np.nan
    null = U[pool] @ cons
    return (obs - null.mean()) / max(null.std(), 1e-12)


rows = []
for cname, mem in CX.items():
    mm = [gi[x] for x in mem if x in gi]
    if len(mm) < NMIN: continue
    for i in mm:
        za = zcos(nA, decA, mm, i); zb = zcos(nB, decB, mm, i)
        if np.isnan(za) or np.isnan(zb): continue
        rows.append(dict(gene=gs[i], complex=cname, n=len(mm), z_self=za, z_nbr=zb, dz=za - zb))
D = pd.DataFrame(rows)
print(f'{len(D):,} (subunit, complex) pairs from {D["complex"].nunique()} complexes', flush=True)

print(f'\n{"="*96}\nIS DIVERGENCE MORE THAN NOISE?')
print(f'  corr(z_self, z_nbr) across all pairs   : {stats.pearsonr(D.z_self, D.z_nbr)[0]:+.3f}')
print(f'  mean z_self {D.z_self.mean():+.2f}   mean z_nbr {D.z_nbr.mean():+.2f}'
      f'   (0 = no better than a magnitude-matched gene)')
print(f'  sd of dz {D.dz.std():.2f}')
# a gene can appear in several complexes; collapse to the gene level for the headline
G = D.groupby('gene').agg(dz=('dz', 'mean'), z_self=('z_self', 'mean'),
                          z_nbr=('z_nbr', 'mean'), k=('complex', 'nunique')).reset_index()
print(f'  {len(G):,} distinct genes')

print(f'\n{"="*96}\nTRACKS ITS COMPLEX AUTONOMOUSLY, DIVERGES IN ITS NEIGHBOUR EFFECT  (dz > 0)')
print(f'{"gene":11s}{"complex":46s}{"n":>4}{"z self":>9}{"z nbr":>9}{"dz":>8}')
print('-' * 96)
for _, r in D.sort_values('dz', ascending=False).head(14).iterrows():
    print(f'{r.gene:11s}{r.complex[:44]:46s}{int(r.n):>4}{r.z_self:>9.2f}{r.z_nbr:>9.2f}{r.dz:>8.2f}')

print(f'\n{"="*96}\nSHARES ITS COMPLEX\'S NEIGHBOUR EFFECT WITHOUT THE AUTONOMOUS ONE  (dz < 0)')
print(f'{"gene":11s}{"complex":46s}{"n":>4}{"z self":>9}{"z nbr":>9}{"dz":>8}')
print('-' * 96)
for _, r in D.sort_values('dz').head(14).iterrows():
    print(f'{r.gene:11s}{r.complex[:44]:46s}{int(r.n):>4}{r.z_self:>9.2f}{r.z_nbr:>9.2f}{r.dz:>8.2f}')

print(f'\n{"="*96}\nCOMPLEXES WHOSE SUBUNITS DISAGREE MOST BETWEEN THE TWO CONTRASTS')
agg = D.groupby('complex').agg(n=('gene', 'size'), spread=('dz', 'std'),
                               mean_self=('z_self', 'mean'), mean_nbr=('z_nbr', 'mean'))
agg = agg[agg.n >= 5].sort_values('spread', ascending=False)
print(f'{"complex":52s}{"n":>4}{"sd(dz)":>9}{"mean z self":>13}{"mean z nbr":>12}')
print('-' * 92)
for cname, r in agg.head(10).iterrows():
    print(f'{cname[:50]:52s}{int(r.n):>4}{r.spread:>9.2f}{r.mean_self:>13.2f}{r.mean_nbr:>12.2f}')
D.to_csv(f'{VN}/cond_divergent_subunits.csv', index=False)
print(f'\nwrote {VN}/cond_divergent_subunits.csv [{time.time()-t0:.0f}s]')
