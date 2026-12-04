"""vNext -- one panel per CORUM complex on the alpha=0.25 PHATE map, annotated by Funk cluster.

Two independent groupings are laid over the same embedding:

  CORUM complex   physical protein complexes -- the structure the map should recover if the
                  contrast direction is biologically meaningful.
  Funk cluster    the 222 interphase clusters from Funk et al.'s own phenotypic clustering of
                  this screen, parsed from their published table. An entirely separate partition
                  of the same genes, derived from the cell-autonomous profile rather than from our
                  conditional contrast.

A complex whose members sit together in OUR map AND fall in one Funk cluster is corroborated from
two directions. One that is tight here but scattered across Funk clusters is something our
encoding sees and theirs does not -- the interesting case, and the one worth checking before
believing.

44 of Funk's 5,322 rows are dropped: their uniprot_function free-text field contains unescaped
commas that shift the columns, so those rows' cluster ids are unreliable.

usage: vn_cond_complexmap.py [contrast] [alpha] [npanel]
"""
import os, sys, time, collections
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import phate

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
WHICH = sys.argv[1] if len(sys.argv) > 1 else 'd_self'
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
NPANEL = int(sys.argv[3]) if len(sys.argv) > 3 else 24
SNRMIN, NPERM = 2.0, 400
t0 = time.time()

FK = pd.read_csv('/mnt/CZB_OPS/target_gene_selection/Funk_PhateMapping/Funk_Cheeseman_Phate_Data.csv',
                 low_memory=False)
FK.columns = [c.strip().lstrip('﻿') for c in FK.columns]
cl = pd.to_numeric(FK['interphase_cluster'], errors='coerce')
good = cl.notna() & (cl == cl.round())
FUNK = dict(zip(FK['gene_symbol'].astype(str)[good], cl[good].astype(int)))
print(f'Funk clusters: {len(FUNK):,} genes, {len(set(FUNK.values()))} clusters '
      f'({(~good).sum()} rows dropped)', flush=True)

CX = collections.defaultdict(set)
with open('/mnt/CZB_OPS/target_gene_selection/CORUM/CorumhumanComplexes.txt',
          encoding='utf-8', errors='replace') as fh:
    hdr = fh.readline().rstrip('\n').split('\t')
    ci = [i for i, h in enumerate(hdr) if 'Gene name' in h][0]
    ni = [i for i, h in enumerate(hdr) if h.lower().startswith('complexname')][0]
    for ln in fh:
        f = ln.rstrip('\n').split('\t')
        if len(f) > max(ci, ni):
            for g in f[ci].replace(' ', '').split(';'):
                if g: CX[f[ni]].add(g)

z = np.load(f'{VN}/cond_interpret_M1n_{WHICH}.npz', allow_pickle=True)
genes = z['genes'].astype(str); SIG = z['signal'].astype(np.float64)
NOI = z['noise'].astype(np.float64); m = z['m']
snr = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
idx = np.where(m & (snr >= SNRMIN))[0]
g = genes[idx]; X = SIG[idx]; n = len(idx)
mag = np.linalg.norm(X, axis=1); rel = mag / np.median(mag)
V = (X / np.maximum(mag[:, None], 1e-12)) * (rel[:, None] ** ALPHA)
Y = phate.PHATE(n_components=2, knn=8, decay=20, n_jobs=8, random_state=0,
                verbose=0).fit_transform(V)
gi = {x: i for i, x in enumerate(g)}
print(f'{WHICH}: {n:,} genes, PHATE alpha={ALPHA} [{time.time()-t0:.0f}s]', flush=True)

D = squareform(pdist(Y)); rng = np.random.default_rng(1)
rows = []
for cname, mem in CX.items():
    mm = [gi[x] for x in mem if x in gi]
    if len(mm) < 4: continue
    obs = D[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
    null = np.array([D[np.ix_(q, q)][np.triu_indices(len(mm), 1)].mean()
                     for q in (rng.choice(n, len(mm), replace=False) for _ in range(NPERM))])
    rows.append((cname, mm, (1 + (null <= obs).sum()) / (NPERM + 1), obs / null.mean()))
rows.sort(key=lambda r: (r[2], r[3]))
print(f'{len(rows)} complexes with >=4 members; drawing the {NPANEL} tightest', flush=True)

NC = 6; NR = int(np.ceil(NPANEL / NC))
PAL = ['#D94F3D', '#2F6FD0', '#3FA06B', '#E8A33D', '#8B6BB7', '#1FA8A0', '#C2558E', '#7A8B52']
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#CBD2DA', 'axes.linewidth': .7})
fig, AX = plt.subplots(NR, NC, figsize=(2.72 * NC, 3.12 * NR))
AX = np.atleast_2d(AX)
for p in range(NR * NC):
    ax = AX[p // NC, p % NC]
    ax.set_xticks([]); ax.set_yticks([])
    if p >= min(NPANEL, len(rows)):
        ax.axis('off'); continue
    cname, mm, pv, ratio = rows[p]
    ax.scatter(Y[:, 0], Y[:, 1], s=1.6, c='#DFE4EA', linewidths=0, rasterized=True)
    fk = [FUNK.get(g[i]) for i in mm]
    order = [c for c, _ in collections.Counter([f for f in fk if f is not None]).most_common()]
    cmap = {c: PAL[k % len(PAL)] for k, c in enumerate(order)}
    for i, f in zip(mm, fk):
        ax.scatter(Y[i, 0], Y[i, 1], s=52, c=cmap.get(f, '#5A6B80'),
                   edgecolors='#10203A', linewidths=.7, zorder=3)
    short = cname if len(cname) <= 30 else cname[:28] + '…'
    ax.set_title(short, fontsize=10.5, fontweight='bold', color='#10203A', pad=4)
    cnt = collections.Counter([f for f in fk if f is not None])
    top = '  '.join(f'{c}({k})' for c, k in cnt.most_common(3))
    spread = f'{len(cnt)} Funk cluster' + ('s' if len(cnt) != 1 else '')
    ax.text(.5, -.025, f'n={len(mm)}  p={pv:.3f}  {ratio:.2f}×\n{spread}: {top}',
            transform=ax.transAxes, ha='center', va='top', fontsize=8.6, color='#5A6B80')
fig.suptitle(f'CORUM complexes on the {"autonomous" if WHICH == "d_self" else "neighbour"} '
             f'contrast map  (PHATE, $\\alpha$ = {ALPHA})\n'
             f'point colour = Funk et al. interphase cluster, ranked within each complex',
             fontsize=15, fontweight='bold', color='#10203A', y=.995)
plt.tight_layout(rect=[0, 0, 1, .93])
out = f'{FIG}/complexmap_{WHICH}_a{ALPHA:g}.png'
plt.savefig(out, dpi=165)
print(f'wrote {out} [{time.time()-t0:.0f}s]')
# how often does a tight complex sit in ONE Funk cluster?
one = sum(1 for c, mm, pv, _ in rows if pv <= .05 and
          len(set(FUNK.get(g[i]) for i in mm if g[i] in FUNK)) == 1)
sig = sum(1 for c, mm, pv, _ in rows if pv <= .05)
print(f'\nof {sig} complexes tight in our map (p<=0.05), {one} fall in a SINGLE Funk cluster')
