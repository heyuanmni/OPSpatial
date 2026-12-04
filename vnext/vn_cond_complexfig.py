"""vNext -- CORUM complexes on the contrast map, deduplicated and legible.

Fixes two faults in the first version of this figure.

REDUNDANCY. CORUM entries overlap heavily: BBS-chaperonin shares 6 of 6 members with CCT, COP9
signalosome shares 7 of 7 with CNS-P53, COG appears as a full complex and two subcomplexes. Ranked
by tightness they crowd the top, so 24 panels showed roughly 14 distinct structures and the figure
overstated how much independent biology was recovered. Entries sharing >=50% of their mapped
members are now collapsed to one representative, and the distinct count is what gets reported.

ENCODING. Colouring members by Funk cluster rank produced a rainbow that said nothing at a glance.
The question the figure exists to answer is whether a complex that is tight in OUR map also falls
in ONE of Funk et al.'s independent phenotypic clusters, so that is what the fill now encodes:
solid = in the complex's majority Funk cluster, hollow = elsewhere. A panel that is all solid is
corroborated twice over; a mixed panel is something our encoding groups and theirs splits.

usage: vn_cond_complexfig.py [contrast] [alpha] [npanel]
"""
import os, sys, time, collections, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
import phate

VN = '/mnt/SPATIAL/vnext'; FIG = '/home/unix/hni/OPSpatial/docs/figures'
WHICH = sys.argv[1] if len(sys.argv) > 1 else 'd_self'
ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
NPANEL = int(sys.argv[3]) if len(sys.argv) > 3 else 12
SNRMIN, NPERM, JACC = 2.0, 400, 0.5
ACC = '#2F6FD0' if WHICH == 'd_self' else '#D9703D'
NICE = 'autonomous' if WHICH == 'd_self' else 'neighbour'
t0 = time.time()

FK = pd.read_csv('/mnt/CZB_OPS/target_gene_selection/Funk_PhateMapping/Funk_Cheeseman_Phate_Data.csv',
                 low_memory=False)
FK.columns = [c.strip().lstrip('﻿') for c in FK.columns]
cl = pd.to_numeric(FK['interphase_cluster'], errors='coerce')
ok = cl.notna() & (cl == cl.round())
FUNK = dict(zip(FK['gene_symbol'].astype(str)[ok], cl[ok].astype(int)))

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
gi = {x: i for i, x in enumerate(g)}; gs = set(g)
print(f'{WHICH}: {n:,} genes, alpha {ALPHA} [{time.time()-t0:.0f}s]', flush=True)

D = squareform(pdist(Y)); rng = np.random.default_rng(1)
rows = []
for cname, mem in CX.items():
    mm = [gi[x] for x in mem if x in gi]
    if len(mm) < 4: continue
    obs = D[np.ix_(mm, mm)][np.triu_indices(len(mm), 1)].mean()
    null = np.array([D[np.ix_(q, q)][np.triu_indices(len(mm), 1)].mean()
                     for q in (rng.choice(n, len(mm), replace=False) for _ in range(NPERM))])
    rows.append(dict(name=cname, mm=mm, memset=set(mem) & gs,
                     p=(1 + (null <= obs).sum()) / (NPERM + 1), ratio=obs / null.mean()))
rows.sort(key=lambda r: (r['p'], r['ratio']))

kept = []
for r in rows:
    if any(len(r['memset'] & k['memset']) / len(r['memset'] | k['memset']) >= JACC for k in kept):
        continue
    kept.append(r)
nsig = sum(1 for r in rows if r['p'] <= .05)
nsig_d = sum(1 for r in kept if r['p'] <= .05)
print(f'{len(rows)} complexes -> {len(kept)} distinct after collapsing >={JACC:.0%} overlap; '
      f'tight at p<=0.05: {nsig} entries, {nsig_d} distinct', flush=True)

NC = 4; NR = int(np.ceil(NPANEL / NC))
plt.rcParams.update({'font.size': 11})
fig, AX = plt.subplots(NR, NC, figsize=(4.25 * NC, 4.75 * NR), facecolor='white')
AX = np.atleast_2d(AX)
for p in range(NR * NC):
    ax = AX[p // NC, p % NC]
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if p >= min(NPANEL, len(kept)):
        ax.axis('off'); continue
    r = kept[p]; mm = r['mm']
    ax.set_facecolor('#FAFBFC')
    ax.scatter(Y[:, 0], Y[:, 1], s=1.5, c='#DBE1E8', linewidths=0, rasterized=True)
    fk = [FUNK.get(g[i]) for i in mm]
    cnt = collections.Counter([f for f in fk if f is not None])
    modal = cnt.most_common(1)[0][0] if cnt else None
    insolid = [i for i, f in zip(mm, fk) if f == modal]
    outl = [i for i, f in zip(mm, fk) if f != modal]
    if outl:
        ax.scatter(Y[outl, 0], Y[outl, 1], s=132, facecolors='white',
                   edgecolors=ACC, linewidths=2.1, zorder=3)
    if insolid:
        ax.scatter(Y[insolid, 0], Y[insolid, 1], s=132, c=ACC,
                   edgecolors='white', linewidths=1.3, zorder=4)
    title = textwrap.fill(r['name'], 29, max_lines=2, placeholder='…')
    ax.set_title(title, fontsize=13, fontweight='bold', color='#10203A', pad=9, loc='left')
    nf = len(cnt)
    # Two short lines. A single-line caption overran the panel and collided with its
    # neighbour's, making the stats unreadable exactly where they mattered.
    ax.text(0, -.038, f'{len(mm)} subunits   ·   {r["ratio"]:.2f}× random spread',
            transform=ax.transAxes, ha='left', va='top', fontsize=11.5, color='#5A6B80')
    tag = ('all in one Funk cluster' if nf == 1
           else f'{len(insolid)}/{len(mm)} in Funk cluster {modal}  ·  {nf} clusters in all')
    ax.text(0, -.085, tag, transform=ax.transAxes, ha='left', va='top', fontsize=11,
            color=('#2E7D52' if nf == 1 else '#93A0B0'),
            fontweight=('bold' if nf == 1 else 'normal'))

fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=12, mfc=ACC, mec='white', mew=1.2,
                           label="in the complex's majority Funk cluster"),
                    Line2D([], [], marker='o', ls='', ms=12, mfc='white', mec=ACC, mew=2,
                           label='in a different Funk cluster'),
                    Line2D([], [], marker='o', ls='', ms=5, mfc='#DBE1E8', mec='none',
                           label=f'all {n:,} mapped perturbations')],
           loc='lower center', ncol=3, frameon=False, fontsize=12.5, bbox_to_anchor=(.5, .004))
fig.suptitle(f'Protein complexes land together on the {NICE} map',
             fontsize=21, fontweight='bold', color='#10203A', x=.055, ha='left', y=.985)
fig.text(.055, .957, f'The {NPANEL} tightest of {len(kept)} distinct CORUM complexes, entries '
                     f'sharing ≥{JACC:.0%} of members collapsed', fontsize=13.5,
         color='#5A6B80', ha='left')
fig.text(.055, .936, 'Fill = agreement with Funk et al.’s independent clustering of the same '
                     'screen', fontsize=13.5, color='#5A6B80', ha='left')
plt.tight_layout(rect=[0, .05, 1, .915], h_pad=3.6)
out = f'{FIG}/complexfig_{WHICH}_a{ALPHA:g}.png'
plt.savefig(out, dpi=165, facecolor='white')
print(f'wrote {out} [{time.time()-t0:.0f}s]')
one = sum(1 for r in kept if r['p'] <= .05 and
          len(set(FUNK.get(g[i]) for i in r['mm'] if g[i] in FUNK)) == 1)
print(f'of {nsig_d} distinct tight complexes, {one} sit in a single Funk cluster')
