"""vNext -- is the near-contact excess boundary-borne (bleed) or interior-borne (real)?

The near-band sender excess is not explained by local density, and cos(sender, self) rises toward
short distance -- but mask bleed, genuine mechanical coupling and shared microenvironment all
predict that rise, so it settles nothing. This test does discriminate, and it is the protocol this
project already used for the actin-channel leakage question.

Segmentation bleed is a BOUNDARY phenomenon: when two cytoplasm masks touch, the whole-cell
measurements mix, while measurements taken inside the nuclear footprint are protected by the gap
between nuclei. Funk's 192 targets split 97 `cell_*` (boundary-exposed) and 95 `nucleus_*`
(interior). So:

    bleed        -> the near-band excess lives in cell_*, and is absent or much weaker in nucleus_*
    real signal  -> the excess appears in BOTH blocks at comparable relative strength

Each block gets its own 40-PC basis so the two are matched in dimension, and bands are equal-count
so they are matched in noise. Reliability, not magnitude, for the reason in vn_cond_decay.py.

Also reported: the sub-10um share of each band. HeLa nuclei are ~15-20 um across, so a
nucleus-centroid separation of 2.5 um is not a pair of cells -- it is one nucleus split in two by
segmentation. If the nearest band is materially contaminated by those, it should be cut, not
interpreted.

usage: vn_cond_decay_chan.py [npc] [nband]
"""
import os, sys, glob, re, json, time
import numpy as np

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5
HALVES = [[0, 1, 2, 3], [4, 5, 6, 7]]
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')
TGT = np.load(f'{CACHE}/_meta.npz', allow_pickle=True)['targets'].astype(str)
BLOCK = {'nucleus (interior)': np.array([t.startswith('nucleus_') for t in TGT]),
         'cell (boundary)': np.array([t.startswith('cell_') for t in TGT])}

Xs, OW, PL, TI, EG, AL, ED = [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    ED.append(z['edist'][k].astype(np.float32))
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
tile = np.concatenate(TI).astype(np.int64)
ego = np.concatenate(EG); alt = np.concatenate(AL); edist = np.concatenate(ED)
N = X.shape[0]
print(f'{N:,} cells | {len(ego):,} edges [{time.time()-t0:.0f}s]', flush=True)

cut = np.percentile(edist, np.linspace(0, 100, NB + 1))
band = np.clip(np.digitize(edist, cut[1:-1]), 0, NB - 1)
print(f'\nSEGMENTATION SANITY -- nucleus-centroid separations that are too small to be two cells')
print(f'{"band":6s}{"dist um":>14}{"<8um":>9}{"<10um":>9}{"<12um":>9}')
print('-' * 47)
for b in range(NB):
    d = edist[band == b]
    print(f'{b:<6d}{f"{d.min():.1f}-{d.max():.1f}":>14}'
          f'{100*(d<8).mean():>8.2f}%{100*(d<10).mean():>8.2f}%{100*(d<12).mean():>8.2f}%')

rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False)
                      for p in sorted(set(plate.tolist()))])
nt = int(tile.max()) + 1; ct = np.maximum(np.bincount(tile, minlength=nt), 1)
NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
inhalf = [np.isin(plate[ego], H) for H in HALVES]


def rr(A_, B_, sel):
    x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


RES = {}
for bname, cols in BLOCK.items():
    A = X[np.ix_(sub, np.where(cols)[0])].astype(np.float64); mu = A.mean(0)
    V = np.linalg.svd(A - mu, full_matrices=False)[2][:NPC].T
    del A
    ci = np.where(cols)[0]
    P = np.empty((N, NPC))
    for a in range(0, N, 2_000_000):
        P[a:a + 2_000_000] = (X[a:a + 2_000_000][:, ci].astype(np.float64) - mu) @ V
    P -= (np.stack([np.bincount(tile, weights=P[:, c], minlength=nt)
                    for c in range(NPC)], 1) / ct[:, None])[tile]
    print(f'\n  {bname}: {int(cols.sum())} feats -> {NPC} PCs [{time.time()-t0:.0f}s]', flush=True)
    RES[bname] = {}
    for b in range(NB):
        C = []
        for h in inhalf:
            s = np.where(h & (band == b))[0]
            dg = own[alt[s]]
            dc = np.maximum(np.bincount(dg, minlength=NG), 1)
            B = np.stack([np.bincount(dg, weights=P[ego[s], c], minlength=NG)
                          for c in range(NPC)], 1) / dc[:, None]
            C.append(B - B[orm].mean(0))
        RES[bname][b] = rr(C[0], C[1], m)
    del P

print(f'\n{"="*84}\nBOUNDARY vs INTERIOR, per distance band (equal-count, {NPC} PCs each)')
names = list(BLOCK)
print(f'{"band":6s}{"dist um":>14}' + ''.join(f'{n:>22}' for n in names) + f'{"ratio":>10}')
print('-' * 84)
for b in range(NB):
    d = edist[band == b]
    vals = [RES[n][b] for n in names]
    print(f'{b:<6d}{f"{d.min():.1f}-{d.max():.1f}":>14}'
          + ''.join(f'{v:>22.4f}' for v in vals)
          + f'{vals[1]/max(vals[0],1e-9):>10.2f}')
nuc, cel = [RES[names[0]][b] for b in range(NB)], [RES[names[1]][b] for b in range(NB)]
en, ec = nuc[0] / max(np.median(nuc[1:]), 1e-9), cel[0] / max(np.median(cel[1:]), 1e-9)
print(f'\nnear-band excess over the median of the rest:')
print(f'   {names[0]:22s} {en:.2f}x')
print(f'   {names[1]:22s} {ec:.2f}x')
print('   comparable => NOT boundary-specific => bleed does not explain the near excess')
print('   boundary >> interior => bleed IS the leading explanation; cut the near band')
json.dump({'reliability': RES, 'excess_nucleus': en, 'excess_cell': ec},
          open(f'{VN}/cond_decay_chan.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_decay_chan.json [{time.time()-t0:.0f}s]')
