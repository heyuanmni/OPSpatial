"""vNext -- gene-level AND guide-level closed-form contrasts in disjoint plate halves, cached once.

Feeds two analyses that both need the same expensive pass over 30.7M cells:

  1. the residual screen (gene level): neighbour contrast minus what the autonomous contrast predicts
  2. the guide dose-response (guide level): does a guide's neighbour effect track that guide's own
     strength, the way the gene-level relationship across genes suggests

Contrasts are the closed-form arm (deterministic, so halves are independent and there is no SGD
noise to reason about). One shared 40-PC basis, plate-balanced, built exactly as in
vn_cond_halfrel.py so the gene-level arrays can be checked against that file as a validation.

    self(k)   = mean of the tile-centred projection over k's own cells
    nbr(k)    = mean of the tile-centred projection of RECEIVER cells over edges whose DONOR is k
                (different-guide edges only; clone-mate exclusion stays on)

Everything is referenced to the mean of the OR cutting controls, at the same level (gene or guide)
it is computed at. Tile ids are made unique across wells here (the cache stores them well-local);
the earlier scripts merged same-numbered tiles across wells, which is harmless only because prep()
had already removed each real tile's mean.

usage: vn_cond_guide_halves.py
"""
import os, glob, re, time
import numpy as np

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = 40; HALVES = [[0, 1, 2, 3], [4, 5, 6, 7]]
t0 = time.time()
genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])

Xs, OW, GD, PL, TI, EG, AL = [], [], [], [], [], [], []
off = toff = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); GD.append(z['guide'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    t = z['tile'].astype(np.int64); TI.append(t + toff); toff += int(t.max()) + 1
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); guide = np.concatenate(GD).astype(np.int64)
plate = np.concatenate(PL); tile = np.concatenate(TI)
ego = np.concatenate(EG); alt = np.concatenate(AL)
N = X.shape[0]; NGd = int(guide.max()) + 1
print(f'{N:,} cells | {len(ego):,} edges | {NGd:,} guides [{time.time()-t0:.0f}s]', flush=True)

rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False) for p in range(8)])
A0 = X[sub].astype(np.float64); mu = A0.mean(0)
V = np.linalg.svd(A0 - mu, full_matrices=False)[2][:NPC].T
del A0
PT = np.empty((NPC, N), np.float32)
for a in range(0, N, 2_000_000):
    PT[:, a:a + 2_000_000] = ((X[a:a + 2_000_000].astype(np.float64) - mu) @ V).T
del X
nt = int(tile.max()) + 1; ct = np.maximum(np.bincount(tile, minlength=nt), 1)
for c in range(NPC):
    PT[c] -= (np.bincount(tile, weights=PT[c], minlength=nt) / ct)[tile].astype(np.float32)
print(f'basis + projection + tile-centring [{time.time()-t0:.0f}s]', flush=True)

guide2gene = np.full(NGd, -1, np.int64); guide2gene[guide] = own
orguide = (guide2gene >= 0) & orm[np.clip(guide2gene, 0, NG - 1)]
OUT = dict(genes=genes, orm=orm, guide2gene=guide2gene, V=V, mu=mu)
for h, H in enumerate(HALVES):
    cells = np.where(np.isin(plate, H))[0]
    em = np.isin(plate[ego], H); e = ego[em]; a2 = alt[em]
    dg, dgd = own[a2], guide[a2]
    ows, gds = own[cells], guide[cells]
    cnt = {'sg': np.bincount(ows, minlength=NG), 'sd': np.bincount(gds, minlength=NGd),
           'bg': np.bincount(dg, minlength=NG), 'bd': np.bincount(dgd, minlength=NGd)}
    sums = {k: np.zeros((NK, NPC)) for k, NK in (('sg', NG), ('sd', NGd), ('bg', NG), ('bd', NGd))}
    for c in range(NPC):
        v = PT[c][cells]
        sums['sg'][:, c] = np.bincount(ows, weights=v, minlength=NG)
        sums['sd'][:, c] = np.bincount(gds, weights=v, minlength=NGd)
        w = PT[c][e]
        sums['bg'][:, c] = np.bincount(dg, weights=w, minlength=NG)
        sums['bd'][:, c] = np.bincount(dgd, weights=w, minlength=NGd)
    for k in sums:
        M = sums[k] / np.maximum(cnt[k], 1)[:, None]
        ref = (orm if k in ('sg', 'bg') else orguide) & (cnt[k] > 0)
        OUT[f'{k}{h}'] = (M - M[ref].mean(0)).astype(np.float32)
        OUT[f'n{k}{h}'] = cnt[k].astype(np.int32)
    print(f'  half {h} done ({len(cells):,} cells, {len(e):,} edges) [{time.time()-t0:.0f}s]', flush=True)
np.savez(f'{VN}/cond_guide_halves.npz', **OUT)
print(f'wrote {VN}/cond_guide_halves.npz [{time.time()-t0:.0f}s]')
