"""Cross-validation B: PERISCOPE gene- and guide-level contrasts in disjoint plate halves.

Same construction as vn_cond_guide_halves.py (closed-form arm, one shared plate-balanced 40-PC basis, tile
centring with unique tile ids, OR-referenced), with two differences forced by the data:

  GUIDE IDENTITY. PERISCOPE's cached guide ids are renumbered per plate (the same sgRNA has a different id
  on every plate; 0 of 20,421 genes share an id set between two plates), so they cannot link a guide across
  halves. The rich table does carry the 20-nt sgRNA barcode (Metadata_Foci_Barcode_MatchedTo_Barcode), whose
  rows align exactly with the prep/cache rows (same count, identical gene sequence). Global guide id = the
  index of that barcode.
  HALVES are plates 0-4 vs 5-8 (the split used for every PERISCOPE reliability number so far).

PERISCOPE has ~256 cells per guide in total, against ~1,600 in Funk, so guide-level estimates are much noisier;
the dose-response analysis is run with lower count thresholds and its power is read off the simulation.
"""
import glob, os, re, time
import numpy as np, pyarrow.parquet as pq

PV = '/mnt/PERISCOPE/vnext'; CACHE = f'{PV}/cond_cache_mknn4'
NPC = 40; HALVES = [[0, 1, 2, 3, 4], [5, 6, 7, 8]]; t0 = time.time()
M = np.load(f'{CACHE}/_meta.npz', allow_pickle=True); genes = M['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
files = sorted(glob.glob(f'{CACHE}/HeLa__*.npz'))
Xs, OW, PL, TI, EG, AL, BC = [], [], [], [], [], [], []
off = toff = 0
for f in files:
    pl = os.path.basename(f)[:-4]
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); PL.append(np.full(n, int(z['plate']), np.int8))
    t = z['tile'].astype(np.int64); TI.append(t + toff); toff += int(t.max()) + 1
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    t = pq.ParquetFile(f'/mnt/PERISCOPE/rich/{pl}.parquet').read(
        columns=['Metadata_Foci_Barcode_MatchedTo_Barcode', 'Cells_AreaShape_Center_X',
                 'Cells_AreaShape_Center_Y']).to_pandas()
    bcs = t['Metadata_Foci_Barcode_MatchedTo_Barcode'].to_numpy().astype('S20')
    bx = t['Cells_AreaShape_Center_X'].to_numpy().astype(np.float32)
    by = t['Cells_AreaShape_Center_Y'].to_numpy().astype(np.float32)
    pxy = np.load(f'/mnt/PERISCOPE/step19rich/prep/{pl}.npz', allow_pickle=True)['xy']
    # prep is an ORDER-PRESERVING SUBSEQUENCE of the rich table: three plates (F, J, K) carry 214-263 more
    # rows in the rich table than in the cache. Align by cell centre (prep xy == Cells_AreaShape_Center_X/Y
    # exactly on the plates that line up) so every cached cell gets ITS OWN barcode, and assert full coverage.
    if len(bcs) == n:
        sel = np.arange(n)
    else:
        sel = np.empty(n, np.int64); i = 0
        bxl, byl, pxl, pyl = bx.tolist(), by.tolist(), pxy[:, 0].tolist(), pxy[:, 1].tolist(); nb_ = len(bxl)
        for j in range(n):
            while i < nb_ and not (bxl[i] == pxl[j] and byl[i] == pyl[j]):
                i += 1
            assert i < nb_, (pl, j)
            sel[j] = i; i += 1
    assert np.array_equal(bx[sel], pxy[:, 0].astype(np.float32)) and np.array_equal(by[sel], pxy[:, 1].astype(np.float32)), pl
    BC.append(bcs[sel]); off += n; del z
    if len(bcs) != n: print(f'    aligned by content: {len(bcs) - n} rich rows are absent from the cache', flush=True)
    print(f'  {pl}: {n:,} cells [{time.time()-t0:.0f}s]', flush=True)
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL); tile = np.concatenate(TI)
ego = np.concatenate(EG); alt = np.concatenate(AL)
ub, guide = np.unique(np.concatenate(BC), return_inverse=True); del BC
guide = guide.astype(np.int64); NGd = len(ub); N = X.shape[0]
g2g = np.full(NGd, -1, np.int64); g2g[guide] = own
multi = int((np.bincount(guide, minlength=NGd) > 0).sum())
chk = np.zeros(NGd, bool); chk[guide] = (g2g[guide] == own)
print(f'{N:,} cells | {len(ego):,} edges | {NGd:,} global guides; guides mapping to >1 gene: '
      f'{int((~chk[np.bincount(guide, minlength=NGd) > 0]).sum())} [{time.time()-t0:.0f}s]', flush=True)

rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False) for p in range(9)])
A0 = X[sub].astype(np.float64); mu = A0.mean(0)
V = np.linalg.svd(A0 - mu, full_matrices=False)[2][:NPC].T; del A0
PT = np.empty((NPC, N), np.float32)
for a in range(0, N, 2_000_000):
    PT[:, a:a + 2_000_000] = ((X[a:a + 2_000_000].astype(np.float64) - mu) @ V).T
del X
nt = int(tile.max()) + 1; ct = np.maximum(np.bincount(tile, minlength=nt), 1)
for c in range(NPC):
    PT[c] -= (np.bincount(tile, weights=PT[c], minlength=nt) / ct)[tile].astype(np.float32)
print(f'basis + projection + centring [{time.time()-t0:.0f}s]', flush=True)
orguide = (g2g >= 0) & orm[np.clip(g2g, 0, NG - 1)]
OUT = dict(genes=genes, orm=orm, guide2gene=g2g, V=V, mu=mu)
for h, H in enumerate(HALVES):
    cells = np.where(np.isin(plate, H))[0]; em = np.isin(plate[ego], H); e = ego[em]; a2 = alt[em]
    dg, dgd = own[a2], guide[a2]; ows, gds = own[cells], guide[cells]
    cnt = {'sg': np.bincount(ows, minlength=NG), 'sd': np.bincount(gds, minlength=NGd),
           'bg': np.bincount(dg, minlength=NG), 'bd': np.bincount(dgd, minlength=NGd)}
    sums = {k: np.zeros((NK, NPC)) for k, NK in (('sg', NG), ('sd', NGd), ('bg', NG), ('bd', NGd))}
    for c in range(NPC):
        v = PT[c][cells]; sums['sg'][:, c] = np.bincount(ows, weights=v, minlength=NG)
        sums['sd'][:, c] = np.bincount(gds, weights=v, minlength=NGd)
        w = PT[c][e]; sums['bg'][:, c] = np.bincount(dg, weights=w, minlength=NG)
        sums['bd'][:, c] = np.bincount(dgd, weights=w, minlength=NGd)
    for k in sums:
        Mn = sums[k] / np.maximum(cnt[k], 1)[:, None]
        ref = (orm if k in ('sg', 'bg') else orguide) & (cnt[k] > 0)
        OUT[f'{k}{h}'] = (Mn - Mn[ref].mean(0)).astype(np.float32); OUT[f'n{k}{h}'] = cnt[k].astype(np.int32)
    print(f'  half {h}: {len(cells):,} cells, {len(e):,} edges [{time.time()-t0:.0f}s]', flush=True)
np.savez(f'{PV}/cond_guide_halves.npz', **OUT)
print(f'wrote {PV}/cond_guide_halves.npz [{time.time()-t0:.0f}s]')
