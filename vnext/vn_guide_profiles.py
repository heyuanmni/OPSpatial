"""vNext -- per-GUIDE neighbour profiles, as an alternative to per-GENE.

The SpatialProp-style model represents each neighbour by an autonomous profile. Which profile is
the right node feature is an empirical question:

  per GENE   A[g]      averages ~4 guides, less noisy, but assumes every guide of a gene acts alike
  per GUIDE  A[guide]  captures guide-specific knockdown efficiency and off-target effects, at ~1/4
                       the cells per profile, so noisier

Both exposures are precomputed here so the model can be run either way with nothing else changed.

Self-exclusion: a cell's own contribution is removed from its guide's profile before that profile is
used to describe it as someone's neighbour. Without this a cell would partly predict itself through
its own guide average -- negligible at ~1,000 cells per guide, but free to remove.

usage: vn_guide_profiles.py <spec>
"""
import os, sys, glob, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_graphs as G

SPEC = sys.argv[1] if len(sys.argv) > 1 else 'mknn4'
VN = '/mnt/SPATIAL/vnext'
CACHE = f'{VN}/sr_cache_{SPEC}'
NPC = 20
A8 = np.load(f'{VN}/dl_cache2/_apc80.npz', allow_pickle=True)
V = A8['V'][:, :NPC]; mu_t = A8['mu_t']
FF = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)
import re
gen = FF['genes'].astype(str)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in gen])
ntc = np.array([g.startswith('nontarget') for g in gen])
realg = ~orm & ~ntc & (FF['n'] > 200)
Araw = np.asarray(FF['auto'], np.float64) - np.asarray(FF['auto'], np.float64)[orm].mean(0, keepdims=True)
SCALE = np.maximum(((Araw - mu_t) @ V)[realg].std(0), 1e-9)   # same normalisation APC used

# pass A: accumulate per-guide mean residual, and per-cell guide id
t0 = time.time()
SUM = None; CNT = None; NGU = 0
per_well = {}
for w in C.wells():
    b = np.load(f'{C.B14}/{w}.npz'); gid = b['gid'].astype(np.int64)
    z = np.load(f'{CACHE}/{w}.npz')
    Xw = z['X'].astype(np.float32)
    if SUM is None:
        NGU = 25000; SUM = np.zeros((NGU, Xw.shape[1])); CNT = np.zeros(NGU)
    for c in range(Xw.shape[1]):
        SUM[:, c] += np.bincount(gid, weights=Xw[:, c].astype(np.float64), minlength=NGU)
    CNT += np.bincount(gid, minlength=NGU)
    per_well[w] = gid
    del z, Xw, b
print(f'guide profiles from {int(CNT.sum()):,} cells, {int((CNT>0).sum()):,} guides '
      f'[{time.time()-t0:.0f}s]', flush=True)
GA = SUM / np.maximum(CNT, 1)[:, None]
APCG = ((GA - mu_t) @ V) / SCALE
APCG[CNT < 30] = 0.0

# pass B: per-well guide-based exposure (self-excluded), real and permuted
rng = np.random.default_rng(5)
for w in C.wells():
    o = f'{CACHE}/guide_{w}.npz'
    if os.path.exists(o):
        continue
    b = np.load(f'{C.B14}/{w}.npz'); gid = per_well[w]
    e, a, d, n = G.build(w, SPEC)
    k = gid[e] != gid[a]
    e2, ag = e[k], gid[a[k]]
    cnt = np.bincount(e2, minlength=n).astype(np.float64)
    ex = np.zeros((n, NPC))
    for c in range(NPC):
        ex[:, c] = np.bincount(e2, weights=APCG[ag, c], minlength=n)
    ex /= np.maximum(cnt, 1)[:, None]
    tile = b['tile'].astype(np.int64)
    ap = ag.copy()
    for tt in np.unique(tile[e2]):
        s = np.where(tile[e2] == tt)[0]
        if len(s) > 1:
            ap[s] = ag[s][rng.permutation(len(s))]
    exp_ = np.zeros((n, NPC))
    for c in range(NPC):
        exp_[:, c] = np.bincount(e2, weights=APCG[ap, c], minlength=n)
    exp_ /= np.maximum(cnt, 1)[:, None]
    np.savez(o, expo_guide=ex.astype(np.float16), expo_guide_perm=exp_.astype(np.float16),
             guide=gid.astype(np.int32))
    print(f'   guide-expo {w} [{time.time()-t0:.0f}s]', flush=True)
np.savez(f'{CACHE}/_guide_apc.npz', APCG=APCG, CNT=CNT)
print('done')
