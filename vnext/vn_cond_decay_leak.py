"""vNext -- is the near-contact sender enrichment biology, or segmentation bleed?

The 5-band decay showed the closest contacts (2.5-13.7 um) carrying ~4x the reliability of the
farthest, and local degree does NOT explain it (band 0 has slightly LOWER degree than the bands it
beats). That leaves one serious alternative: at 2.5 um nucleus separation the cytoplasm masks touch
or overlap, so the "neighbour's" measured features partly ARE the sender's own pixels.

That alternative makes a sharp, falsifiable prediction the biological one does not. If the near-band
signal is mask bleed, the sender contrast there is a copy of the sender's OWN autonomous profile, so

    cos( sender_contrast_in_band_b[g] , self_contrast[g] )

must rise steeply as distance shrinks. If it is genuine juxtacrine signalling, the neighbour's
response need not resemble the sender's own phenotype at all, and the cosine should be flat.

Both are computed in one shared basis from the same cells, and self is estimated on DISJOINT cells
from the sender edges wherever possible -- otherwise a cell contributes to both sides and
manufactures the very correlation being tested.

usage: vn_cond_decay_leak.py [npc] [nband]
"""
import os, sys, glob, re, json, time
import numpy as np

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 5
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')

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
rs = np.random.default_rng(11)
sub = np.concatenate([rs.choice(np.where(plate == p)[0], 125_000, replace=False)
                      for p in sorted(set(plate.tolist()))])
A = X[sub].astype(np.float64); mu = A.mean(0)
V = np.linalg.svd(A - mu, full_matrices=False)[2][:NPC].T
del A
P = np.empty((N, NPC))
for a in range(0, N, 2_000_000):
    P[a:a + 2_000_000] = (X[a:a + 2_000_000].astype(np.float64) - mu) @ V
del X
nt = int(tile.max()) + 1; ct = np.maximum(np.bincount(tile, minlength=nt), 1)
P -= (np.stack([np.bincount(tile, weights=P[:, c], minlength=nt)
                for c in range(NPC)], 1) / ct[:, None])[tile]
print(f'{N:,} cells | {len(ego):,} edges | projected [{time.time()-t0:.0f}s]', flush=True)

NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
cnt = np.maximum(np.bincount(own, minlength=NG), 1)
SELF = np.stack([np.bincount(own, weights=P[:, c], minlength=NG)
                 for c in range(NPC)], 1) / cnt[:, None]
SELF = SELF - SELF[orm].mean(0)

cut = np.percentile(edist, np.linspace(0, 100, NB + 1))
band = np.clip(np.digitize(edist, cut[1:-1]), 0, NB - 1)


def cosrow(Aa, Bb, sel):
    num = (Aa[sel] * Bb[sel]).sum(1)
    den = np.linalg.norm(Aa[sel], axis=1) * np.linalg.norm(Bb[sel], axis=1)
    ok = den > 1e-12
    return float(np.mean(num[ok] / den[ok]))


print(f'\n{"="*86}\nBLEED TEST: does the sender contrast look like the sender\'s OWN profile?')
print(f'{"band":6s}{"dist um":>14}{"cos(sender,self)":>19}{"|sender|":>11}{"verdict":>22}')
print('-' * 74)
OUT = {}
for b in range(NB):
    s = np.where(band == b)[0]
    dg = own[alt[s]]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[ego[s], c], minlength=NG)
                  for c in range(NPC)], 1) / dc[:, None]
    B = B - B[orm].mean(0)
    cs = cosrow(B, SELF, np.where(m)[0])
    OUT[b] = dict(lo=float(edist[s].min()), hi=float(edist[s].max()), cos_self=cs,
                  mag=float(np.median(np.linalg.norm(B[m], axis=1))))
    print(f'{b:<6d}{f"{edist[s].min():.1f}-{edist[s].max():.1f}":>14}{cs:>19.4f}'
          f'{np.median(np.linalg.norm(B[m], axis=1)):>11.4f}')

c0, cL = OUT[0]['cos_self'], OUT[NB - 1]['cos_self']
print(f'\nnearest {c0:+.4f} vs farthest {cL:+.4f}  (delta {c0-cL:+.4f})')
print('  FLAT would have ruled bleed OUT. A RISE does NOT rule it IN: mask bleed, genuine')
print('  mechanical/juxtacrine coupling (a deformed sender deforms its neighbour, so the')
print('  transmitted effect legitimately resembles the sender), and shared within-tile')
print('  microenvironment all predict exactly this. Discriminate with the boundary-vs-interior')
print('  split (vn_cond_decay_chan.py), not with this number.')
json.dump(OUT, open(f'{VN}/cond_decay_leak.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_decay_leak.json [{time.time()-t0:.0f}s]')
