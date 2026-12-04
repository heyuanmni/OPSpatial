"""vNext -- does the sender effect depend on contact distance, within the graph we actually have?

SCOPE, stated first because it bounds every conclusion. The conditional cache uses mutual-4NN, so
its edges span 4.87-31.87 um with 80% between 12.4 and 24.3 um -- about one cell diameter of
dynamic range. This CANNOT test paracrine decay; the project's existing short-range result came
from a different, band-resolved graph. What it can test is whether, among near neighbours, closer
contacts carry more sender signal.

DESIGN. Equal-COUNT distance quintiles, not equal-width. Band magnitude is meaningless if bands
hold different numbers of edges, because the donor-keyed mean's noise scales with 1/sqrt(count);
equal counts make the bands noise-matched by construction, so a difference between them is signal.

The reported statistic is split-half RELIABILITY per band, not magnitude. Magnitude confounds
signal with noise (a noisier band has LARGER ||contrast||, not smaller), which would read as
"more effect at the distance where we measure worst". Reliability cannot be inflated that way.

CONFOUND. Short edges sit in dense neighbourhoods, and density has a main effect ~4x the
autonomous one. Mean local degree per band is reported alongside, so a monotone reliability trend
that tracks degree monotonically is not attributed to distance.

usage: vn_cond_decay.py [npc] [nband]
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

Xs, OW, PL, TI, EG, AL, ED, DEG = [], [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8))
    DEG.append(z['rho'][:, 5].astype(np.float32))          # graph degree
    k = ~z['esame']                                        # clone exclusion stays on
    EG.append(z['ego'][k].astype(np.int64) + off)
    AL.append(z['alt'][k].astype(np.int64) + off)
    ED.append(z['edist'][k].astype(np.float32))
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
tile = np.concatenate(TI).astype(np.int64); deg = np.concatenate(DEG)
ego = np.concatenate(EG); alt = np.concatenate(AL); edist = np.concatenate(ED)
N = X.shape[0]
print(f'{N:,} cells | {len(ego):,} different-guide edges [{time.time()-t0:.0f}s]', flush=True)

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
print(f'projected + tile-centred [{time.time()-t0:.0f}s]', flush=True)

# MINDIST drops implausibly close pairs before banding. The boundary-vs-interior test rules out
# CYTOPLASM mask mixing, but a SPLIT NUCLEUS contaminates the interior block too -- both
# fragments are nucleus_* measurements -- so it is not protected by that control. Median
# nearest-neighbour spacing is 16.8 um (~one cell diameter in a confluent monolayer), so a
# pair at <10 um is 0.6x typical spacing and more likely one nucleus cut in two than two cells.
MINDIST = float(os.environ.get('MINDIST', '0'))
if MINDIST > 0:
    keep = edist >= MINDIST
    print(f'MINDIST {MINDIST} um: dropping {100*(~keep).mean():.2f}% of edges '
          f'({int((~keep).sum()):,})', flush=True)
    ego, alt, edist = ego[keep], alt[keep], edist[keep]
cut = np.percentile(edist, np.linspace(0, 100, NB + 1))
band = np.clip(np.digitize(edist, cut[1:-1]), 0, NB - 1)
NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)


def sender(sel_edges):
    dg = own[alt[sel_edges]]
    dc = np.maximum(np.bincount(dg, minlength=NG), 1)
    B = np.stack([np.bincount(dg, weights=P[ego[sel_edges], c], minlength=NG)
                  for c in range(NPC)], 1) / dc[:, None]
    return B - B[orm].mean(0)


def rr(A_, B_, sel):
    x, y = A_[sel] - A_[sel].mean(0), B_[sel] - B_[sel].mean(0)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


inhalf = [np.isin(plate[ego], H) for H in HALVES]
ALLC = [sender(np.where(h)[0]) for h in inhalf]
allref = (ALLC[0] + ALLC[1]) / 2

print(f'\n{"="*98}\nSENDER SIGNAL vs CONTACT DISTANCE  ({NB} equal-count bands, noise-matched)')
print(f'{"band":6s}{"dist um":>14}{"edges":>13}{"mean deg":>10}{"reliability":>13}'
      f'{"r,top dec":>11}{"cos w/ all":>12}{"||contrast||":>14}')
print('-' * 98)
OUT = {}
for b in range(NB):
    sel = [np.where(h & (band == b))[0] for h in inhalf]
    C = [sender(s) for s in sel]
    mag = np.linalg.norm((C[0] + C[1]) / 2, axis=1)
    strong = m & (mag >= np.quantile(mag[m], .9))
    r_all, r_st = rr(C[0], C[1], m), rr(C[0], C[1], strong)
    Cm = (C[0] + C[1]) / 2
    cs = float(np.mean([np.dot(Cm[g], allref[g]) /
                        max(np.linalg.norm(Cm[g]) * np.linalg.norm(allref[g]), 1e-12)
                        for g in np.where(m)[0]]))
    nedge = sum(len(s) for s in sel)
    dsel = np.concatenate([edist[s] for s in sel])
    dmean = float(np.mean([deg[ego[s]].mean() for s in sel]))
    OUT[b] = dict(lo=float(dsel.min()), hi=float(dsel.max()), edges=int(nedge),
                  mean_degree=dmean, reliability=r_all, reliability_strong=r_st,
                  cos_with_all=cs, mag=float(np.median(mag[m])))
    print(f'{b:<6d}{f"{dsel.min():.1f}-{dsel.max():.1f}":>14}{nedge:>13,}{dmean:>10.2f}'
          f'{r_all:>13.4f}{r_st:>11.4f}{cs:>12.4f}{np.median(mag[m]):>14.4f}')

r0, r4 = OUT[0]['reliability'], OUT[NB - 1]['reliability']
d0, d4 = OUT[0]['mean_degree'], OUT[NB - 1]['mean_degree']
print(f'\nnearest vs farthest band: reliability {r0:.4f} -> {r4:.4f} '
      f'({"decay" if r0 > r4 else "INCREASE"}, ratio {r0/max(r4,1e-9):.2f}x)')
print(f'   mean local degree over the same bands: {d0:.2f} -> {d4:.2f} '
      f'({"tracks distance -- density confound is live" if abs(d0-d4) > .15 else "flat -- density is not driving it"})')
print(f'   all-edge reliability for reference: {rr(ALLC[0], ALLC[1], m):.4f}')
json.dump(OUT, open(f'{VN}/cond_decay.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_decay.json [{time.time()-t0:.0f}s]')
