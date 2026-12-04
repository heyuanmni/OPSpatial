"""vNext -- does contact distance matter AFTER local density is held fixed?

The unstratified banding cannot answer this. Across five equal-count distance bands, sender
reliability correlates with local density at r = +0.90 (log1p_n150) -- in a mutual-kNN graph a
short edge IS a dense neighbourhood, by construction. Density's main effect is ~4x the autonomous
one, so "signal falls with distance" and "signal falls with sparsity" are the same curve.

(The earlier control used deg_graph_all, which mutual-4NN caps near 3.5 by construction; its
flatness across bands was an artefact of the graph, not evidence of no confound.)

This stratifies edges into density quintiles on the EGO's log1p_n150, then within each quintile
splits into near/far halves at that quintile's own median distance. Within a stratum the two
halves are matched on density and on edge count, so a near/far difference is attributable to
distance. Sub-12um pairs are dropped throughout: they carry 4x their share of signal and their
cells have 1.23 SD smaller nuclei, so they are a distinct population whichever way that is read.

Read the LAST column. A consistent near/far ratio above 1 across all five density strata is a
distance effect. Ratios scattered around 1 mean the apparent decay was density all along.

usage: vn_cond_decay_strat.py [npc] [mindist]
"""
import os, sys, glob, re, json, time
import numpy as np

VN = '/mnt/SPATIAL/vnext'; CACHE = f'{VN}/cond_cache_mknn4'
NPC = int(sys.argv[1]) if len(sys.argv) > 1 else 40
MIND = float(sys.argv[2]) if len(sys.argv) > 2 else 12.0
HALVES = [[0, 1, 2, 3], [4, 5, 6, 7]]
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')

Xs, OW, PL, TI, RH, EG, AL, ED = [], [], [], [], [], [], [], []
off = 0
for f in sorted(glob.glob(f'{CACHE}/2020*.npz')):
    z = np.load(f); n = z['X'].shape[0]
    Xs.append(z['X']); OW.append(z['own']); TI.append(z['tile'])
    PL.append(np.full(n, int(z['plate']), np.int8)); RH.append(z['rho'][:, 1].astype(np.float32))
    k = ~z['esame']
    EG.append(z['ego'][k].astype(np.int64) + off); AL.append(z['alt'][k].astype(np.int64) + off)
    ED.append(z['edist'][k].astype(np.float32))
    off += n; del z
X = np.concatenate(Xs); del Xs
own = np.concatenate(OW).astype(np.int64); plate = np.concatenate(PL)
tile = np.concatenate(TI).astype(np.int64); dens = np.concatenate(RH)
ego = np.concatenate(EG); alt = np.concatenate(AL); edist = np.concatenate(ED)
N = X.shape[0]
keep = edist >= MIND
ego, alt, edist = ego[keep], alt[keep], edist[keep]
print(f'{N:,} cells | {len(ego):,} edges after MINDIST {MIND} '
      f'(dropped {100*(~keep).mean():.2f}%) [{time.time()-t0:.0f}s]', flush=True)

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
print(f'projected [{time.time()-t0:.0f}s]', flush=True)

NN = np.bincount(own, minlength=NG).astype(float)
m = (~orm) & (~ntc) & (NN > 0)
inhalf = [np.isin(plate[ego], H) for H in HALVES]
ed_dens = dens[ego]
qcut = np.percentile(ed_dens, [20, 40, 60, 80])
qs = np.digitize(ed_dens, qcut)


def rel(mask):
    C = []
    for h in inhalf:
        s = np.where(h & mask)[0]
        dg = own[alt[s]]
        dc = np.maximum(np.bincount(dg, minlength=NG), 1)
        B = np.stack([np.bincount(dg, weights=P[ego[s], c], minlength=NG)
                      for c in range(NPC)], 1) / dc[:, None]
        C.append(B - B[orm].mean(0))
    x, y = C[0][m] - C[0][m].mean(0), C[1][m] - C[1][m].mean(0)
    return float(np.corrcoef(x.ravel(), y.ravel())[0, 1])


print(f'\n{"="*92}\nDISTANCE EFFECT WITHIN DENSITY STRATA (ego log1p_n150 quintiles)')
print(f'{"q":3s}{"density":>10}{"n edges":>13}{"near um":>14}{"far um":>14}'
      f'{"r near":>10}{"r far":>10}{"near/far":>11}')
print('-' * 85)
OUT = {}
for q in range(5):
    sel = qs == q
    med = np.median(edist[sel])
    near, far = sel & (edist < med), sel & (edist >= med)
    rn, rf = rel(near), rel(far)
    OUT[q] = dict(density=float(ed_dens[sel].mean()), n=int(sel.sum()), median_um=float(med),
                  r_near=rn, r_far=rf, ratio=float(rn / max(rf, 1e-9)))
    print(f'{q:<3d}{ed_dens[sel].mean():>10.3f}{int(sel.sum()):>13,}'
          f'{f"{edist[near].min():.1f}-{med:.1f}":>14}{f"{med:.1f}-{edist[far].max():.1f}":>14}'
          f'{rn:>10.4f}{rf:>10.4f}{rn/max(rf,1e-9):>11.2f}')
rat = [OUT[q]['ratio'] for q in range(5)]
print(f'\nnear/far ratios across density strata: {", ".join(f"{r:.2f}" for r in rat)}')
print(f'   mean {np.mean(rat):.2f}  min {min(rat):.2f}  max {max(rat):.2f}')
print('   consistently >1 => distance matters beyond density')
print('   scattered around 1 => the apparent decay WAS density')
json.dump(OUT, open(f'{VN}/cond_decay_strat.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_decay_strat.json [{time.time()-t0:.0f}s]')
