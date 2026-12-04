"""vNext -- HOW a perturbation differs from control, not whether it does.

The hypothesis test collapses a 192-dimensional contrast to a scalar norm and asks if it is large.
That answers "different?" and discards the direction, which is where the biology is. This module
reads the direction, in a vocabulary the assay actually supports.

Funk's 192 features factor three ways, and the factorisation is mechanistic rather than statistical:

  compartment  nucleus (95) | cell (97)               -- where in the cell
  channel      DAPI | tubulin | gH2AX | phalloidin    -- which stain, so which biology
               | shape | colocalisation (K)
  class        level | spread | position | shape       -- amount vs texture vs where vs form
               | coloc | foci

So a perturbation's effect can be described as: which stain changed, in which compartment, and
whether the change is in AMOUNT (int/mean/median/quartiles), in SPREAD (std/mad -- texture),
in POSITION (mass displacement, centre of mass, peak location -- redistribution at constant
amount), or in FORM. "More actin" and "the same actin, moved to the periphery" are different
mechanisms and separable here.

TWO TRAPS, both specific to direction and neither addressed by the magnitude null.

  BLOCK SIZE. A random direction puts energy in a block in proportion to that block's dimension
  and to the NOISE in it, not uniformly. Raw energy share is therefore uninterpretable. Every
  block is reported as excess over its own measurement noise, estimated from the two disjoint
  training halves, so the quantity is "signal beyond what this block's noise would give anyway".

  MAGNITUDE. A gene with a large effect projects large onto ANY axis, and in a space whose
  effective dimensionality is near 2 two random genes already share a high cosine. Alignment with
  a named axis is therefore tested against a MAGNITUDE-MATCHED null of other genes, never against
  cos = 0. This project has previously mistaken a magnitude effect for a direction effect exactly
  here.

Signal and noise both come from the disjoint plate halves: signal = (A+B)/2, noise = (A-B)/2,
which has precisely the variance of that mean. Nothing is mixed across estimators.

usage: vn_cond_interpret.py [arch] [contrast]        e.g. vn_cond_interpret.py M1n d_nbr
"""
import os, sys, glob, re, json, time
import numpy as np
from scipy import stats

VN = '/mnt/SPATIAL/vnext'
ARCH = sys.argv[1] if len(sys.argv) > 1 else 'M1n'
WHICH = sys.argv[2] if len(sys.argv) > 2 else 'd_nbr'
HALF = f'{VN}/cond_out_half'
t0 = time.time()

genes = np.load(f'{VN}/fullfeat.npz', allow_pickle=True)['genes'].astype(str); NG = len(genes)
orm = np.array([bool(re.match(r'^OR\d+[A-Z]\d*$', g)) for g in genes])
ntc = np.char.startswith(np.char.lower(genes), 'nontarget')
TGT = np.load(f'{VN}/cond_cache_mknn4/_meta.npz', allow_pickle=True)['targets'].astype(str)
NF = len(TGT)

CH = ('dapi', 'tubulin', 'gh2ax', 'phalloidin')
LEVEL = {'int', 'mean', 'median', 'max', 'min', 'lower_quartile', 'upper_quartile'}
SPREAD = {'std', 'mad'}
POSITION = {'mass_displacement', 'center_mass_r', 'center_mass_c',
            'max_location_r', 'max_location_c'}
FOCI = {'foci_count', 'foci_area'}


def parse(t):
    comp, rest = t.split('_', 1)
    if rest.startswith('K_'):
        return comp, 'coloc', 'coloc'
    for c in CH:
        if rest.startswith(c + '_'):
            stem = rest[len(c) + 1:]
            if stem in LEVEL: return comp, c, 'level'
            if stem in SPREAD: return comp, c, 'spread'
            if stem in POSITION: return comp, c, 'position'
            if stem in FOCI: return comp, c, 'foci'
            return comp, c, 'shape'
    return comp, 'shape', 'shape'


P = [parse(t) for t in TGT]
comp_of = np.array([p[0] for p in P]); chan_of = np.array([p[1] for p in P])
cls_of = np.array([p[2] for p in P])

# ---- contrasts from the two disjoint halves ------------------------------------------------
H = {}
for f in sorted(glob.glob(f'{HALF}/{ARCH}_*.npz')):
    z = np.load(f, allow_pickle=True)
    if int(z.get('perm', 0)) == 0:
        H[int(z['fold'])] = np.asarray(z[WHICH][:NG], np.float64)
assert len(H) == 2, f'need 2 disjoint halves, found {sorted(H)}'
A, B = H[0], H[1]
A = A - A[orm].mean(0); B = B - B[orm].mean(0)
SIG = (A + B) / 2
NOI = (A - B) / 2
cnt = np.load(sorted(glob.glob(f'{HALF}/{ARCH}_*.npz'))[0], allow_pickle=True)['cnt'][:NG]
m = (~orm) & (~ntc) & (cnt > 0)
print(f'{ARCH} {WHICH}: {int(m.sum()):,} genes, {NF} features [{time.time()-t0:.0f}s]', flush=True)

# ---- which genes are worth interpreting at all ----------------------------------------------
snr_all = (SIG ** 2).sum(1) / np.maximum((NOI ** 2).sum(1), 1e-12)
called = m & (snr_all >= np.quantile(snr_all[m], .90))
print(f'interpreting the top decile by whole-contrast SNR: {int(called.sum())} genes\n', flush=True)


def block_excess(mask_cols):
    """signal energy in a block, expressed as excess over that block's own noise energy"""
    s = (SIG[:, mask_cols] ** 2).sum(1)
    n = (NOI[:, mask_cols] ** 2).sum(1)
    return s / np.maximum(n, 1e-12) - 1.0


FACETS = {'channel': [(c, chan_of == c) for c in ('dapi', 'tubulin', 'gh2ax', 'phalloidin',
                                                  'shape', 'coloc')],
          'compartment': [(c, comp_of == c) for c in ('nucleus', 'cell')],
          'class': [(c, cls_of == c) for c in ('level', 'spread', 'position', 'shape',
                                               'coloc', 'foci')]}
EXC = {}
for fac, blocks in FACETS.items():
    for name, msk in blocks:
        EXC[f'{fac}:{name}'] = np.clip(block_excess(np.where(msk)[0]), 0, None)
    print(f'{fac:12s}' + '  '.join(f'{n}={int(msk.sum())}' for n, msk in blocks), flush=True)

print(f'\n{"="*92}\nWHERE THE EFFECT LIVES  (median share of excess-over-noise, top-decile genes)')
for fac, blocks in FACETS.items():
    tot = np.sum([EXC[f'{fac}:{n}'] for n, _ in blocks], 0)
    print(f'\n  {fac}')
    for name, msk in blocks:
        sh = EXC[f'{fac}:{name}'][called] / np.maximum(tot[called], 1e-12)
        dim = 100 * msk.sum() / NF
        print(f'    {name:12s} {100*np.median(sh):6.1f}% of excess   (dimension share {dim:5.1f}%)'
              f'   enrichment {100*np.median(sh)/dim:5.2f}x')

# ---- signed direction: does the dominant channel go up or down? ------------------------------
print(f'\n{"="*92}\nSIGNED LEVEL CHANGE per channel (z of the mean level feature, + = brighter)')
SIGNED = {}
for c in CH:
    cols = np.where((chan_of == c) & (cls_of == 'level'))[0]
    s = SIG[:, cols].mean(1); n = np.abs(NOI[:, cols].mean(1))
    SIGNED[c] = s / np.maximum(np.median(n[m]), 1e-12)
    v = SIGNED[c][called]
    print(f'  {c:12s} median {np.median(v):+6.2f}   up {100*(v>0).mean():4.0f}%   '
          f'|z|>2 in {100*(np.abs(v)>2).mean():4.0f}% of genes')

# ---- named axes ------------------------------------------------------------------------------
X = SIG[called]
C = np.cov(X.T)
ev, EV = np.linalg.eigh(C); ev = ev[::-1]; EV = EV[:, ::-1]
pr = ev.sum() ** 2 / (ev ** 2).sum()
print(f'\n{"="*92}\nEFFECTIVE DIMENSIONALITY of the {WHICH} space: participation ratio '
      f'{pr:.2f} of {NF}')
print(f'  variance explained: ' + ', '.join(f'PC{i+1} {100*ev[i]/ev.sum():.1f}%' for i in range(4)))
AX = {}
for i in range(3):
    w = EV[:, i]
    ordr = np.argsort(-np.abs(w))[:8]
    by = {}
    for fac, blocks in FACETS.items():
        tot = sum((w[msk] ** 2).sum() for _, msk in blocks)
        by[fac] = max(((n, (w[msk] ** 2).sum() / tot) for n, msk in blocks), key=lambda kv: kv[1])
    AX[f'PC{i+1}'] = dict(var=float(ev[i] / ev.sum()),
                          dominant={k: [v[0], float(v[1])] for k, v in by.items()},
                          top_features=[str(TGT[j]) for j in ordr])
    print(f'\n  PC{i+1} ({100*ev[i]/ev.sum():.1f}%)  '
          f'{by["channel"][0]} / {by["compartment"][0]} / {by["class"][0]}')
    print(f'      ' + ', '.join(str(TGT[j]) for j in ordr[:5]))

# ---- magnitude-matched direction test ---------------------------------------------------------
print(f'\n{"="*92}\nALIGNMENT WITH PC1, against a MAGNITUDE-MATCHED null (not against cos = 0)')
mag = np.linalg.norm(SIG, axis=1)
dec = np.digitize(mag, np.quantile(mag[m], np.linspace(.1, .9, 9)))
cos1 = (SIG @ EV[:, 0]) / np.maximum(mag, 1e-12)
rng = np.random.default_rng(7)
idx = np.where(called)[0]
pv = np.ones(NG)
for gi in idx:
    pool = np.where(m & (dec == dec[gi]))[0]
    pool = pool[pool != gi]
    if len(pool) < 30: continue
    null = np.abs(cos1[pool])
    pv[gi] = (1 + (null >= abs(cos1[gi])).sum()) / (1 + len(null))
sig_dir = idx[pv[idx] <= 0.05]
print(f'  median |cos| among magnitude-matched genes: {np.median(np.abs(cos1[m])):.3f} '
      f'(NOT 0 -- the space is {pr:.1f}-dimensional)')
print(f'  genes whose PC1 alignment exceeds their magnitude-matched peers at p<=0.05: '
      f'{len(sig_dir)} of {len(idx)}')

np.savez(f'{VN}/cond_interpret_{ARCH}_{WHICH}.npz', genes=genes, called=called, m=m,
         signal=SIG.astype(np.float32), noise=NOI.astype(np.float32), mag=mag,
         cos_pc1=cos1, pv_dir=pv, axes=EV[:, :6].astype(np.float32), ev=ev[:6],
         targets=TGT, chan=chan_of, comp=comp_of, cls=cls_of,
         **{f'exc_{k.replace(":", "_")}': v.astype(np.float32) for k, v in EXC.items()},
         **{f'signed_{c}': SIGNED[c].astype(np.float32) for c in CH})
json.dump({'participation_ratio': float(pr), 'axes': AX,
           'n_called': int(called.sum()), 'n_dir_sig': int(len(sig_dir))},
          open(f'{VN}/cond_interpret_{ARCH}_{WHICH}.json', 'w'), indent=1, default=float)
print(f'\nwrote {VN}/cond_interpret_{ARCH}_{WHICH}.npz/.json [{time.time()-t0:.0f}s]')
