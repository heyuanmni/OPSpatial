"""vNext -- GUIDE-level self-vs-neighbour discordance.

The strongest internal check available for a sign flip.  Each gene carries ~4 independent sgRNAs;
they are separate reagents with separate off-target profiles and separate clones.  A real
non-cell-autonomous sign flip (the cell's own channel moves one way, its neighbours' the other) must
reproduce across a gene's guides.  A segmentation or barcode artefact has no reason to.

Re-aggregates the per-patch sufficient statistics from vn_gh2ax.py to GUIDE rather than gene, and
rebuilds the permutation null at guide level by permuting patch labels within the same
tile x clone-size strata.  The autonomous side is aggregated from the same patches, so self and
neighbour are matched reagent by reagent.

Artefact: /mnt/SPATIAL/vnext/guide_discord.npz
usage: vn_guide_discord.py [nperm]
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_common as C
import vn_kernels as K
from vn_fitness import patch_cells

NPERM = int(sys.argv[1]) if len(sys.argv) > 1 else 200
z = np.load('/mnt/SPATIAL/vnext/gh2ax/suff.npz', allow_pickle=True)
names = [str(x) for x in z['names']]; feats = [str(x) for x in z['feats']]
gh = set(str(x) for x in z['gh']); CH = [f for f in feats if f not in gh]
sc = np.array([names.index(f'TOT_b0_{f}') for f in CH])
ac = np.array([feats.index(f) for f in CH])
chan = np.array([('dapi' if 'dapi' in f else 'tubulin' if 'tubulin' in f
                  else 'phalloidin' if 'phalloidin' in f else 'shape') for f in CH])
CHS = ['dapi', 'tubulin', 'phalloidin', 'shape']
cmask = np.stack([(chan == c).astype(float) / (chan == c).sum() for c in CHS])   # (4, 58) averager

U = np.ascontiguousarray(z['U'][:, sc].astype(np.float64))
W = np.ascontiguousarray(z['W'][:, 0].astype(np.float64))
Aw = np.ascontiguousarray(z['Aown'][:, ac].astype(np.float64))
Nw = np.ascontiguousarray(z['Nown'].astype(np.float64))
I = C.idx(); UG = I['UG'].astype(np.int64); UGD = I['UGD'].astype(np.int64)
BLOCK = I['BLOCK'].astype(np.int64)
guides = np.array(C.guides()); genes = np.array(C.genes())
NGD = len(guides); NU = len(UGD)
C.log(f'guide-level: {NU} patches -> {NGD} guides, {U.shape[1]} features')

# guide -> gene map
g2gene = np.zeros(NGD, np.int64) - 1
g2gene[UGD] = UG


def agg(lab, n, M, w):
    S = np.zeros((n, M.shape[1])); cnt = np.zeros(n)
    K.patch_to_gene(lab, M, S); K.patch_to_gene_count(lab, w, cnt)
    return S / np.maximum(cnt, 1)[:, None], cnt


Sg, ng = agg(UGD, NGD, U, W)          # neighbour effect per guide
Ag, na = agg(UGD, NGD, Aw, Nw)        # autonomous effect per guide
import re
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')
gname = genes[np.maximum(g2gene, 0)]
isor = np.array([bool(ORPAT.match(g)) for g in gname]) & (g2gene >= 0)
Sg = Sg - Sg[isor].mean(0, keepdims=True)
Ag = Ag - Ag[isor].mean(0, keepdims=True)
Sc_ = Sg @ cmask.T                    # (NGD, 4) channel means
Ac_ = Ag @ cmask.T

pc = patch_cells(); strat = BLOCK * 6 + np.digitize(pc, [2, 3, 5, 9, 17])
base = np.argsort(strat, kind='stable')
rng = np.random.default_rng(C.SEED_PERM_STRAT + 4242)
acc = np.zeros_like(Sc_); acc2 = np.zeros_like(Sc_)
t0 = time.time()
for i in range(NPERM):
    key = strat * (1 << 22) + (rng.random(NU) * (1 << 22)).astype(np.int64)
    o = np.argsort(key, kind='stable'); lp = np.empty_like(UGD); lp[base] = UGD[o]
    E, _ = agg(lp, NGD, U, W)
    E = E - E[isor].mean(0, keepdims=True)
    e = E @ cmask.T
    acc += e; acc2 += e * e
    if (i + 1) % 25 == 0:
        C.log(f'   guide perm {i+1}/{NPERM} [{time.time()-t0:.0f}s]')
mu = acc / NPERM; sd = np.sqrt(np.maximum(acc2 / NPERM - mu * mu, 1e-300))
Zn = (Sc_ - mu) / sd
sdOR = np.maximum(Ac_[isor].std(0, ddof=1), 1e-12)
Za = Ac_ / sdOR
np.savez('/mnt/SPATIAL/vnext/guide_discord.npz', guides=guides, gene_of_guide=g2gene,
         gene_names=gname, is_or=isor, n_edges=ng, n_cells=na, channels=np.array(CHS),
         S_chan=Sc_, A_chan=Ac_, Z_neighbour=Zn, Z_self=Za, mu=mu, sd=sd, nperm=NPERM)
C.log(f'[guide] wrote guide_discord.npz [{time.time()-t0:.0f}s]')
