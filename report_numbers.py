"""Regenerate every headline number in README.md from the stored artefacts.

Run after s20_model.py and s20_strat.py.  Prints the calibration table, the Bonferroni call
counts, the mediation split under both nulls, and the robust signalling set.
"""
import re, sys
import numpy as np
from scipy.stats import norm

STEP20 = sys.argv[1] if len(sys.argv) > 1 else '/mnt/SPATIAL/step20'
STEP3 = sys.argv[2] if len(sys.argv) > 2 else '/mnt/SPATIAL/step3'
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')
NPC, NB, NCH = 40, 3, 44
MINCELLS = 50                      # a gene needs >= 50 contact pairs to be testable

GEN = np.load(f'{STEP3}/genes.npy', allow_pickle=True).astype(str)
ORI = np.array([i for i, g in enumerate(GEN) if ORPAT.match(g)])
NTI = int(np.flatnonzero(GEN == 'nontargeting')[0])


def blocks():
    """Column indices of each parameter block in the 220-component vector."""
    ph, ge = [], []
    for b in range(NB):
        for f in range(NCH):
            (ph if f < NPC else ge).append(b * NCH + f)
    o = NB * NCH
    dph = [o + f for f in range(NPC)]
    dge = [o + f for f in range(NPC, NCH)]
    o2 = o + NCH
    gph = [o2 + f for f in range(NPC)]
    return dict(beta_pheno=ph, beta_geom=ge, delta_pheno=dph, delta_geom=dge, gamma_pheno=gph)


def summarise(path, tag, gc=None):
    z = np.load(path, allow_pickle=True)
    Z = np.nan_to_num(z['Z'])
    real = (z['n_band'][:, 0] >= MINCELLS)
    real[ORI] = False; real[NTI] = False
    zb = norm.isf(0.05 / (2 * real.sum() * Z.shape[1]))         # Bonferroni over testable tests
    print(f'\n===== {tag} =====')
    print(f'testable genes {real.sum()}  components {Z.shape[1]}  Bonferroni |z| > {zb:.3f}')
    print(f"{'block':13s} {'lambda_OR':>10s} {'calls':>7s} {'genes':>6s} {'OR calls':>9s}")
    B = blocks()
    out = {}
    for name, cols in B.items():
        zo = Z[np.ix_(ORI, cols)]
        lam = np.median(zo ** 2) / 0.45494                       # genomic control
        a = np.abs(Z[:, cols])
        if gc and name.endswith('geom'):
            a = a / np.sqrt(gc)
        hit = a > zb
        print(f'{name:13s} {lam:10.3f} {hit[real].sum():7d} '
              f'{(hit[real].any(1)).sum():6d} {hit[ORI].sum():9d}')
        out[name] = a.max(1)
    return out, zb, real


def mediation(m, zb, real, tag):
    sig = (m['beta_pheno'] > zb) & real
    mech = sig & (m['beta_geom'] > zb)
    print(f'\n--- mediation, {tag} ---')
    print(f'  beta_pheno significant      : {sig.sum()}')
    print(f'  ...mechanical path open     : {mech.sum()}')
    print(f'  ...NO mechanical path       : {(sig & ~mech).sum()}')
    return set(GEN[sig & ~mech])


g, zb1, r1 = summarise(f'{STEP20}/model20.npz', 'UNSTRATIFIED NULL (geometry GC-deflated)', gc=2.268)
s1 = mediation(g, zb1, r1, 'GC-deflated')
h, zb2, r2 = summarise(f'{STEP20}/model20_strat.npz', 'FITNESS-STRATIFIED NULL (no GC)')
s2 = mediation(h, zb2, r2, 'fitness-stratified')
print(f'\nnon-mechanical set is bounded: [{len(s2)}, {len(s1)}]')
print(f'ROBUST to both nulls: {len(s1 & s2)} genes')
print(' '.join(sorted(s1 & s2)))
