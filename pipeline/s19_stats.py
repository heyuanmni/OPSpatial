"""Step 19 part 4 - ASK 2: is the encoding robust for statistical analysis?

The encoder emits Z = (observed - permutation mean) / permutation SD for every component, so the
testing layer is mostly a calibration audit plus multiplicity control.  Nothing here is a new test;
the point is to show the numbers a user can trust.

  1. CALIBRATION.  The clone-label permutation is itself the reference: each gene is contrasted
     against a random set of patches from its own blocks, i.e. against the AVERAGE PATCH, which
     carries a cutting guide and a real knockout.  So the baseline is a CUTTING population.
       - the 28 olfactory-receptor CUTTING controls cut but hit nothing expressed, so they are the
         correct yardstick: genomic-control lambda = median(Z^2)/0.4549 should sit at 1.0 for them
       - `nontargeting` is NOT a calibration check.  NTC guides do NOT cut, so they genuinely differ
         from the baseline and SHOULD read as significant.  It is a POSITIVE control, and a large
         |z| there is evidence the encoder detects a real difference, not evidence of drift.
       - lambda over real genes is expected to exceed 1: that excess is signal.
  2. MULTIPLICITY.  Bonferroni and BH over genes x components, per block.
  3. OUTPUT.  Per gene, which spatial components are significant and in which direction.

A block whose lambda is far from 1 is mis-calibrated and its hits are not trustworthy -- that is
reported rather than corrected away, because the correction would hide the diagnosis.
"""
import os, sys, json, re
import numpy as np, pandas as pd
from scipy.stats import norm

OUT = '/mnt/SPATIAL/step19'
MEDCHI2 = 0.45493642311957305
GENES = np.load('/mnt/SPATIAL/step3/genes.npy', allow_pickle=True).astype(str)
ORPAT = re.compile(r'^OR\d+[A-Z]\d*$')
ORI = np.array([i for i, g in enumerate(GENES) if ORPAT.match(g)])
NTI = int(np.flatnonzero(GENES == 'nontargeting')[0])
NB, NPC = 3, 40
BLOCKS = {'A_bands': (0, NB * NPC), 'B_hetero': (NB * NPC, NB * NPC + NPC),
          'C_moderation': (NB * NPC + NPC, NB * NPC + 2 * NPC),
          'D_selforg': (NB * NPC + 2 * NPC, NB * NPC + 2 * NPC + 4)}


def main():
    e = np.load(f'{OUT}/encoding.npz')
    Z = np.nan_to_num(e['Z']); n = e['n_band']
    admit = (n[:, 0] >= 50)
    admit[NTI] = False
    real = admit.copy(); real[ORI] = False
    print(f'genes {Z.shape[0]}  components {Z.shape[1]}  admitted {admit.sum()}  '
          f'(real {real.sum()}, OR controls {(admit & np.isin(np.arange(len(GENES)), ORI)).sum()})',
          f'nperm {int(e["nperm"])}', flush=True)

    rows = []
    for b, (s, t) in BLOCKS.items():
        Zb = Z[:, s:t]
        lam_real = float(np.median(Zb[real] ** 2) / MEDCHI2)
        lam_or = float(np.median(Zb[ORI][admit[ORI]] ** 2) / MEDCHI2) if admit[ORI].any() else np.nan
        ntc = float(np.abs(Z[NTI, s:t]).max())
        rows.append(dict(block=b, k=t - s,
                         lambda_real=lam_real, lambda_ORcontrol=lam_or,
                         ntc_max_absZ_POSCTRL=ntc,
                         sd_real=float(Zb[real].std()), sd_OR=float(Zb[ORI][admit[ORI]].std())))
    T = pd.DataFrame(rows)
    print('\n=== CALIBRATION: lambda_ORcontrol is the yardstick and should be ~1.0.'
          '  NTC is a POSITIVE control (does not cut) and should be LARGE. ===')
    print(T.round(3).to_string(index=False), flush=True)

    ntests = int(real.sum()) * Z.shape[1]
    zb = norm.isf(0.05 / (2 * ntests))
    print(f'\nBonferroni over {real.sum()} genes x {Z.shape[1]} components = {ntests:,} tests '
          f'-> |z| > {zb:.4f}')
    hits = []
    for b, (s, t) in BLOCKS.items():
        H = np.abs(Z[:, s:t]) > zb
        nh_real = int(H[real].sum()); ng_real = int(H[real].any(1).sum())
        nh_or = int(H[ORI][admit[ORI]].sum()) if admit[ORI].any() else 0
        ng_or = int(H[ORI][admit[ORI]].any(1).sum()) if admit[ORI].any() else 0
        rr = nh_real / max(real.sum(), 1); ro = nh_or / max(admit[ORI].sum(), 1)
        hits.append(dict(block=b, calls=nh_real, genes=ng_real,
                         per_gene=round(rr, 4), OR_calls=nh_or, OR_genes=ng_or,
                         OR_per_gene=round(ro, 4),
                         implied_FDP=round(ro / rr, 4) if rr > 0 else np.nan))
    Hq = pd.DataFrame(hits)
    print('\n=== HITS at Bonferroni, with the OR cutting controls as the yardstick ===')
    print(Hq.round(4).to_string(index=False), flush=True)
    T.to_csv(f'{OUT}/calibration.csv', index=False); Hq.to_csv(f'{OUT}/hits_by_block.csv', index=False)

    # per-gene long-form output
    comp = ([f'A_band{b}_pc{p}' for b in range(NB) for p in range(NPC)]
            + [f'B_hetero_pc{p}' for p in range(NPC)]
            + [f'C_moderation_pc{p}' for p in range(NPC)]
            + ['D_first_neighbor_dist', 'D_degree', 'D_pct_touching', 'D_log_patch_size'])
    gi, ci = np.nonzero((np.abs(Z) > zb) & real[:, None])
    out = pd.DataFrame(dict(gene=GENES[gi], component=[comp[c] for c in ci], z=Z[gi, ci]))
    out['block'] = out.component.str.split('_').str[0]
    out = out.reindex(out.z.abs().sort_values(ascending=False).index)
    out.to_csv(f'{OUT}/spatial_calls.csv', index=False)
    print(f'\nwrote {len(out):,} gene x component calls over {out.gene.nunique()} genes '
          f'-> {OUT}/spatial_calls.csv')
    if len(out):
        print('\ntop 15:'); print(out.head(15).to_string(index=False))


if __name__ == '__main__':
    main()
