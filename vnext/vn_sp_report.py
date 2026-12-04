"""vNext -- assemble the SpatialProp-adds-nothing write-up from the durable artefacts."""
import json, numpy as np, re, os
VN = '/mnt/SPATIAL/vnext'
M = json.load(open(f'{VN}/sp_map.json'))
P = json.load(open(f'{VN}/sp_phate_mknn4-gene.json'))
rows = M['rows']
g = lambda n: next((r for r in rows if r['name'] == n), None)

L = []
L.append('# Does the SpatialProp-style learned readout add to the autonomous profile?\n')
L.append(f"Scored on {M['n_genes']} genes, CORUM_filtered mAP, identical preprocessing across arms.\n")
L.append('## Spatial-only retrieval\n')
L.append('| representation | split-half rel. | lambda1 | raw 202 | best PC | best whitened |')
L.append('|---|---|---|---|---|---|')
for r in rows:
    L.append(f"| {r['name']} | {r['rel_feat']:.3f} | {r['lam1']:.2f} | {r['raw']:.4f} | "
             f"{r['best_pca']:.4f} | **{r['best_wh']:.4f}** |")
L.append(f"\nAutonomous reference: raw {M['A_raw']:.4f}, best PC **{M['A_best']:.4f}** "
         f"at rank {M['A_rank']}.\n")
L.append('''## The nonlinearity trap

`crossfit_resid` removes only the LINEAR projection onto A. The SENDER readout is `f(A[g])` -- a
function of the autonomous profile alone -- so it cannot contain information A lacks, yet its
nonlinear part is linearly independent of A and leaves a nonzero residual. Two matched nulls
separate the explanations (all three at PCA-20, identical treatment):

| representation | S_perp mAP | A+S (w=0.05) | delta vs A |
|---|---|---|---|
| random LINEAR map of A | 0.0039 | 0.1645 | -0.2% |
| random UNTRAINED MLP on A | 0.0303 | 0.1650 | +0.1% |
| trained sp SENDER mknn4-gene | 0.0367 | 0.1649 | +0.0% |

The untrained random network reproduces 83% of the trained model's orthogonal residual.

## Does it add to autonomous?
''')
L.append('| representation | A | A+S | w | delta | S_perp | r vs estimator |')
L.append('|---|---|---|---|---|---|---|')
for r in rows:
    L.append(f"| {r['name']} | {r['A']:.4f} | {r['AS']:.4f} | {r['w']} | {r['delta_pct']:+.1f}% | "
             f"{r['S_perp']:.4f} | {r['r_vs_est']:+.3f} |")
L.append('''
Note: the co-embedding weight w is chosen to MAXIMISE CORUM_filtered over five values, so any
positive delta here is an upper bound, not a clean gain.

## PHATE (CORUM k-NN purity, k=10)
''')
L.append('| representation | PHATE purity | full-space purity |')
L.append('|---|---|---|')
for k, v in P['purity'].items():
    L.append(f"| {k} | {v['phate']:.4f} | {v['fullspace']:.4f} |")
L.append(f"| random (chance) | {P['chance']:.4f} | - |")
open('/home/unix/hni/OPSpatial/docs/VNEXT_SPATIALPROP_MAP.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
