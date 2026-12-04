# Does the SpatialProp-style learned readout add to the autonomous profile?

Scored on 5021 genes, CORUM_filtered mAP, identical preprocessing across arms.

## Spatial-only retrieval

| representation | split-half rel. | lambda1 | raw 202 | best PC | best whitened |
|---|---|---|---|---|---|
| estimator spatial | 0.245 | 5.65 | 0.0339 | 0.0397 | **0.0539** |
| sp SENDER mknn4-gene | 0.835 | 30.28 | 0.0746 | 0.1249 | **0.1358** |
| sp RECEIVED mknn4-gene | 0.087 | 0.30 | 0.0071 | 0.0075 | **0.0074** |
| sp SENDER mknn4-guide | 0.827 | 37.76 | 0.0690 | 0.1414 | **0.1414** |
| sp RECEIVED mknn4-guide | 0.086 | 0.30 | 0.0063 | 0.0067 | **0.0067** |
| sp SENDER delaunay24-gene | 0.837 | 34.84 | 0.0745 | 0.1280 | **0.1322** |
| sp RECEIVED delaunay24-gene | 0.080 | 0.28 | 0.0086 | 0.0124 | **0.0125** |
| NULL rand-MLP(A) | 0.803 | 85.27 | 0.1196 | 0.1226 | **0.1227** |
| NULL rand-LINEAR(A) | 0.843 | 146.86 | 0.1358 | 0.1430 | **0.1382** |

Autonomous reference: raw 0.1305, best PC **0.1649** at rank 40.

## The nonlinearity trap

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

| representation | A | A+S | w | delta | S_perp | r vs estimator |
|---|---|---|---|---|---|---|
| estimator spatial | 0.1649 | 0.1614 | 0.05 | -2.1% | 0.0049 | +1.000 |
| sp SENDER mknn4-gene | 0.1649 | 0.1672 | 0.05 | +1.4% | 0.0441 | +0.489 |
| sp RECEIVED mknn4-gene | 0.1649 | 0.1296 | 0.05 | -21.4% | 0.0047 | -0.173 |
| sp SENDER mknn4-guide | 0.1649 | 0.1649 | 0.05 | +0.0% | 0.0812 | +0.441 |
| sp RECEIVED mknn4-guide | 0.1649 | 0.1459 | 0.05 | -11.5% | 0.0045 | -0.137 |
| sp SENDER delaunay24-gene | 0.1649 | 0.1673 | 0.05 | +1.5% | 0.0408 | +0.521 |
| sp RECEIVED delaunay24-gene | 0.1649 | 0.1513 | 0.05 | -8.2% | 0.0041 | -0.208 |
| NULL rand-MLP(A) | 0.1649 | 0.1573 | 0.05 | -4.6% | 0.0734 | -0.008 |
| NULL rand-LINEAR(A) | 0.1649 | 0.1645 | 0.05 | -0.2% | 0.0039 | -0.009 |

Note: the co-embedding weight w is chosen to MAXIMISE CORUM_filtered over five values, so any
positive delta here is an upper bound, not a clean gain.

## PHATE (CORUM k-NN purity, k=10)

| representation | PHATE purity | full-space purity |
|---|---|---|
| autonomous | 0.0677 | 0.0917 |
| spatial_white | 0.0296 | 0.0345 |
| sp_sender | 0.0870 | 0.1070 |
| sp_received | 0.0039 | 0.0051 |
| auto_plus_sender | 0.0710 | 0.0982 |
| random (chance) | 0.0029 | - |
