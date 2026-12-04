# Mean, variance, and spatial: what actually carries gene-level information

Every signature in this project up to now has been a MEAN of the per-cell residual `R`:
`A[g]` over the gene's own cells, `S[g]` over cells neighbouring a g-donor. Nothing used
dispersion. This adds the second moment and asks how the three relate.

    D[g, f] = log( var_f of R over gene g's own cells )   OR-referenced, plate-group split

## Symmetric readout first

The additivity comparison had been asymmetric: the spatial arm was whitened by its own noise
covariance (needs a plate-group split-half) while the autonomous arm got PC truncation only,
because no autonomous split-half existed. Built one (`vn_auto_split.py`):

| block | reliability | lambda1 | best PCA | best whitened | gain |
|---|---|---|---|---|---|
| SPATIAL S | 0.260 | 5.65 | 0.0397 | 0.0539 | +35.8% |
| AUTO A_cond | 0.955 | 135.4 | 0.1648 | **0.1830** | +11.1% |
| AUTO A_total | 0.956 | 135.5 | 0.1660 | 0.1827 | +10.1% |

The autonomous bar was understated by 11%. Spatial is 29% of autonomous, not ~33%. Additivity is
unchanged under symmetric treatment: A+S = 0.1793 (-2.0%) for A_cond, 0.1815 (-0.7%) for A_total.

## The three arms

| arm | alone | abundance-controlled | retained |
|---|---|---|---|
| MEAN A | 0.1830 | 0.1741 | 95.1% |
| **DISPERSION D** | **0.1403** | **0.1221** | 87.1% |
| SPATIAL S | 0.0539 | 0.0487 | 90.3% |

Abundance control regresses each feature on `[1, 1/sqrt(n), log n]` across genes -- necessary
because `corr(|log var|, 1/sqrt n) = +0.52` and cells-per-gene tracks essentiality, which clusters
in the CORUM complexes the metric scores. Dispersion survives it.

## Containment

| residualised arm | mAP | % of its own signal left |
|---|---|---|
| S alone | 0.0539 | 100% |
| S \| MEAN | 0.0047 | 8.7% |
| **S \| DISPERSION** | **0.0050** | **9.3%** |
| **S \| MEAN + DISPERSION** | **0.0043** | **8.0%** |
| D alone | 0.1403 | 100% |
| D \| MEAN | 0.0319 | 22.7% |
| **D \| SPATIAL** | **0.0931** | **66.4%** |
| A alone | 0.1830 | 100% |
| A \| DISPERSION | 0.0942 | 51.5% |
| A \| SPATIAL | 0.1400 | 76.5% |

Gene-shuffled noise floor: 0.0043.

**Dispersion annihilates spatial as completely as the mean does (9.3% vs 8.7% left), while spatial
barely dents dispersion (66.4% survives).** That asymmetry identifies spatial as a narrow,
structured projection of the within-guide residual variance -- the component that tracks neighbour
identity -- while dispersion takes that variance wholesale.

`S | MEAN + DISPERSION = 0.0043` is exactly the noise floor: **the spatial signature contains
nothing beyond the first two moments of the per-cell residual distribution.**

## What this changes

Mean and variance are genuinely complementary (A|D retains 51.5%, D|A retains 22.7%), and spatial
is contained inside both. The unused axis in this dataset is not spatial -- it is WITHIN-GUIDE
HETEROGENEITY, which carries ~7x more orthogonal-to-mean signal than the neighbour effect
(D|MEAN = 0.0319 vs S|MEAN = 0.0047) and which no signature in the project has used.

**Caveat:** `D` is computed on the degree-partialled residual, so heterogeneity acting through
local crowding is partly removed before the variance is taken. The mediator argument that applies
to the mean applies with more force to the spread, so 0.1403 is likely a floor.

Artefacts: `auto_split.npz`, `symmetric_map.json`, `dispersion_map.json`, `disp_ncontrol.json`,
`nesting.json`. Scripts: `vn_auto_split.py`, `vn_symmetric_map.py`, `vn_dispersion_map.py`,
`vn_disp_ncontrol.py`, `vn_nesting.py`.
