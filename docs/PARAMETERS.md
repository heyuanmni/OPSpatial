# Complete parameter reference

Every constant that affects a number. Grouped by the stage that owns it. Nothing here is tuned per
dataset except where the "transfers?" column says otherwise — that is the point of specifying radii
in microns.

---

## 0. Datasets

| | Funk et al. (primary) | PERISCOPE HeLa | PERISCOPE A549 |
|---|---|---|---|
| cells | 11.5 M kept (patches) | 32.6 M extracted over 18 plates, both lines | |
| genes | 5,072 library / **5,021 testable** | 20,027 | 19,809 |
| OR cutting controls | 28 | 382 | 382 |
| guides | ~20,400 | ~83,500 | ~83,500 |
| cells per guide | ~1,500 | ~245 | ~245 |
| panel | 4-channel (DAPI / γH2AX / phalloidin / tubulin) | 5-channel Cell Painting (DAPI / ConA / Mito / Phalloidin / WGA) | same |
| pixel size | **0.2125 µm/px** (given) | **0.3351 ± 0.0156 µm/px** (calibrated, `p_calib.py`) | same |
| site size | 2,960 px | ~5,470 px | same |
| wells | 46 over 8 plates | — | — |
| plate split | select LaC024A–D; **report** LaC024E/F + LaC025A/B | not split | not split |

PERISCOPE pixel size is calibrated, not given, and the calibration self-validates: the
mapped/full-segmentation 1-NN ratio of 1.241 implies barcode completeness p̂ = **0.649**, beside
Funk's independently measured 0.574. Both within the physically plausible range; 0.3351 is also
within one SD of 0.325, the standard for 20× on a 6.5 µm sCMOS.

**Site key trap.** `Metadata_Foci_site` is the unique plate–well–site key. `Metadata_Foci_site_location`
is only the site *index* and repeats across ~5.9 wells per plate; grouping on it pools six wells into
one pseudo-site, invents cross-well neighbours, and made clonality look ~7× smaller (7 % / 290× rather
than the true 49 % / 918×). Caught only because the implied calibration ratio was physically
impossible.

---

## 1. Phenotype construction — `s12_feat.py`

| parameter | value | note |
|---|---|---|
| `WINSOR` | `1e-3` | clip each feature at per-well 0.1 / 99.9 percentiles, **mandatory** |
| `CTR` | `1480.` | tile centre in px (Funk 2,960 px tiles) |
| tile-demeaning | on | removes p̂, well and plate effects |
| `COVS` | `cell_first_neighbor_distance`, `cell_second_neighbor_distance`, `cell_number_neighbors_1`, `cell_percent_touching_1` | + their squares |
| radial basis | cubic in `r/1000` | `r = hypot(cell_i − CTR, cell_j − CTR)` |
| ridge on design Gram | `1e-6 · I` | |
| features | 148 (extended from 22) | `feats_raw.json` |
| DNA gate | per-well bimodal midpoint on `nucleus_dapi_int`, smoothed histogram, bins `arange(-3, 20.001, 0.1)`, 5-bin box filter; 2n peak searched in (−3, 3), 4n in (4, 14) | `is4n = dna > (m1+m2)/2` |
| α (own-sgRNA global mean) | subtracted later, from `GM.npy` | carries **1.15 %** of cell-level variance |

**Consequence that drives the whole mediation design:** because the phenotype is already residualised
on the ego's own geometry, β measured on the phenotype has *always* been the direct effect τ_direct,
with the mechanical path conditioned out. This was verified by reading `s12_feat.py`, not assumed.

## 2. Clone patches — `s12_patch.py`

| parameter | value |
|---|---|
| `RC` | `75.` px |
| `SPX` | `0.2125` µm/px |
| `RLINK` | `15.9375` µm — **the contact radius** |
| patch definition | connected components of the graph joining same-sgRNA cells within `RLINK`, in the stitched well frame |
| permutation block of a merged patch | the tile holding the most of its cells |
| integrity assertion | every member of a merged unit carries the same sgRNA (checked, 0 violations) |

Merging is a **merge, never a split**: the deposited within-tile unit definition is untouched, and
two tile-keyed units of the same sgRNA in different tiles are joined only when their cells lie within
`RLINK` in the stitched frame. Without this, one physical clone straddling a tile seam counts as two
"independent" units and gets permuted independently, so the null stops reproducing observed clumping.

**Measured clonality** (this is measured, never assumed):

| dataset | same-guide contact edges | fold over permutation null | mean patch size | singletons |
|---|---|---|---|---|
| Funk | **27.9 %** | **54×** | 3.3 | 84 % |
| PERISCOPE | **45.9 %** | **765×** | 1.38 | 71.7 % |

Roughly half the contact graph of a genome-wide screen is clonal. PERISCOPE has many small tight
clones rather than fewer large ones, as expected from 4× the guides at 1/6 the cells each.

## 3. Geometry / node features — `s14_base.py`

| parameter | value |
|---|---|
| `RMAX` | `150.` px = **31.875 µm** — the candidate-list cap |
| `KC` | `24` nearest kept cells |
| `RAD` | `(30., 75., 150.)` px — density radii |

`Z` columns, all label-free:

| idx | quantity | used as |
|---|---|---|
| 0–2 | `log1p` neighbour count at 30 / 75 / 150 px | |
| **3** | 1st-neighbour distance (px, `RMAX` if none) | **geometry channel**, and the moderation covariate `DENS` |
| **4** | 2nd-neighbour distance | **geometry channel** |
| **5** | percent touching | **geometry channel** |
| 6 | radial position within tile (tile-demeaned centre) | |
| **7** | degree within 150 px, capped at `KC` | **geometry channel** |

Only columns `[3, 4, 5, 7]` become outcome channels in Step 20. Column 3 is the density covariate
because Step 1 measured it as the one that matters (r = 0.70 with cell area), not degree.

## 4. Pair layer — `s19_pairs.py`

| parameter | value | transfers? |
|---|---|---|
| `PX_UM` | `0.2125` (Funk) / `0.3351` (PERISCOPE) | **per dataset** |
| `BANDS_UM` | `[(0.0, 15.94), (15.94, 23.90), (23.90, 31.87)]` | **identical physical bands everywhere** |
| in px (Funk) | 0–75 / 75–112 / 112–150 | |
| `RMAX_UM` | `31.87` | must fit inside `s14_base.RMAX` |
| exclusion | **same-GUIDE** neighbours dropped | always, both regimes |
| deduplication | **none** | cluster-robust, not cluster-collapsed |

Bands are in microns so one config transfers across pixel sizes. They must fit **inside**
`s14_base.py`'s `RMAX = 150 px = 31.875 µm`; an earlier definition put band 2 at 31.88–47.81 µm,
entirely past the cap, and it returned exactly zero pairs.

**Same-guide exclusion is not the same thing as patch merging**, and conflating them is what would
force a second pipeline for non-dividing cells:

| | purpose | post-mitotic behaviour |
|---|---|---|
| patch merging | sibling cells are one observation, not N | collapses to identity (every cell its own unit) |
| same-guide exclusion | stops the ego's own perturbation leaking back via a neighbour sharing it | **always on** — nothing to do with division |

Pair counts: keeping every pair raised Funk from 89.4 M (deduplicated) to **138,195,138**. In Funk
deduplication was nearly a no-op (local dose ≥ 2 on 0.0149 % of exposed cells) but in PERISCOPE ~46 %
of contact edges are clonal, so it would have discarded a large fraction of real exposure.

## 5. Encoder — `s19_encode.py` (204 components)

| parameter | value |
|---|---|
| `NPC` | `40` phenotype PCs |
| `NB` | `3` distance bands |
| `DENS_COL` | `3` (1st-neighbour distance) |
| `SELF_COLS` | `[3, 7, 5]` (spacing, capped degree, percent touching) |

| block | dims | what it measures |
|---|---|---|
| **A** neighbour mean × 3 bands | 120 | the neighbour effect **and its range** |
| **B** neighbour SD at contact | 40 | heterogeneity — does the gene make its neighbourhood *more variable*, not merely shifted |
| **C** density-moderation slope | 40 | OLS slope of the gene's own cells' phenotype on local density |
| **D** self-organisation | 4 | spacing, degree, percent touching, `log1p` patch size |

**Block D is patch-weighted, not cell-weighted** — the mean over patches of each patch's own mean.
Cell-weighting put the estimator's unit (the cell) out of step with the permutation's unit (the
patch), so a single large clonal patch dominated the observed value while the null resampled whole
patches: λ_OR reached 3.2–20.7 and `nontargeting` hit z = 74. Patch size is additionally `log1p`'d
because raw patch size is heavy-tailed enough that a 100-draw Gaussian z is not a valid summary.

All sufficient statistics accumulate **per patch**, so a permutation draw is a re-aggregation of
patches into genes rather than a second pass over 138 M pairs. One encode pass: **11.6 s**.

## 6. Unified model — `s20_model.py` (220 components)

```
y_i          = α_g(i) + Σ_j K(d_ij)·β_g(j) + γ_g(i)·c_i + u_p(i) + ε_i
log var(ε_i) = ψ      + Σ_j K(d_ij)·δ_g(j)
```

| parameter | value |
|---|---|
| `NPC` | `40` |
| `NB` | `3` |
| `GEO` | `[3, 4, 5, 7]` → 1st-nn dist, 2nd-nn dist, percent touching, capped degree |
| `NCH` | `44` = 40 α-subtracted phenotype PCs + 4 geometry channels |
| `DENS` | `3` |
| layout | `[β (NB×NCH) | δ (NCH) | γ (NCH)]` = **220** |
| geometry channels | tile-demeaned then standardised to unit SD |

α is estimated first (`GM.npy` projected through `b40.npz`) and **subtracted**, so every neighbour
statistic is a score on the residual — β conditional on the ego's own cell-autonomous effect, which
four separate estimators could not deliver.

## 7. Permutation nulls

| parameter | unstratified (`s20_model.py`) | fitness-stratified (`s20_strat.py`) |
|---|---|---|
| draws | 100 | 100 |
| seed | `20000` | `20100` |
| unit permuted | whole clone patch | whole clone patch |
| stratum | `BLOCK` (tile) | `BLOCK × fitness quartile` |
| fitness proxy | — | total own-cells per gene, `log1p`, quartiles of the non-zero genes |
| strata | — | **235,277** (median 46 patches, 10 singletons) |
| sort key | `stratum·2²² + uniform·2²²`, stable argsort | same |

**There is no explicit reference subtraction.** Permuting patch → gene labels within block contrasts
each gene against a random draw of patches from its own blocks — i.e. against the **average patch**,
which carries a cutting guide and a real knockout. The implicit baseline is a *cutting population*.

Two consequences, both load-bearing:

- `nontargeting` **should** read significant (|z| ≈ 9.15 in block A). NTC guides do not cut, so they
  genuinely differ from a cutting baseline. It is a **positive control**, not drift. An earlier
  version subtracted the NTC row, which forced NTC to zero by construction and re-imposed a
  non-cutting baseline on a cutting screen. Reverted.
- The correct yardstick is the **olfactory-receptor cutting controls** (`^OR\d+[A-Z]\d*$`), which cut
  but hit nothing expressed. Genomic-control λ should sit at 1.0 for them.

## 8. Testing

| parameter | value |
|---|---|
| gene testable if | ≥ **50** contact-band pairs |
| testable genes (Funk) | **5,021** |
| multiplicity | Bonferroni over 5,021 × 220 = 1,104,620 tests |
| threshold | **|z| > 5.469** |
| Step 19 equivalent | 5,021 × 204 = 1,024,284 → |z| > 5.4556 |
| genomic control | `λ = median(z²) / 0.45494` over the OR controls |
| retrieval | cosine similarity, mean average precision, against 9 CORUM/STRING priors |
| retrieval significance | paired bootstrap + Holm |
| clustering | agglomerative, **complete** linkage (average linkage is unstable) |

## 9. Environment

```
python  /home/unix/hni/anaconda3/envs/sentinel/bin/python
numpy   2.4.6
pyarrow 25.0.1     # required for the parquet layer
scipy              # cKDTree, csgraph.connected_components, stats.norm
```

CPU only. No GPU is used anywhere in the shipped pipeline. Peak memory ~11 GB in the encoder's
transpose step; the per-patch sufficient-statistic caches are 11.8 GB (`suff19.npz`) and 12.5 GB
(`suff20.npz`).
