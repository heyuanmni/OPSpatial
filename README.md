# OPSpatial

**Spatial phenotype analysis for optical pooled screens.**

Takes a cell × feature table and a cell coordinate table. Returns one spatial feature vector per
perturbation, every component z-scored against a clonality-aware permutation null, so the encoding
is natively testable. Then decomposes each effect into a direct and a mechanical (crowding) path.

Validated on three screens, two cell lines, two imaging panels, with **zero parameter changes**
between datasets — radii are specified in microns and converted per dataset; only the phenotype PCA
is re-fit.

**Replication reference (all parameters, methods, results and limitations):**
https://claude.ai/artifact/RPZbBdsZ48A9xW71SQMGP1

---

## What this answers

1. **Does perturbing gene *g* change its neighbours?** — β, tested per gene with a control-validated
   error rate.
2. **Is that change mechanical (the cells simply moved) or not?** — the β_pheno / β_geom split.
3. **Does it change the neighbourhood's *variability*, not just its mean?** — δ.
4. **Do the spatial features improve functional clustering?** — answered, and the honest answer is
   *only sometimes*; see [Ask 1 below](#ask-1-functional-clustering--does-not-transfer).

## The headline results

### Calibration holds everywhere (this is the deliverable)

Genomic-control λ against olfactory-receptor cutting controls, target 1.0, Bonferroni |z| > 5.469:

| block | λ_OR unstratified | λ_OR fitness-stratified | genes called | **OR control calls** |
|---|---|---|---|---|
| **β_pheno** (direct effect) | 1.033 | **1.057** | 193 | **0** |
| β_geom (mechanical path) | 2.268 | **1.825** | 225 | 2 |
| **δ_pheno** (dispersion) | 0.868 | **0.845** | 62 | **0** |
| δ_geom | 1.541 | 1.622 | 5 | 0 |
| **γ_pheno** (moderation) | 1.114 | **1.073** | 237 | **0** |

Every phenotype channel calibrates at λ ≈ 1 with **zero cutting-control calls**, and is unmoved by
switching nulls. That is what lets a user write "gene X shows spatial pattern Y at z = …" with a
measured error rate rather than an assumed one.

Across datasets, same encoder, no retuning:

| dataset | genes | OR controls | λ_A | λ_B | λ_C | λ_D |
|---|---|---|---|---|---|---|
| Funk HeLa | 5,021 | 28 | 1.043 | 0.877 | 1.105 | 4.235 |
| PERISCOPE HeLa | 20,027 | 382 | 1.127 | 1.071 | 1.027 | 1.771 |
| PERISCOPE A549 | 19,809 | 382 | 1.134 | 1.035 | 1.087 | 1.665 |

### The mediation split, and its honest bound

| | GC-deflated null | fitness-stratified null |
|---|---|---|
| β_pheno significant | 213 | 193 |
| …β_geom also significant (**mechanical**) | 58 | **107** |
| …β_geom ≈ 0 (**no mechanical path**) | **155** | **86** |

Neither number is the answer. Genomic-control deflation is conservative for calling something
mechanical, so 155 is an **upper** bound. But β_geom remains inflated at λ_OR = 1.83 even after
stratification, so its threshold is anti-conservative and 86 is a **lower** bound.

> **The non-mechanical set is bounded between 86 and 155.** It cannot be pinned tighter without a
> geometry null that actually calibrates.

**75 genes are classified signalling under both nulls** (`results/funk/signalling_robust.csv`).
That is the number to report.

| gene | β_pheno | β_geom | δ_pheno |
|---|---|---|---|
| KCTD10 | 14.56 | 3.72 | 10.94 |
| CUL3 | 14.41 | 3.38 | 8.17 |
| CFL1 | 14.36 | 3.35 | 8.90 |
| PSMC6 | 13.99 | 3.44 | 8.16 |
| ARIH1 | 11.04 | **1.34** | 5.28 |
| ATP2A2 | 6.16 | 3.60 | 2.63 |

The split is mechanistically coherent, which is the main evidence it measures what it claims.
**Mechanical under both nulls**: ITGAV (β_geom 15.41), DNM2 (13.80), ITGB5 (12.60), TLN1 (11.48),
RBX1 (9.87), RRM1 (15.09) — integrins, talin, dynamin, i.e. exactly the genes whose loss should
physically rearrange neighbours. **KCTD10** is the strongest single case: largest β_pheno/β_geom
ratio among high-effect genes and the largest dispersion term of any gene, and it is the CUL3
substrate adaptor for RhoB, with CUL3 itself classifying identically.

**Three genes flip to mechanical under the stricter null**: CAPZB (β_geom 4.13 → 5.94), ATP2C1
(4.05 → 7.23), PAK2 (5.25 → 7.94). All three sat just below the old threshold. The stratified null
is better calibrated, so the flip is **evidence against them**.

### Clonality is the identifying assumption, not a nuisance

The natural experiment needs the neighbour's genotype to be as-if randomized. Clonal outgrowth
breaks that, and it is not a small effect:

| dataset | same-guide contact edges | fold over permutation null |
|---|---|---|
| Funk | **27.9 %** | **54×** |
| PERISCOPE | **45.9 %** | **765×** |

Roughly half the contact graph of a genome-wide screen is clonal.

The design is **cluster-robust, not cluster-collapsed**: every non-same-guide pair enters the
estimator (local dose preserved as data), and the patch label decides *only* what gets swapped in
the permutation. Deduplicating to one cell per alter patch — the obvious fix, and what an earlier
version did — discards real exposure.

**Post-mitotic cells need no separate pipeline.** With no outgrowth, connected components of
same-guide cells within contact range are singletons, patch permutation degrades to cell
permutation, and the effective sample size rises to ~n cells. Clonality is *measured* every time
(the fold enrichment above), never assumed. *Not yet validated on real post-mitotic data — no such
OPS dataset was available, so the `fold ≈ 1` branch has been reasoned about, not exercised.*

### Ask 1: functional clustering — does not transfer

On Funk, co-embedding CP + spatial at w = 0.20 beats CP alone at every K (ARI 0.2309 vs 0.2029,
+13.8 % relative), and retrieval improves significantly on 8 of 9 CORUM/STRING priors.

**On PERISCOPE the same encoder and the same nine priors significantly *hurt* on 7 of 9**, including
the experimental-evidence channel. The cause is measurable rather than speculative: PERISCOPE's CP
baseline is 0.0336 against Funk's 0.1063 on the same prior — a 3× weaker cell-autonomous signal,
from ~245 cells per guide versus ~1,500. Spatial-only sits at 2–5× the permutation floor there
against Funk's 16×.

**Do not ship the co-embedding as a default.** The gain is contingent on cells-per-guide, not a
property of the encoder. Any use of it needs the permutation floor and the CP baseline checked on
the dataset at hand first.

Also measured, and it constrains the claim further: cross-fitted residualisation shows CP explains
only 9–40 % of the spatial *variance*, yet removing that fraction destroys essentially all of the
retrieval signal (all-spatial mAP 0.0709 → 0.0067, floor 0.0041). **The encoding contains no
functional axes CP does not already have.** The co-embedding gain is the same axes measured better.

---

## Replication

### Requirements

```
python 3.11+, numpy 2.4.6, scipy, pyarrow 25.0.1, pandas
umap-learn, scikit-learn      # only for s19_umap.py
```

CPU only. No GPU is used anywhere. Peak memory ~11 GB; the per-patch sufficient-statistic caches are
11.8 GB and 12.5 GB on disk.

### Paths

Every script carries absolute paths from the machine it ran on (`/mnt/SPATIAL/...`,
`/mnt/PERISCOPE/...`). **They are left exactly as they ran** — the code in `pipeline/` is
byte-identical to what produced the numbers above, apart from two `sys.path.insert` lines made
relative so the repo imports out of the box. Edit the path constants at the top of each file;
`docs/PARAMETERS.md` §9 lists every one.

### Order

| # | script | produces |
|---|---|---|
| 1 | `pipeline/s12_feat.py` | per-cell residual features, clone units, DNA gate |
| 2 | `pipeline/s12_patch.py` | clone patches (connected components, contact radius) |
| 3 | `pipeline/s14_base.py` | kNN candidate lists + 8 label-free geometry features |
| 4 | `pipeline/s19_pairs.py` | 138,195,138 (ego, alter) pairs, banded, same-guide excluded |
| 5 | `pipeline/s19_encode.py` | 204-component encoding + 100-draw clone-label null |
| 6 | `pipeline/s19_stats.py` | calibration table, Bonferroni calls |
| 7 | `pipeline/s20_model.py` | the unified 220-component model + mediation channels |
| 8 | `pipeline/s20_strat.py` | fitness-stratified null (reuses cached statistics) |
| 9 | `report_numbers.py` | **every headline number above, from the stored artefacts** |

PERISCOPE arm: `periscope/p_extract_rich.sh` → `p_calib.py` → `p_checks.py` → `p19_prep.py` →
`p19_encode.py` → `p19_eval.py`.

Evaluation: `s19_gt.py` (ground truths) → `s19_eval.py` (retrieval) → `s19_eval2.py`
(residualisation, clustering) → `s19_umap.py`.

### Verifying a replication

`report_numbers.py` regenerates the calibration table, the Bonferroni call counts, the mediation
split under both nulls and the 75-gene robust set directly from `model20.npz` / `model20_strat.npz`.
If it prints the table in this README, the replication is exact.

```
$ python report_numbers.py /mnt/SPATIAL/step20 /mnt/SPATIAL/step3
```

---

## Documents

- **[docs/PARAMETERS.md](docs/PARAMETERS.md)** — every constant that affects a number, with the
  reasoning for each, and the traps that cost real debugging time.
- **[docs/FRAMEWORK.md](docs/FRAMEWORK.md)** — the causal framing: exposure mappings, spillover
  under clustered interference, what the specification-testing impossibility result does and does
  not constrain, and the validation ladder.
- **[docs/ENCODER.md](docs/ENCODER.md)** — the 204-component encoder, block by block, with the
  cross-dataset transfer result in full.

## Results included

| file | contents |
|---|---|
| `results/funk/spatial_calls.csv` | 5,340 gene × component calls over 2,105 genes |
| `results/funk/mediation.csv` | per-gene β_pheno, β_geom, δ, classification |
| `results/funk/signalling_robust.csv` | the 75 genes signalling under both nulls |
| `results/funk/calibration.csv` | λ real / λ OR / NTC positive control, per block |
| `results/funk/hits_by_block.csv` | calls, genes, OR calls, implied FDP |
| `results/funk/eval.json`, `eval2.json` | retrieval and clustering, nine ground truths |
| `results/funk/umap_*.csv`, `umap_clusters.json` | the 8 spatial clusters and their module content |
| `results/periscope/spatial_calls_{HeLa,A549}.csv` | the transfer arm |

The large artefacts (`encoding.npz` 33 MB, `model20*.npz` 36 MB each, the 12 GB sufficient-statistic
caches) are not in git; regenerate them with the pipeline.

---

## Known limitations

Stated plainly, because the calibration claims are only worth what the caveats are.

1. **β_geom does not calibrate.** λ_OR = 1.83 after fitness stratification, down from 2.27 but not
   at 1.0. This is what makes the mediation result a bound rather than a number. Cell count explains
   roughly half the inflation; the fitness proxy conflates growth rate with transduction efficiency
   and death timing, and the geometry channels are heavy-tailed independently of that. δ_geom got
   marginally *worse* under stratification (1.541 → 1.622), which points at the residual being
   distributional rather than confounding.
2. **δ is fitted on the same cells as the mean** — the exact setup the deep-heteroskedastic
   literature names as producing optimistic dispersion estimates. Held-out dispersion fitting is not
   done. No δ claim should go to print before it is.
3. **Mediation is a bound, not proof.** Randomizing the neighbour's genotype does not randomize the
   geometric mediator. This is the argument for an arrayed co-culture arm, which has not been run.
4. **The post-mitotic branch has never been exercised on real data.** No suitable OPS dataset was
   available.
5. **Ask 1 does not transfer** (see above). It is dataset-contingent and must not be a default.
6. **A549 is the only arm with cutting-control calls** (2/7/2 across blocks A/B/C); its B block
   carries a non-trivial FDP. Both HeLa arms are clean.
7. **Effect sizes are small throughout.** The masked-centre classification result that motivated
   parts of this design is AUC 0.516 against a retrained null of 0.4998 — real, controlled, and
   0.516.

## Provenance of literature claims

`docs/FRAMEWORK.md` carries an explicit provenance warning separating claims verified by reading the
source from claims taken from abstracts or search summaries. Two corrections already made there:
the exposure-mapping impossibility result constrains specification *testing* under unrestricted
alternatives, not estimation (and the authors supply a consistent test under restriction); and MISTy
does not prefigure the causal layer, because its juxtaview and paraview predict from neighbours'
*marker expression*, not from randomized treatment. Claims still unverified are marked as such.
