# OPSpatial vNext — estimand, objective, assumptions, inference

*This document describes the vNext prototype only. The shipped Step 19 / Step 20 pipeline is
unchanged and remains exactly reproducible; see [FRAMEWORK.md](FRAMEWORK.md),
[ENCODER.md](ENCODER.md), [PARAMETERS.md](PARAMETERS.md). Measured results are in
[VNEXT_RESULTS.md](VNEXT_RESULTS.md).*

---

## 0. What problem this addresses

OPSpatial asks whether perturbing gene *g* changes the cells around it. The identifying obstacle is
**clonal expansion**: a donor's siblings sit adjacent to it, so a neighbourhood model can read the
recipient's own genotype off its neighbourhood and rebuild the cell-autonomous channel. The shipped
pipeline handles this conservatively — drop every same-guide pair, permute whole clone patches — and
calibrates well. vNext addresses four structural limits that remain.

| # | limit in the shipped pipeline | vNext response |
|---|---|---|
| 1 | The autonomous mean is removed **in sample** (`GM.npy`, built over all wells at `s12_feat.py:117-119`, subtracted at `s20_model.py:60`) | Cross-fitted removal on held-out plates (§2) |
| 2 | Clone handling is all-or-nothing: every same-guide pair dropped (`s19_pairs.py:51`) | Continuous independent-founder weight `q_ij` (§3) |
| 3 | The estimator is **marginal**, gene by gene (`s20_model.py:116`), so co-exposure is never deconfounded | Joint model over all (gene, band) columns (§4) |
| 4 | The phenotype is **already conditioned on post-treatment geometry** (`s12_feat.py:18,60-68`) | `X40_total`, an unconditioned outcome (§1) |

Limit 4 is the one with the largest interpretive consequence and is treated first.

---

## 1. Two outcome representations, and what each identifies

`s12_feat.py` residualises every feature on `cell_first_neighbor_distance`,
`cell_second_neighbor_distance`, `cell_number_neighbors_1`, `cell_percent_touching_1` and their
squares. These are **endpoint** quantities: a perturbation that changes how cells pack changes them.

`FRAMEWORK.md` reads this as a feature — "β on the phenotype has always been τ_direct, the mechanical
path was already conditioned out". Under potential outcomes that reading does not hold. Regressing
the outcome on a **post-treatment mediator** does not identify a direct effect; it yields a
conditional contrast, and conditioning on a collider-adjacent variable can induce association
where none exists. The shipped headline is therefore the **conditional** analysis.

vNext defines two representations and never conflates them.

### `X40_total` — primary

1. **Cell-intrinsic features only.** Of the 148 raw features, the 10 coordinate-derived
   neighbourhood columns are excluded from the PCA entirely and retained as *geometry outcomes*:
   `{nucleus,cell}_{number_neighbors_1, percent_touching_1, first_neighbor_distance,
   second_neighbor_distance, angle_between_neighbors}`. One further feature
   (`nucleus_euler_number`) is exactly constant in this dataset and is dropped, leaving **137**.
2. **Winsorised** at frozen 0.1 / 99.9 percentile limits.
3. **No regression of phenotype on endpoint geometry or local density.**
4. **Technical correction only**: per-tile offsets and the cubic acquisition-position (radial)
   basis.
5. **Every frozen transform** — winsor limits, per-feature scale, radial coefficients, PCA loadings
   — is estimated on the designated training plates (`SPLIT == 0`, LaC024A–D) and frozen before it
   touches a held-out plate. PCs are never re-fit per fold.
6. **Matched comparison on identical axes**: the geometry-conditioned features are projected
   through the *same* loadings as `X40_cond_proj`, so total-versus-conditioned is not confounded
   with a change of basis.

### `X40` — geometry-conditioned sensitivity branch

The shipped representation, untouched.

### Interpretation, which is carried into every results table

* **`X40_total` effects are the total neighbourhood consequence** — signalling, crowding, migration
  and altered local composition together. This is a well-defined causal contrast under the
  randomized assignment.
* **`X40` effects are conditional / non-mechanical spatial responses only.** They are *not*
  identified causal direct effects, and no mediation claim is made from them.

Per-tile offsets are the one unavoidable within-unit centring — a tile exists in exactly one fold,
so its offset cannot be estimated out of fold. This is stated rather than hidden, and a
controls-only tile-offset variant is available as a sensitivity check.

---

## 2. Cross-fitted autonomous residualisation

For cell *i* with feature vector `X_i`, own guide `Z_i` and technical covariates `C_i`:

```
R_i = X_i − m̂^(−fold)(Z_i, C_i)
```

* **Folds are whole plates** (8, leave-one-plate-out). Never cells, never patches. A clone patch
  lives in exactly one well and therefore exactly one plate, so **no fold boundary can split a
  clone** — verified in `tests/test_vnext.py::test_patch_never_spans_a_fold`, together with
  `BLOCK` ids never straddling wells.
* `m̂` is a two-level empirical-Bayes mean, global → gene → guide, with weights `n/(n+κ)` and
  κ **predeclared** (50 / 50), never tuned against any downstream outcome. Guides with few
  out-of-fold cells fall back toward their gene; genes with few cells fall back toward the global
  mean.
* **Only recipient-level and technical information may enter `m̂`.** No neighbour phenotype and no
  neighbour perturbation label. This is what keeps `R` a legitimate outcome for the spatial model
  rather than a partially-fitted one.
* Out-of-fold residuals and fold metadata are written to disk together, and `vn_common.load_resid`
  **refuses** to load a residual file lacking fold metadata, or an in-sample residual that was not
  explicitly opted into. A later stage cannot silently substitute an in-sample residual.

Comparison arms: cross-fitted guide-level (primary), in-sample guide-level (what the baseline does),
and no autonomous removal at all.

---

## 3. Clone-adaptive independent-founder weights

`q_ij` estimates P(*i* and *j* derive from independent founders).

```
same clone patch                  → q = 0    known common founder
different patch, different guide  → q = 1    cannot be clonal
different patch, same guide       → q = q_s  estimated per stratum
```

Built from the **pre-exclusion candidate graph** (`step14/base`), deliberately not from
`step19/pairs`, which has already removed every same-guide edge — exactly the population `q` must be
estimated on. Self-edges are asserted absent.

### Two nulls, for two different questions

This distinction is load-bearing and getting it wrong produces a meaningless statistic.

| null | what it permutes | preserves clones? | answers |
|---|---|---|---|
| **cell-level** | guide labels across cells within tile | no — breaks them | *is this culture clonal at all* |
| **patch-level** | patch → guide within tile | yes | *is this between-patch same-guide edge chance, or one clone the patch-finder split* |

The patch-level null **cannot** measure clonality: it preserves clones by construction, so
within-patch edges stay same-guide in every draw and the fold enrichment is ≈ 1 by arithmetic rather
than by biology.

The adaptive estimator uses the patch-level null:

```
q_s = clip( E_null[same-guide between-patch edges | s] / Obs[same-guide between-patch edges | s], 0, 1 )
```

stratified by (band, clone-component-size bin), with pseudo-count shrinkage toward the band-level
estimate for thin strata. **No phenotype is used anywhere in estimating `q`** — it is a property of
the assignment mechanism and the graph only.

### Well-mixed diagnostic

Uses the cell-level null, and is an **effect-size** rule, not a p-value: with ~2×10⁸ edges every
enrichment is significant. It is reported, never used to silently switch regime.

### A structural degeneracy that must be reported

The patch link radius is 15.9375 µm; band 0 runs to 15.94 µm. A same-guide **contact** edge is
therefore within-patch *by construction*, and the between-patch same-guide population at contact
range is empty. `hard_clone` and `adaptive` agree exactly at contact range, and `q` for band 0 is
meaningless. The diagnostic flags this rather than reporting a spurious ratio.

### Framing, honestly

`q` is used as a **weight** on an edge, which is not the same as marginalising over founder
identity. The estimand is best read as a partial-interference / inverse-probability weighted
contrast. Hard-clone and adaptive are both carried as sensitivity analyses; the adaptive posterior
is not asserted to be ground truth.

---

## 4. The joint exposure-response model

```
E_igb = Σ_{j≠i}  q_ij · K_b(d_ij) · 1[gene(j) = g]
```

three bands in microns (0–15.94 / 15.94–23.90 / 23.90–31.87), unchanged from the baseline.
P = 5050 genes × 3 bands = **15,150 columns**.

```
R_i = Σ_(g,b) Ẽ_igb τ_gb + nuisance(deg_ib) + block FE + ε_i

L = Σ_i Huber(R_i − R̂_i) + λ_ridge‖τ‖² + λ_range Σ_(g,b) ‖τ_{g,b+1} − τ_{g,b}‖²
```

* **Why joint.** The baseline neighbour mean gives a recipient touched by genes *g₁* and *g₂* fully
  to both, so correlated donors borrow each other's effect. Solving all columns simultaneously
  attributes each recipient's residual once.
* **The range penalty** encodes the one physical assertion made: a real contact effect should vary
  smoothly across the three bands. It is a shrinkage prior, not a constraint.
* **The degree nuisance is unpenalized**, so "this cell has many neighbours" is never absorbed into
  "this cell has many gene-*g* neighbours". This matters far more than it sounds: see
  VNEXT_RESULTS.md, where local density explains ~500× more held-out variance than gene composition.
* **Geometry stays a separate outcome**, never silently eliminated.

### Sparsity and block centring

E is never materialised dense (30.6 M × 15,150 × 3). It is held per well as CSR with ~3.8 nonzeros
per row. Block fixed effects are partialled out (Frisch-Waugh) using two identities, so sparsity
survives:

```
Ẽᵀ Ẽ  =  EᵀE − Σ_t (1/n_t) S_t S_tᵀ
Ẽᵀ R̃  =  Eᵀ R̃                       (within-block residuals sum to zero)
```

The second is exact and is why the score needs no exposure-side correction at all. Both are unit
tested.

### Model selection

λ is chosen by **predictive SSE on held-out plates**, computed from sufficient statistics alone. It
never sees CORUM, STRING, the OR controls, or any downstream outcome. The grid is predeclared; the
first pass hit its boundary and was widened once, before any downstream outcome was examined, and
both passes are recorded.

---

## 5. Inference

Design-based, exactly as the baseline. Coordinates, the graph, clone-patch membership, the weights
`q`, the recipient residuals and every covariate are **frozen**; only donor patch → gene labels are
permuted, as whole units, within design blocks. Nothing about the outcome moves.

| null | stratum | seed |
|---|---|---|
| block | tile | 21100 |
| fitness-stratified | tile × gene cell-count quartile | 21200 |

Seeds are disjoint from the baseline's (19000 / 20000 / 20100) so a vNext draw can never be
confused with or overwrite a baseline artefact.

### Exact vs approximate

* **Marginal estimator — EXACT.** A draw is a re-aggregation of per-patch sufficient statistics
  `U[patch, band, channel]`, the same trick the baseline uses, extended to the block-centred score.
  A full 11.47 M-patch aggregation takes 0.5 s.
* **Joint estimator — APPROXIMATE.** The information matrix `A = G + penalties` is frozen at its
  observed value and only the score is recomputed. This is a score test studentised by an observed
  information, **not** the permutation distribution of the refitted estimator. It is labelled
  approximate in every output file and table, and `vn_validate.py` compares it against genuine full
  refits that re-accumulate `G(π)` under permuted labels.

Monte-Carlo uncertainty on every *z* from a finite draw count is recorded as `mc_se`.

### The specification test

The three bands form a nested hierarchy (own-treatment ⊂ contact ⊂ +near ⊂ all). A real contact
effect must **weaken** across bands while neighbour count rises; a technical gradient or residual
spatial autocorrelation must strengthen. That is a *directional* restriction, which is what the
exposure-mapping impossibility result leaves available. It is reported as a specification test, not
as proof that the exposure mapping is correct.

---

## 6. Signatures and downstream evaluation

| | |
|---|---|
| `A_g` | autonomous signature — the existing Cell Painting profile |
| `S_g` | spatial signature — τ over bands × phenotype channels |
| `O_g` | clone organisation / fitness / geometry — kept **separate** |
| `S⊥_g` | `S_g − Ê[S_g │ A_g, coverage, fitness, clone size, clonality enrichment]` |

Arms evaluated: **A, S, A+S, S⊥, A+S⊥, A+O, A+S+O**.

Safeguards, all of which the shipped evaluation lacks:

* **Complex-disjoint folds.** A CORUM complex lies wholly within one fold. Gene-disjoint splitting
  alone is insufficient: it puts the two halves of a complex in different folds and makes the fold
  boundary itself informative.
* `S⊥` is fitted on **training genes only** inside each fold and applied to held-out genes.
* Feature scaling and the co-embedding weight are tuned **inside training folds only**.
* Identical preprocessing and identical similarity for every arm.
* Bootstrap at the **query-gene** level, never the pair level — pair-level resampling treats the
  many pairs a hub gene contributes as independent and collapses the standard error.
* A separate pair-classification AUC with **degree-matched negatives**, because raw retrieval
  rewards simply ranking hub genes highly.
* Funk is run and **frozen** before PERISCOPE is touched.

### How to read the outcome

| pattern | conclusion |
|---|---|
| A+S > A, A+S⊥ ≈ A | spatial analysis measures the autonomous axes **better**; it adds no new ones |
| A+S⊥ > A held out | spatial functional information not linearly explained by autonomous features |
| gain on one dataset, loss on the other | dataset-contingent augmentation, not an encoder property |

A positive CORUM result is **not** causal validation.

---

## 7. Causal grading

Every result table carries one of:

| grade | requires |
|---|---|
| causal spillover | randomized assignment **and** a pre-treatment or demonstrably treatment-invariant graph |
| **design-calibrated spatial response** | randomized assignment, endpoint coordinates possibly affected by perturbation or clonal growth |
| adjusted spatial association | assignment/exposure mechanism inadequately known |
| not identifiable | inadequate overlap or no independent donor–recipient contrasts |

**Endpoint OPS datasets default to "design-calibrated spatial response."** The neighbour's genotype
is randomized by transduction and seeding, but the coordinates are measured at endpoint and the
graph is itself affected by the perturbations. The stronger grade is not claimed.

Phenotype-versus-geometry remains a **decomposition or bound**. Residualising phenotype on geometry
does not identify mediation, and vNext makes no such claim.

---

## 8. Reproducing

```bash
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
cd vnext

$PY run_tests.py                                    # 19 unit tests
$PY vn_sim.py --bench /mnt/SPATIAL/vnext/sim        # synthetic benchmark, known ground truth

$PY vn_pheno.py limits 12 && $PY vn_pheno.py basis 12 && $PY vn_pheno.py apply 12
$PY vn_resid.py xfit total 12
$PY vn_q.py 20 12
for m in hard_clone known_lineage adaptive; do $PY vn_exposure.py $m 12; done

$PY vn_joint.py accumulate hard_clone /mnt/SPATIAL/vnext/resid '' tile all
$PY vn_joint.py accumulate hard_clone /mnt/SPATIAL/vnext/resid _train  tile train
$PY vn_joint.py accumulate hard_clone /mnt/SPATIAL/vnext/resid _report tile report
$PY vn_joint.py select hard_clone                   # held-out-plate lambda selection

$PY vn_perm.py run hard_clone marginal block      100
$PY vn_perm.py run hard_clone marginal stratified 100
$PY vn_perm.py run hard_clone joint    block      100 '' 3.0 0.1
$PY vn_validate.py hard_clone 8 20                  # score approximation vs full refits

$PY vn_stats.py /mnt/SPATIAL/vnext/perm/hard_clone_marginal_block.npz
$PY vn_eval.py  /mnt/SPATIAL/vnext/perm/hard_clone_marginal_block.npz
./run_ablations.sh
```

CPU only; no GPU is used anywhere. Peak memory ~10 GB.
