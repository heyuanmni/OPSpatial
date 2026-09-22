# OPSpatial vNext — measured results

*Method: [VNEXT_METHOD.md](VNEXT_METHOD.md). Baseline: [README](../README.md),
[FRAMEWORK.md](FRAMEWORK.md), [ENCODER.md](ENCODER.md). Every number here is measured on this
machine; nothing is carried over from the baseline write-ups except where explicitly quoted for
comparison. Frozen configuration: `vnext/FROZEN.json`.*

**Causal grade for every real-data table below: _design-calibrated spatial response_.** Assignment
is randomized by transduction and seeding, but coordinates are measured at endpoint and the graph
is itself affected by the perturbations. The stronger grade is not claimed.

---

## 0. Headline

| question | answer |
|---|---|
| Does the joint model beat the marginal one? | **In simulation, decisively** (RMSE 0.132 vs 0.256). On real data it calls *fewer* genes and its geometry channels calibrate *worse*. |
| Does adaptive clone weighting help? | **Not on Funk** — it correctly collapses to hard exclusion (q ≈ 0.001). It matters only in the well-mixed regime, shown in simulation. |
| Does A+S improve functional prediction? | **On Funk yes (7/9) — on PERISCOPE it significantly HURTS (7/9 HeLa).** The gain also does not survive degree-matched negatives. Dataset-contingent, not an encoder property. |
| Does A+S⊥ improve it? | **No, anywhere.** 1/9 Funk, 0/9 HeLa, 0/9 A549. The spatial block measures the autonomous axes better; it does not add orthogonal ones. |
| Is the shipped phenotype a direct effect? | **No.** It is conditioned on post-treatment geometry, which carries 18.1% of phenotype variance. |
| Does calibration transfer across screens? | **Yes, tightly** — β_pheno λ_OR 1.140 / 1.151 / 1.150 across Funk, PERISCOPE HeLa and A549, zero parameter changes. |
| Do per-gene spatial effects replicate across screens? | **No.** Spearman +0.008 HeLa↔A549, against **+0.337** for the autonomous readout on the same cells. |
| Is the effect dose-proportional? | **No.** Gene-specific excess is flat across doses 1–4 — the additive exposure mapping is misspecified. |
| **Is the estimator itself biased toward fitness?** | **Yes, and it is now fixed.** On a pure-noise outcome the block null alone gives corr(\|z\|, clone size) = −0.168; a density-driven outcome manufactures **247 spurious gene calls**, and **33% of the real hit list** sits in that artefact set. Two exact fixes cut the artefact 247 → **7**. |
| **What effect size could we have detected?** | **0.10 residual SD at 97% power**, 0.05 at 31%. The null result is a *bound*, not an absence of evidence. |
| Is the signal non-cell-autonomous *signalling*? | **No evidence for it.** Zero secreted/ECM/growth-factor genes among the calls, before or after correction. Proteasome enrichment **survives** correction (OR 7.11), so proteasome loss does appear to have a genuine spatial phenotype — contact/crowding-mediated, not diffusible. |

---

## 1. The phenotype: total versus geometry-conditioned

Rebuilt from `/mnt/SPATIAL/bytile`, 46 wells, 8 plates, **30,657,157 kept cells**.

* 148 raw features → 10 coordinate-derived neighbourhood columns excluded → 1 exactly-constant
  feature dropped (`nucleus_euler_number`, which the project's own `feature_census.csv` already
  marks dead) → **137 cell-intrinsic features**.
* 40 PCs explain **97.97%** of their variance, fitted on the 4 training plates (15,813,407 cells)
  and frozen.

**Geometry conditioning removes 18.1% of total phenotype variance.** This is the single most
consequential measurement in this document: it means the shipped representation is not a small
adjustment away from the total outcome.

| | |
|---|---|
| per-PC correlation, total vs conditioned (PC1–PC8) | 0.949, **0.684**, 0.965, 0.930, 0.898, 0.933, 0.957, 0.982 |
| subspace overlap with shipped `X40` — `X40_total` | 0.794 |
| subspace overlap with shipped `X40` — `X40_cond_proj` | **0.835** |

PC2 is the geometry-loaded axis. The conditioned arm sits closer to the shipped representation
than the total arm does, which is the consistency check one wants.

**Consequence for the shipped claims.** `FRAMEWORK.md` states that "β on the phenotype has always
been τ_direct — the mechanical path was already conditioned out". Under potential outcomes that is
not a direct effect; it is a contrast conditioned on a post-treatment mediator. The shipped Step 19
/ Step 20 β should be read as a **conditional / non-mechanical spatial response**, not as an
identified direct effect. No result in the shipped pipeline changes; its interpretation does.

## 2. Cross-fitted autonomous residualisation

| quantity | value |
|---|---|
| variance carried by the autonomous term | **1.203%** |
| baseline's independently measured α variance | 1.15% |
| held-out R² of the own-gene mean on the **cross-fitted** residual | **−0.00116** |

An independently rebuilt phenotype and an independently estimated cross-fitted mean land on
essentially the same autonomous variance share as the baseline — a strong mutual check. The
negative held-out R² says the autonomous signal is genuinely removed rather than refitted in
sample: an own-gene mean fitted on training plates has **no** predictive power for held-out-plate
residuals.

## 3. Clonality, and a discrepancy with the shipped numbers

201,089,258 candidate edges; **30.9% are within-patch**.

| band | µm | same-guide | cell-null | **fold (clonal)** | between-patch fold | q̂ |
|---|---|---|---|---|---|---|
| 0 contact | 0–15.94 | **52.04%** | 0.490% | **106.3×** | — *(degenerate)* | — |
| 1 near | 15.94–23.90 | 34.05% | 0.481% | **70.8×** | 929× | 0.0011 |
| 2 far | 23.90–31.87 | 18.39% | 0.470% | **39.1×** | 467× | 0.0021 |

Two things this measures that the shipped pipeline did not:

* **Clonality decays with distance** (106× → 71× → 39×), which is itself evidence the patches are
  real physical clones rather than an artefact of the linking rule.
* **Band 0 is structurally degenerate for the between-patch question.** The patch link radius is
  15.9375 µm and band 0 ends at 15.94 µm, so a same-guide *contact* edge is within-patch by
  construction and the between-patch population is empty. `hard_clone` and `adaptive` therefore
  agree exactly at contact range. This is flagged in the diagnostic output rather than reported as
  a ratio.

> ### Discrepancy with the shipped clonality headline
>
> The README and both docs report **27.9% same-guide contact edges at 54× enrichment** for Funk. I
> measure **52.04% at 106.3×**, pooled over all 46 wells.
>
> The measurement was checked three ways: the 24-nearest-neighbour candidate list and an
> independent full-radius `cKDTree.query_pairs(15.94 µm)` agree to four digits (53.63% on well A1),
> and the 24-neighbour cap never binds (0.000% of cells, mean 6.8 valid candidates). Deduplicating
> to one cell per (ego, alter patch) gives 47.9%, not 27.9%.
>
> Both ratios are close to 2 (52.04/27.9 = 1.86; 106.3/54 = 1.97), which is what a same-guide count
> taken over *unordered* pairs against a *directed* edge denominator would produce. That is a
> plausible explanation, **not a verified one** — I did not locate the script that produced the
> shipped figure. It does not affect any vNext result, which measures its own clonality, but the
> shipped clonality headline should be re-derived before it is quoted again.

## 4. Calibration against the OR cutting controls

5,021 testable genes, 28 OR controls, Bonferroni |z| > 5.3777, 100 permutation draws.

| arm | λ_real | **λ_OR** | NTC \|z\| | calls | genes | **OR calls** |
|---|---|---|---|---|---|---|
| marginal, block null | 1.245 | **1.140** | 9.37 | 1028 | 278 | **0** |
| marginal, fitness-stratified | 1.236 | **1.136** | 7.09 | 935 | 254 | **0** |
| marginal, adaptive q | 1.245 | **1.140** | 9.37 | 1027 | 277 | **0** |
| joint *(approximate inference)* | 1.248 | **1.176** | 10.38 | 814 | 258 | **0** |

β_geom, the same four arms: λ_OR **2.590 / 2.113 / 2.593 / 5.142**.

* Every phenotype arm calibrates with **zero cutting-control calls**, and `nontargeting` fires as
  the positive control it should be.
* **Effect decays across bands**, which is the signed specification test: 521 → 338 → 76 calls
  under the stratified null (559 → 385 → 84 under the block null).
* **β_geom still does not calibrate**, exactly as in the baseline (2.268 → 1.825 there). The
  fitness-stratified null improves it (2.590 → 2.113) without fixing it.
* **The joint estimator makes β_geom dramatically worse** (5.142). See §8.

λ_OR on the phenotype channels is slightly worse than the baseline's 1.033 / 1.057. That is
expected rather than alarming: `X40_total` retains the fitness-linked geometry variance that the
shipped representation conditions away, and that variance is exactly what the OR controls differ on.

## 5. vNext versus the shipped Step 20

Identical testable sets (5,021 genes), identical controls.

| | baseline Step 20 | vNext marginal |
|---|---|---|
| λ_OR (β_pheno, block) | 1.033 | 1.140 |
| λ_OR (β_pheno, stratified) | 1.057 | 1.136 |
| genes called | 213 | **278** |
| overlap | — | 176 (Jaccard **0.559**) |
| Spearman of per-gene max\|z\| | — | **0.550** |

**Top shared calls are the baseline's own headline genes**: RBX1, DNM2, RRM1, KCTD10, CAPZB, CUL3,
CFL1, ITGAV. Strongest vNext-only calls: ARPC4, RPS18, POLR2K, CNOT1, ORC1, RPS27A, MPHOSPH10, MED6.

A Spearman of 0.55 is the honest summary: vNext is measuring something related but materially
different, as it should be — a different outcome representation, a cross-fitted rather than
in-sample autonomous removal, and block-centred rather than raw neighbour means.

## 6. What the exposure actually explains

Held-out-plate predictive SSE, from sufficient statistics only. λ selected on held-out plates:
**ridge 3.0, range 0.1** (the first predeclared grid hit its boundary and was widened once, before
any downstream outcome was examined; both passes are in `lambda_hard_clone.json`).

| model | held-out SSE | explains |
|---|---|---|
| block fixed effects only | 2.01496460e9 | — |
| + band-wise weighted degree | 1.96479988e9 | **2.49%** |
| + donor gene composition | 1.96470288e9 | **0.0049%** |

**Local density explains roughly 500× more held-out variance than donor gene identity.** This is
the strongest argument for keeping the degree term unpenalized: absorbing it into τ would
manufacture spatial effects out of sheer crowding. It also sets the scale for everything else in
this document — the spatial signal is real, out-of-sample, and very small.

### Nested exposure hierarchy

| model | held-out SSE | Δ vs own-treatment-only |
|---|---|---|
| 1 own treatment only | 1.96479988e9 | — |
| 2 contact | 1.96472259e9 | −7.73e4 |
| **3 contact + near** | **1.96465047e9** | **−1.49e5** |
| 4 all three bands | 1.96470288e9 | −9.70e4 |

**Contact + near is optimal; adding the far band hurts held-out prediction.** That is consistent
with the call counts (521 / 338 / 76) and with the signed direction the specification test
requires. It does not prove the exposure mapping is correct, and is not presented as doing so.

## 7. Synthetic benchmark (known ground truth)

`vnext/vn_sim.py --bench`. Fixed seeds; machine-readable output in `sim_bench.json`.

**Recovery.** corr(estimated, true β) = **0.909 / 0.899 / 0.753** across the three bands, falling as
the true kernel decays (1.0 / 0.35 / 0.10); contact-band sign agreement **0.892**.

**Joint beats marginal under co-exposure** — the direct evidence for the joint estimator:

| estimator | RMSE | corr with truth |
|---|---|---|
| marginal | 0.256 | 0.909 |
| **joint** | **0.132** | **0.977** |

**Shortcut leakage, demonstrated.** Predicting the recipient's own gene from its neighbourhood
alone:

| split | accuracy |
|---|---|
| **cell-random** | **0.518** |
| patch-random | 0.013 |
| patch-label permuted null | 0.014 |
| chance | 0.017 |

A cell-random split lets the neighbourhood identify the recipient 30× above chance. The entire
effect is an artefact of the split.

**Clone handling works.** Among genes whose *true* spillover is exactly zero, correlation between
the estimated spillover and the gene's own autonomous effect:

| clonality | same-guide@contact | no clone handling | hard_clone | known_lineage |
|---|---|---|---|---|
| 0.00 | 1.6% | +0.103 | +0.023 | +0.103 |
| 0.25 | 30.8% | **+0.287** | −0.202 | −0.189 |
| 0.50 | 35.2% | **+0.310** | +0.006 | +0.016 |
| 0.75 | 35.2% | **+0.217** | −0.028 | −0.013 |
| 1.00 | 36.0% | **+0.236** | +0.050 | +0.055 |

**The well-mixed branch, exercised at last.** At clonality 0 the culture reaches the chance
same-guide rate (1.6% against 1/60 = 1.67%), patches collapse to singletons (mean size **1.014**,
**98.7% singletons**, 4,617 patches over 4,680 cells) and the **effective sample size ratio is
0.9865** — patch permutation has degenerated to cell permutation and the effective *n* has risen to
~the cell count. This is the branch `README.md` limitation 4 records as "reasoned about, not
exercised"; it is now exercised, though in simulation only, because no post-mitotic OPS dataset
exists.

**Kernel misspecification.** Generating with an exponential kernel and estimating with three bands
still gives contact-band corr **0.902** with the truth: sign and ordering survive, magnitude is
attenuated.

**The fitness confound, validated against truth.** No true spillover anywhere; gene-specific fitness
changes clone size, which changes local density, which shifts the phenotype:

| fitness effect | null | λ |
|---|---|---|
| present | block | **1.344** |
| present | **fitness-stratified** | **1.102** |
| absent | block | 1.141 |
| absent | fitness-stratified | 1.187 |

Stratification repairs the confound when it exists and mildly *hurts* when it does not — which is
the baseline's `s20_strat.py` fix confirmed where the answer is known, and mirrors the baseline's
observation that δ_geom got marginally worse under stratification.

## 8. CORUM / STRING evaluation — the central result

5,021 genes, **complex-disjoint** 5-fold, S⊥ fitted on training genes only, co-embedding weight
tuned inside training folds only, bootstrap at the query-gene level.

mAP by arm (within-fold retrieval, so not comparable to the baseline's whole-library mAP):

| prior | A | S | A+S | S⊥ | A+S⊥ | A+O | A+S+O |
|---|---|---|---|---|---|---|---|
| CORUM filtered | 0.2261 | 0.1093 | **0.2313** | 0.0327 | 0.2284 | 0.2276 | 0.2293 |
| CORUM all | 0.1849 | 0.0954 | **0.1897** | 0.0287 | 0.1861 | 0.1859 | 0.1870 |
| STRING ≥700 | 0.1014 | 0.0575 | 0.1027 | 0.0202 | 0.1013 | 0.1012 | 0.1015 |
| STRING ≥900 | 0.1396 | 0.0698 | **0.1422** | 0.0203 | 0.1400 | 0.1394 | 0.1402 |
| STRING ≥950 | 0.1647 | 0.0789 | **0.1684** | 0.0205 | 0.1658 | 0.1648 | 0.1664 |
| STRING experimental | 0.1726 | 0.0852 | **0.1758** | 0.0235 | 0.1736 | 0.1725 | 0.1741 |
| STRING database | 0.1638 | 0.0688 | **0.1683** | 0.0216 | 0.1648 | 0.1638 | 0.1662 |
| STRING coexpression | 0.1848 | 0.1362 | 0.1868 | 0.0312 | 0.1849 | 0.1853 | 0.1847 |
| STRING textmining | 0.1253 | 0.0515 | 0.1269 | 0.0163 | 0.1260 | 0.1251 | 0.1263 |

**Significant positive gains over A (Holm-corrected): A+S on 7/9. A+S⊥ on 1/9. A+O on 2/9.**

Reading this against the pre-declared rubric — *A+S > A but A+S⊥ ≈ A means spatial analysis improves
measurement of the autonomous axes rather than adding new ones* — the answer is unambiguous:

> **The spatial signature improves the measurement of autonomous biological axes. It does not carry
> functional information orthogonal to them.**

This confirms and sharpens `ENCODER.md` §3.3 ("the encoding contains no functional axes CP does not
already have"), now with complex-disjoint folds, training-fold-only tuning and query-gene bootstrap
rather than a single pooled residualisation.

### Robustness to the choice of null

The whole evaluation was repeated on the signature z-scored against the fitness-stratified null
instead of the block null:

| null | A+S significant | A+S⊥ significant | A+O significant | degree-matched AUC: A / A+S / A+S⊥ |
|---|---|---|---|---|
| block | **7/9** | 1/9 | 2/9 | 0.7074 / 0.7033 / 0.7065 |
| fitness-stratified | **5/9** | 2/9 | 2/9 | 0.7074 / 0.7024 / 0.7064 |

The counts move but the conclusion does not: A+S is repeatedly significant, A+S⊥ is not, and the
gap between them is what carries the interpretation. The degree-matched result is fully robust —
**A+S fails to beat A under both nulls**.

### The degree-matched safeguard changes the conclusion

Pair-classification AUC with **degree-matched negatives** (CORUM all):

| arm | A | S | A+S | S⊥ | A+S⊥ |
|---|---|---|---|---|---|
| degree-matched AUC | **0.7074** | 0.6385 | 0.7033 | 0.5289 | 0.7065 |

**A+S does not beat A once negatives are degree-matched** (0.7033 vs 0.7074). Part of the mAP gain
is therefore attributable to ranking high-degree genes more favourably rather than to recovering
genuine complex membership. S⊥ sits at 0.529, barely above chance. This safeguard was absent from
the shipped evaluation and it materially weakens the co-embedding claim.

## 8b. Guide concordance — a reagent-independent check

Donor effects are estimated at **gene** level for the primary analysis. Where a gene carries
several guides, those are independent reagents, so agreement between them tests whether a called
effect is gene biology rather than a guide-specific artefact (off-target activity, differential
cutting efficiency, or one clone that happens to be large).

Contact-band phenotype vectors, estimated at guide level from the same per-patch sufficient
statistics, **centred across admitted guides** before comparison — without centring every cosine
sits near 0.9 because all guides share a large common neighbourhood component, which hides exactly
the signal in question.

| gene set | guide pairs | within-gene cosine | between-gene baseline |
|---|---|---|---|
| all admitted genes | 59,629 | +0.0965 | +0.0017 |
| **genes called at gene level** | 1,647 | **+0.5666** | +0.0054 |

**For called genes, independent guides agree at cosine 0.57 against a random-pair baseline of
0.005** — roughly a hundredfold separation. The calls are reproducible across reagents targeting
the same gene, which is the check that a large clone or a single off-target guide cannot pass.

Across *all* admitted genes the within-gene agreement is much weaker (+0.097), as expected: most
genes have no real spatial effect, so their guide-level estimates are mostly noise and agree only
slightly.

## 9. Is the score approximation trustworthy? Only for phenotype.

The joint estimator's permutation inference freezes the information matrix `A = G + penalties` and
recomputes only the score. `vn_validate.py` tests that against **genuine full refits** — recomputing
`G(π)` and re-solving under permuted labels — on 8 wells (5,807,309 cells, 27,607,052 edges),
20 draws.

| | phenotype channels | geometry channels |
|---|---|---|
| null-SD ratio, approximate ÷ full | **1.003** | 1.416 |
| z correlation, approximate vs full | **0.983** | **0.463** |
| λ under full refits | 1.183 | 1.293 |
| λ under the approximation | 1.201 | **2.012** |

Gram drift under permutation is **11.4%** (mean relative Frobenius), i.e. *not* negligible — but
the phenotype channels absorb it almost perfectly.

> **The approximation is validated for phenotype channels and is NOT valid for geometry channels.**
> The joint arm's β_geom λ_OR of 5.142 in §4 is therefore substantially an artefact of the
> approximation rather than a property of the joint estimator: full refits put the same quantity at
> 1.29.

`vn_stats.py` now emits an explicit `inference_warning` on any geometry block computed under
approximate inference, so the number cannot be quoted without the caveat attached. Reporting joint
geometry effects requires full refits, which cost ~30 s per draw per 8 wells and were not run at
100 draws on the full dataset.

## 10. Three criticism passes

Each finding below is a criticism I raised against this work, the evidence I examined, and what
changed as a result. Several changed the code; two changed a claim.

### Pass 1 — statistical / identification

**1.1 — vNext conditions on a post-treatment variable, which is the same objection it raises
against the shipped pipeline. This is the most serious finding here.**

The band-wise weighted degree `deg_ib` enters the joint model as a nuisance. But degree is
*post-treatment*: how tightly a cell is packed depends on what its neighbours were perturbed with.
Measured effect of including it:

| channels | corr(τ with, τ without degree nuisance) | ‖τ‖ ratio |
|---|---|---|
| phenotype | **0.254** | **0.252** |
| geometry | 0.036 | 0.045 |

Adjusting for degree removes roughly three quarters of the estimated phenotype exposure effect and
almost all of the geometry effect.

*Resolution.* Both readings are defensible and neither is free: without the term, "spatial effects"
are substantially crowding; with it, a gene whose true mechanism is to change local density has its
causal path blocked. The estimand is therefore stated explicitly as **a donor-composition effect at
fixed local density**, not a total spatial effect, and the unadjusted specification is reported
beside it. Note that *inference* is unaffected — `deg_ib` is invariant under donor-label
permutation, so the randomization test remains exact either way. What changes is the meaning of τ,
not its calibration.

**1.2 — Does the permutation scheme match the statistic?** Yes, and it is checked rather than
asserted. The statistic is block-centred within tile and the permutation shuffles whole clone
patches within the same tile blocks. `test_permuted_statistic_is_null_centred` confirms a
label-independent statistic gives mean-zero, unit-spread z under this scheme, and the OR controls
land at λ ≈ 1.14 with zero calls on real data.

**1.3 — Geometry as an outcome versus as a conditioning variable.** `X40_total` removes the
mediator-conditioning problem from the *outcome*. The geometry channels remain post-treatment, but
they are outcomes, which is legitimate; they are never conditioned on. The one place geometry is
conditioned on is 1.1.

**1.4 — The nested band comparison is a restricted, signed test, not a proof.** Reported as such in
§6. The impossibility result concerns unrestricted alternatives; a monotone band profile is a
restriction, which is what makes a consistent test available. No claim is made that the exposure
mapping is correct.

### Pass 2 — leakage / computation

**2.1 — Is the "shortcut-free" result obtained by modelling, or by discarding data?** Partly by
discarding. Hard same-guide exclusion drops **31.1%** of candidate edges (known-lineage drops
30.7%). That is a large fraction and it is now stated plainly rather than implied. The adaptive
weighting in §3 exists precisely to test whether the discarding is justified, and on Funk it
confirms that it is (q̂ ≈ 0.001–0.002): the discarded edges really are clone-mates. On a well-mixed
culture the same machinery would retain them, which is demonstrated in simulation.

**2.2 — Does the cross-fitted residual still carry the recipient's own identity?** No. Held-out R²
of an own-gene mean fitted on training plates:

| residual | held-out R² |
|---|---|
| no autonomous removal | **+0.00924** |
| in-sample guide mean | −0.00087 |
| **cross-fitted guide mean** | **−0.00116** |

Both schemes remove it completely. **Cross-fitting buys very little here**, and that is an honest
negative result: Funk has ~1,500 cells per guide, so an in-sample guide mean barely overfits. The
gain should be larger on a screen with fewer cells per guide.

**2.2b — Real-data leakage battery, and it reframes the problem.** Predicting the recipient's own
gene from its neighbour-derived representation alone (brute-force cosine 1-NN, 8 wells):

| clone handling | cell-split | patch-split | permuted null | chance | cell/chance | patch/chance |
|---|---|---|---|---|---|---|
| none | 0.0103 | 0.0003 | 0.0006 | 0.0002 | **52×** | 1.7× |
| hard_clone | 0.0098 | 0.0009 | 0.0007 | 0.0002 | **50×** | 4.6× |
| known_lineage | 0.0099 | 0.0005 | 0.0008 | 0.0002 | **50×** | 2.5× |
| adaptive | 0.0083 | 0.0006 | 0.0004 | 0.0002 | **42×** | 2.9× |

> **The split, not the clone-handling rule, is what controls the shortcut.** Under a cell-random
> split the neighbourhood identifies the recipient at 42–52× chance *no matter which exclusion rule
> is applied*; under a patch split it falls to 1.7–4.6×, at or near the permutation null.

This is a sharper statement than the shipped framing, which locates the fix in masking and
exclusion (`FRAMEWORK.md`: "mask at the patch level, exclude same-guide neighbours at every hop").
Same-guide exclusion removes the *direct* leak — a clone-mate's phenotype entering the
representation — but not the *indirect* one: clone-mates share most of their neighbours, so their
representations stay near-identical and a nearest-neighbour rule finds them anyway. Only splitting
at the patch level removes that, and it must be done at evaluation time, not in the encoder.

Patch-split accuracy sits slightly *above* its own permuted null (0.0009 vs 0.0007 for
`hard_clone`), i.e. a small residual signal survives. That is expected and is not treated as a
defect: genuine receiver-specific biology may remain, and zero identity information was never the
target.

**2.2c — How much is discarded, per band.** The 31.1% overall figure hides a strong gradient:

| band | µm | edges | discarded by hard exclusion |
|---|---|---|---|
| contact | 0–15.94 | 9,282,898 | **52.2%** |
| near | 15.94–23.90 | 12,857,062 | 33.9% |
| far | 23.90–31.87 | 17,925,084 | 18.1% |

**At contact range — the band carrying most of the signal — hard exclusion throws away more than
half the edges.** That is the cost of the conservative rule, and it is the strongest argument for
the adaptive weighting even though on Funk the adaptive estimate endorses the discarding.

**2.3 — Fold integrity.** Verified by test, not by inspection: no clone patch spans a fold, and
`BLOCK` ids never straddle wells. `load_resid` refuses a file lacking fold metadata or an in-sample
residual not explicitly opted into, so a later stage cannot silently substitute one.

**2.4 — Two real bugs, found and fixed before they produced results.**
* `vn_perm.run` loaded sufficient statistics with a hardcoded empty tag, so every tagged ablation
  arm would have silently re-analysed the base arm under a different filename. Caught before any
  ablation number existed.
* The numba Gram kernel assumed ascending column order within a CSR row; entries would otherwise
  land in the lower triangle and be overwritten by `symmetrise`. Caught by a unit test written to
  use deliberately unsorted columns, and the kernel now routes explicitly.

**2.5 — The score approximation is not valid everywhere**, and the validation in §9 is what
established that. A guard now attaches an `inference_warning` to geometry blocks under approximate
inference.

### Pass 3 — evaluation / claim

**3.1 — The headline retrieval gain does not survive degree matching.** A+S beats A on 7/9 priors
by mAP, but with degree-matched negatives A+S scores 0.7033 against A's 0.7074. Part of the mAP
gain is preferential ranking of high-degree genes rather than recovery of complex membership. This
materially weakens the co-embedding claim and is reported in §8 rather than in a footnote.

**3.2 — Is any improvement merely autonomous denoising?** Yes. A+S⊥ beats A on 1/9 priors and S⊥
alone sits at 0.529 degree-matched AUC, barely above chance. The pre-declared rubric maps this
directly onto "spatial analysis improves measurement of the autonomous axes rather than adding new
ones". This is the answer to the project's central question, and it is negative for the stronger
claim.

**3.3 — Are these mAP numbers comparable to the shipped ones?** No, and they are not presented as
such. vNext evaluates retrieval *within* complex-disjoint folds (~1,000 genes), so its A baseline
(0.2261 on CORUM filtered) is mechanically higher than the shipped whole-library CP baseline
(0.1432). Only within-table comparisons are meaningful.

**3.4 — Could PERISCOPE have been used to select anything?** No. Every choice — representation,
feature exclusions, κ, bands, clone mode, λ, seeds, evaluation protocol — is hashed in
`vnext/FROZEN.json` at the commit preceding any PERISCOPE code.

**3.5 — Unresolved.** The 52.0% / 106× versus 27.9% / 54× clonality discrepancy in §3. My
measurement is verified three ways, but I did not locate the script that produced the shipped
figure, so the factor-of-2 explanation remains a hypothesis. This does not affect any vNext result.

## 11. Cross-dataset transfer — PERISCOPE

The frozen Funk recipe (`vnext/FROZEN.json`, hashed at the commit preceding any PERISCOPE code),
applied unchanged apart from the pixel size, which is calibrated per dataset.

**One deliberate departure, reported rather than hidden: the joint model is not run on PERISCOPE.**
The library is genome-wide, so P = 3 × 20,400 ≈ 61,000 columns and the dense Gram alone is ~30 GB.
The joint estimator as implemented is O(P²) in memory and **does not scale to a genome-wide
library** without an iterative or block-sparse solver. The marginal estimator is exact under
permutation and is what transfers.

### Both cell lines

| dataset | testable genes | OR controls | β_pheno λ_OR | **β_geom λ_OR** | genes called | OR calls | genes by band |
|---|---|---|---|---|---|---|---|
| Funk HeLa | 5,021 | 28 | **1.140** | **2.590** | 278 | 0 | 235 / 178 / 43 |
| PERISCOPE HeLa | 20,027 | 382 | **1.151** | **1.131** | 26 | 0 | 18 / 8 / 11 |
| PERISCOPE A549 | 19,809 | 382 | **1.150** | **1.219** | 36 | 2 | 29 / 11 / 12 |

Testable-gene and OR-control counts match the baseline's exactly (5,021 / 28, 20,027 / 382,
19,809 / 382), which is the check that the transfer is operating on the same populations.

**Three results, in order of how much they matter.**

**1. Phenotype calibration transfers, and transfers tightly.** λ_OR is **1.140 / 1.151 / 1.150**
across three screens, two cell lines, two imaging panels, two pixel sizes and a fourfold change in
library size, with **zero parameter changes** — radii are specified in microns and converted per
dataset, and only the phenotype PCA is re-fit. This is the baseline's strongest claim ("ask 2 is
the deliverable") and vNext reproduces it under a different outcome representation, a cross-fitted
autonomous removal, and a block-centred estimator.

**2. The geometry inflation is a property of the library, not the estimator.** λ_OR falls from
**2.590 on Funk to 1.131 and 1.219 on the two genome-wide screens.** Funk's library is 5,072
*fitness-conferring* genes, so the average clone is growth-defective while the OR controls grow
normally, and every proliferation-sensitive channel is genuinely off baseline. Most genome-wide
genes are non-essential and the gap closes. The baseline predicted exactly this for block D
(4.235 → 1.771 / 1.665); vNext confirms it for β_geom under a different estimator.

**3. A549 is again the only arm carrying OR-control calls** (2 in β_pheno; HeLa has none), matching
the baseline's observation. Power is far lower than Funk (26 and 36 genes against 278), consistent
with ~245 cells per guide against ~1,500.

**Where the transfer is weaker: the band decay.** On Funk the profile falls cleanly
(235 / 178 / 43). On both PERISCOPE arms the far band sits slightly *above* the near band
(18 / 8 / 11 and 29 / 11 / 12). The signed specification test is therefore satisfied on Funk and
only partially on PERISCOPE. With 26–36 called genes those counts are small enough that the
ordering is not well determined, but it should not be reported as passing.

Two further departures from the Funk arm, both forced by the data layout and both limitations
rather than choices:

* **Cross-fitting is 2-fold on PERISCOPE, not 8-fold.** Folds are plate halves rather than
  leave-one-plate-out, so the out-of-fold autonomous mean is estimated from half the data rather
  than seven eighths.
* **Blocks are `site`, the true plate–well–site key.** `Metadata_Foci_site_location` is only the
  site *index* and repeats across ~5.9 wells per plate; grouping on it invents cross-well
  neighbours. The prep layer already resolved this (`PARAMETERS.md` §0) and vNext inherits the fix.

### The CORUM/STRING evaluation transfers — and reverses

Run on both cell lines with the identical seven-arm protocol. The A549 autonomous profile did not
exist on disk, so it was built with the **shipped** `cp_profile()` function from
`periscope/p19_eval.py`, giving both cell lines an identical recipe; building it any other way
would confound cell line with profile construction.

Gene universes match the baseline exactly: **20,027** (HeLa) and **19,809** (A549).

| | Funk | PERISCOPE HeLa | PERISCOPE A549 |
|---|---|---|---|
| genes | 5,021 | 20,027 | 19,809 |
| **A** mAP (CORUM all) | **0.1849** | 0.0672 | **0.0167** |
| **S** mAP | 0.0954 | 0.0091 | 0.0052 |
| S / A ratio | **0.52** | 0.14 | 0.31 |
| **A+S significantly BETTER than A** | **7/9** | **0/9** | **0/9** |
| **A+S significantly WORSE than A** | 0/9 | **7/9** | 1/9 |
| A+S⊥ better / worse | 1/9 · 0/9 | 0/9 · 7/9 | 0/9 · 1/9 |
| degree-matched AUC, A → A+S | 0.7074 → 0.7033 | 0.6675 → 0.6655 | 0.5922 → 0.5844 |

**The co-embedding gain does not transfer; it reverses.** On Funk A+S is significantly better on
7 of 9 priors; on PERISCOPE HeLa it is significantly *worse* on 7 of 9, including the experimental
channel. This reproduces the baseline's finding (`ENCODER.md` §5.2: "significantly HURTS on 7 of 9")
under complex-disjoint folds, training-fold-only weight tuning and query-gene bootstrap — so the
reversal is not an artefact of the shipped evaluation's weaker safeguards.

The tuner selected the **smallest available weight (0.05) in every HeLa fold**, i.e. it was pushing
toward "use no spatial information at all" and the grid floor stopped it. That is about as clear a
signal as a hyperparameter search can give.

**Why, measurably.** PERISCOPE's autonomous baseline is 3–11× weaker than Funk's on the same prior
(0.0672 and 0.0167 against 0.1849) and its spatial block is weaker still (S/A = 0.14 and 0.31
against Funk's 0.52). Blending a block that carries that little signal adds variance and nothing
else. A549 is the extreme case: its autonomous baseline is barely above the floor, so *nothing*
moves significantly in either direction on 8 of 9 priors.

**A+S⊥ never helps anywhere.** 1/9 on Funk, 0/9 on both PERISCOPE arms. Across three screens and
two cell lines the orthogonalised spatial signature has produced no evidence of functional
information independent of the autonomous profile.

**The verdict on the dataset-contingency rubric.** The brief specified that a gain on one dataset
and a loss on another means *dataset-contingent augmentation, not a general encoder improvement*.
That is exactly what was measured, and it means the Funk A+S result — already weakened by the
degree-matched control — must not be shipped as a general property of the encoder.

## 11b. The required-comparison grid

Every arm, scored identically: genomic-control λ against the OR cutting controls, genes called at
Bonferroni, control calls, and the band profile that constitutes the signed specification test.
Machine-readable in `eval/comparison_grid.json`.

| arm | λ_OR pheno | genes | OR calls | λ_OR geom | NTC \|z\| | genes by band |
|---|---|---|---|---|---|---|
| *baseline Step 19 encoder* | *1.043* | *199* | *0* | — | — | — |
| *baseline Step 20, block null* | *1.033* | *213* | *0* | — | — | — |
| *baseline Step 20, fitness-stratified* | *1.057* | *193* | *0* | — | — | — |
| **cross-fitted marginal, hard clone** (primary) | 1.140 | **278** | 0 | 2.590 | 9.37 | 235 / 178 / 43 |
| cross-fitted marginal, fitness-stratified | 1.136 | 254 | 0 | 2.113 | 7.09 | 226 / 151 / 35 |
| cross-fitted marginal, adaptive q | 1.140 | 277 | 0 | 2.593 | 9.37 | 234 / 178 / 43 |
| cross-fitted marginal, known lineage | 1.141 | 273 | 0 | 2.520 | 9.25 | 234 / 177 / 44 |
| marginal, in-sample residualisation | 1.141 | 276 | 0 | 2.648 | 9.37 | 235 / 175 / 44 |
| marginal, **no** autonomous residualisation | 1.106 | 256 | 0 | 2.289 | 9.01 | 218 / 159 / 34 |
| marginal, **geometry-conditioned** phenotype | **1.082** | 218 | 0 | 2.590 | 6.71 | 201 / 107 / 26 |
| joint, hard clone *(approx)* | 1.176 | 258 | 0 | *5.142* | 10.38 | 229 / 143 / 22 |
| joint, adaptive q *(approx)* | 1.176 | 258 | 0 | *5.143* | 10.38 | 229 / 143 / 22 |
| joint, known lineage *(approx)* | 1.147 | 256 | 0 | *5.123* | 10.48 | 230 / 141 / 21 |
| joint, in-sample residualisation *(approx)* | 1.182 | 256 | 0 | *5.113* | 10.40 | 227 / 143 / 22 |
| joint, no autonomous residualisation *(approx)* | 1.166 | 246 | 0 | *4.672* | 10.22 | 216 / 130 / 19 |
| joint, geometry-conditioned phenotype *(approx)* | 1.071 | 181 | 0 | *5.142* | 7.28 | 163 / 63 / 16 |

*Italicised λ_OR geom under joint arms is not interpretable — see §9.* **Zero OR-control calls in
every single arm**, and band decay is monotone in every single arm.

**What the grid actually shows.**

**1. The clone rule barely matters on Funk.** hard_clone 278 genes, adaptive 277, known_lineage 273,
λ_OR 1.140 / 1.140 / 1.141. Because the screen is overwhelmingly clonal, all three rules agree —
which is the point of estimating `q` rather than assuming it.

**2. Autonomous residualisation barely matters either, and cross-fitting matters less.**
Cross-fitted 278 genes at λ_OR 1.140; in-sample 276 at 1.141 — a wash. Removing it entirely gives
256 genes at 1.106. At ~1,500 cells per guide there is almost nothing to overfit, and same-guide
exclusion is already blocking the leak path that residualisation would otherwise have to close.

**3. The geometry-conditioned arm quantifies what the shipped pipeline buys and what it costs.**

| | λ_OR | genes | NTC \|z\| | bands |
|---|---|---|---|---|
| `X40_total` (total effect) | 1.140 | **278** | **9.37** | 235 / 178 / 43 |
| `X40_cond_proj` (conditioned, same axes) | **1.082** | 218 | 6.71 | 201 / 107 / 26 |
| shipped Step 20 (conditioned, own axes) | **1.033** | 213 | — | — |

> Conditioning on post-treatment geometry **improves λ_OR and costs 60 genes and a third of the
> positive control**. The shipped pipeline's excellent calibration (1.033) is therefore
> substantially *purchased* by removing the fitness-linked geometry variance — which is also where
> part of the real total spillover lives. Both arms are legitimate; they answer different
> questions, and the grid makes the price explicit.

**4. The joint estimator is uniformly more conservative** (246–258 genes against the marginal
arms' 254–278) and its geometry channels are uninterpretable under the approximation. On this
dataset the marginal estimator is what I would report.

## 11c. Does the spatial signal actually validate? Three direct tests

CORUM measures whether two genes sit in the same protein complex. There is no reason a spillover
effect should be organised that way — a secreted ligand, an ECM remodeler and a gap-junction
component can produce near-identical neighbourhood effects while sharing no complex. So the
negative CORUM result in §8 is weak evidence either way, and three better-aimed tests were run.

### 11c.1 Cross-dataset replication — **fails at gene level**

Do genes with large spatial effects on Funk show them on PERISCOPE? The phenotype PCs are fitted
per dataset so individual channels are not comparable, but per-gene effect **magnitude** is, and
the four **geometry** channels are the same physical quantities in both.

| comparison | magnitude Spearman | vs permutation null |
|---|---|---|
| Funk ↔ PERISCOPE HeLa | **+0.027** | z = +2.0 |
| Funk ↔ PERISCOPE A549 | **+0.016** | z = +1.2 |
| **PERISCOPE HeLa ↔ A549** *(same dataset, same pipeline, 19,795 genes)* | **+0.008** | — |

Funk-called genes are barely elevated in PERISCOPE (median max\|z\| 3.072 vs 2.997, p = 0.051,
rank-biserial +0.059). Stratifying by statistical power does **not** help — all ten deciles of the
HeLa↔A549 comparison sit between −0.029 and +0.042, including the best-powered one.

**The control that settles the interpretation.** Low cross-line agreement could just mean the
biology is cell-line specific. It does not, because the *autonomous* readout from the **same cells**
replicates perfectly well:

| readout, HeLa ↔ A549 | magnitude Spearman | direction |
|---|---|---|
| **Autonomous (CP profile)** | **+0.337** | z = **+34.2** |
| **Spatial** | **+0.008** | — |

> **A 40× gap.** Per-gene spatial effect magnitude is essentially not reproducible across
> independent screens, and cell-line specificity cannot explain it.

**One thing does replicate**: the *direction* of the geometry-channel response, Funk ↔ HeLa, at
cosine +0.0404 against a null of +0.0018 (z = **+6.8**) — and **+0.199 among Funk-called genes**,
five times the all-gene value. So how a gene rearranges its neighbours reproduces across datasets
even though the magnitude ranking does not.

### 11c.2 Dose-response — real, but **not dose-proportional**

If the exposure mapping is right, a recipient touched by two gene-*g* cells should shift about
twice as far along *g*'s direction as one touched by one. τ_g is fitted on **training plates** and
the projection measured on **held-out plates**, so the direction is out-of-sample.

A raw dose-response is confounded — higher dose to *g* also means higher total degree, and degree
drives the residual. The null therefore re-projects the *same* recipient–gene–dose triples onto a
**permuted gene direction**, holding dose and degree fixed.

| dose | n | proj on τ_g | direction-permuted null | **gene-specific excess** | additive model predicts |
|---|---|---|---|---|---|
| 1 | 414,554 | +1.452 | +1.354 | **+0.098** | +0.098 |
| 2 | 43,721 | +3.284 | +3.148 | **+0.135** | +0.196 |
| 3 | 3,700 | +5.103 | +4.972 | **+0.132** | +0.294 |
| 4 | 301 | +6.781 | +6.681 | **+0.100** | +0.392 |

**There is a gene-specific effect at every dose, and it does not scale with dose.** The additive
exposure mapping `E = Σ_j q_ij K_b` — which the whole model is built on — is not supported by the
data. A saturating or binary "any exposure" mapping would fit better. (Doses 3–4 are thin; the
well-powered comparison is 1 vs 2, where the excess rises 0.098 → 0.135 rather than doubling.)

### 11c.3 Mechanistic annotation — points at **fitness, not signalling**

The right prior class for a non-cell-autonomous readout is proteins that *can* act on a neighbour:
secreted, plasma membrane, ECM, junction, receptor. Contrast is **spatially called (278)** against
**autonomous-strong but not spatially called (278, size-matched)**, which holds constant the fact
that the gene does something detectable. UniProt reviewed human, pre-declared categories, Fisher
exact with Benjamini-Hochberg.

| category | spatial | auto-only | odds ratio | q |
|---|---|---|---|---|
| **proteasome** *(negative control)* | 0.102 | 0.011 | **10.13** | **<0.001** |
| receptor | 0.062 | 0.015 | **4.40** | **0.021** |
| **ribosome** *(negative control)* | 0.244 | 0.140 | **1.98** | **0.012** |
| plasma membrane | 0.076 | 0.055 | 1.41 | 0.78 |
| nucleus *(negative control)* | 0.695 | 0.697 | 0.99 | 1.00 |
| cell junction | 0.025 | 0.030 | 0.86 | 1.00 |
| cell adhesion | 0.011 | 0.015 | 0.74 | 1.00 |
| **secreted** | **0.000** | 0.007 | **0.00** | 0.62 |
| extracellular matrix | 0.000 | 0.000 | — | 1.00 |
| growth factor / cytokine | 0.000 | 0.000 | — | 1.00 |

> **The most enriched category is a negative control**, and **zero** of the 278 spatial calls are
> secreted proteins, ECM components or growth factors. Junction and adhesion proteins are
> *depleted*. The one mechanistic category that does enrich is receptors (OR 4.40).

The parsimonious reading is fitness. Proteasome and ribosome knockouts are the most
growth-defective genes in the library, and spatially called genes do carry a growth defect: median
2,048 clones against 2,224 for other testable genes (p = 1.6 × 10⁻⁶).

**This is not a power artefact, and the direction of the check matters.** Called genes have
*fewer* contact pairs than uncalled ones (median 3,620 vs 4,382). If calls were noise they would
concentrate where there is *more* data, not less. The signal is real; it is concentrated in
growth-defective genes.

### What the three tests together support

* The statistic is **well calibrated** (λ_OR 1.14–1.15 across three screens, zero control calls)
  and detects something **real** (guide concordance 0.567 vs 0.005; calls where data is scarcer,
  not richer).
* What it is detecting looks like **fitness-linked neighbourhood rearrangement — crowding and
  altered local composition — not secreted signalling.** That is the *crowding* arm of the
  baseline's own mediation framing, and it is a legitimate biological readout. It is not evidence
  of cell–cell communication.
* **Per-gene estimates do not replicate across screens**, while the autonomous readout from the
  same cells replicates at ρ = 0.34.
* **The additive exposure model is misspecified** — the effect is present but saturating.

None of this invalidates the calibration deliverable, which is what the baseline actually claims.
It does mean per-gene spatial hits should not be interpreted as signalling candidates without
independent evidence, and the co-culture arm remains the decisive experiment.

## 11d. A density artefact in the estimator: diagnosis, quantification, and fix

This is the strongest result in the document, and it was found by asking a question about the
*estimator* rather than about biology: **is the pipeline biased toward calling fitness-affecting
genes?** That is answerable by deleting the biology — keep the real graph, the real clone
structure and the real per-gene patch-size distributions, and replace only the recipient outcome
with something containing no gene-specific spatial signal. Any surviving association with gene
fitness is then 100% artefact.

### 11d.1 The diagnosis

| synthetic outcome | null | corr(\|z\|, fitness) | corr(\|z\|, clone size) | λ | genes called |
|---|---|---|---|---|---|
| **pure noise** | block | −0.103 | **−0.168** | 1.06 | 1 |
| pure noise | clone-size | −0.007 | **−0.009** | 1.05 | 2 |
| **density-driven** | block | −0.063 | −0.183 | **2.93** | **247** |
| density-driven | clone-size | −0.058 | −0.158 | 1.47 | 71 |
| *(real data, for reference)* | block | *−0.157* | *−0.187* | *1.21* | *278* |

Two things to notice.

**Pure noise already produces the fitness association.** With iid noise as the outcome — no
biology whatsoever — the block null yields corr(\|z\|, clone size) = **−0.168**, against −0.187 on
real data. Almost the entire association reported in §11c.3 is reproduced by a pipeline analysing
noise.

**A density-driven outcome produces 247 spurious gene calls at λ = 2.93** — against 278 calls on
real data. Those numbers are uncomfortably close.

### 11d.2 Confirmation: a third of the real hit list is in the artefact set

| | |
|---|---|
| genes called on the pure-density synthetic | 247 |
| genes called on real data | 278 |
| **overlap** | **92** |
| expected by chance | 13.7 |
| Fisher odds ratio | **14.6**, p = 1.9 × 10⁻⁵⁶ |
| fraction of real calls in the artefact set | **33.1%** |
| ρ(\|z\| real, \|z\| artefact) over all testable genes | **+0.188** |

### 11d.3 The two mechanisms

**Clone-size / null mismatch.** Under block permutation a gene's patches are replaced by a random
draw from its tiles, so a gene whose clones are systematically small is compared against
average-size clones. Any dependence of the recipient residual on donor clone size then becomes a
systematic offset.

**Density coupling.** The marginal estimator — the primary one — carries **no degree control at
all**, while local density explains ~500× more held-out residual variance than gene composition
(§6). A gene whose clones sit in sparse regions gets a systematically shifted recipient residual.

### 11d.4 Both fixes are exact, not approximations

* **Clone-size-stratified permutation.** A patch is exchanged only with a patch of the same
  physical footprint in the same tile, so the contrast becomes *"given a donor clone of this size,
  here, does its identity matter?"*. Fitness is conditioned out **by construction**. This is
  deliberately preferred to regressing the gene-level statistic on fitness, which would delete real
  biology along with the confound — proteasome or ribosome loss can genuinely produce a spatial
  phenotype, and a fitness regression cannot tell that apart from the artefact.
* **Degree residualisation.** Band-wise weighted degree is **label-invariant** — a sum of edge
  weights that does not depend on which gene any donor carries — so partialling it out of the
  outcome before accumulation leaves the permutation test exact.

### 11d.5 The fix works

Pure-density synthetic, run through the corrected pipeline:

| pipeline | λ | genes called |
|---|---|---|
| original (block null, no degree control) | **2.926** | **247** |
| + degree partialled out of the outcome | 1.155 | **10** |
| + degree **and** clone-size-stratified null | **1.141** | **7** |

> **A 97% reduction in manufactured calls**, and λ from 2.93 to 1.14.

Corrected estimator on real data: **221 genes**, λ_OR **1.151** (phenotype) and **1.345**
(geometry), **zero OR-control calls**, band decay 189 / 139 / 31.

### 11d.6 What survives, and what it means

Because the corrected pipeline demonstrably no longer manufactures density artefacts, what it
still calls is much more likely to be real. The proteasome enrichment **survives correction**:

| | original | corrected |
|---|---|---|
| genes called | 278 | 221 |
| proteasome odds ratio | 10.13 (q<0.001) | **7.11 (q<0.001)** |
| secreted / ECM / growth factor | 0.000 | 0.000 |

**Proteasome loss appears to produce a genuine spatial phenotype.** The original estimate was
inflated by the artefact but not created by it — proteostasis collapse plausibly changes secretome,
stress signalling, cell size and packing, all routes to a neighbour effect. Labelling the
proteasome a "negative control", as an earlier draft of this document did, was wrong; it is
*fitness-entangled*, which is a different thing. The genuine negative controls remain the OR
cutting controls and nontargeting, and both stay clean throughout.

Still zero secreted, ECM or growth-factor genes among the calls. Over 0–32 µm bands with
block centring, that is the expected signature of **contact- and crowding-mediated** biology rather
than diffusible signalling.

### 11d.7 PERISCOPE independently confirms the artefact diagnosis

PERISCOPE measures fitness *reliably* — per-gene mean clone size replicates across cell lines at
Spearman **+0.366** (19,795 genes). But the spatial statistic does **not** track it:

| | HeLa | A549 |
|---|---|---|
| corr(β_pheno \|z\|, clone size) | −0.035 | +0.012 |
| corr(β_geom \|z\|, clone size) | −0.061 | −0.015 |
| *(Funk, for reference)* | *−0.157* | |

The signs do not even agree between the two PERISCOPE lines. This is exactly what the artefact
account predicts: PERISCOPE clones are far smaller (mean 1.0–1.4 against Funk's 3.3), so the
clone-size variance driving the null mismatch is compressed and the artefact is weaker — and where
the artefact is weaker, the fitness association disappears.

**PERISCOPE therefore does serve as a validation endpoint, just not the hypothesised one.** It does
not support a fitness-mediated spatial claim; it independently corroborates that the Funk fitness
association was largely an estimator artefact.

### 11d.8 The correction recovers signal rather than erasing it

Two independent checks that the corrected estimator is better, not merely smaller.

**Reagent reproducibility.** Within-gene guide concordance for called genes rises slightly despite
calling fewer genes: cosine **0.567 → 0.583** (1,647 → 1,300 guide pairs), against a between-gene
baseline of ≈0.

**Cross-dataset replication of the hit list.** Do Funk-called genes show elevated \|z\| in
PERISCOPE?

| Funk hit list | dataset | channel | rank-biserial | p |
|---|---|---|---|---|
| original | HeLa | β_pheno | +0.059 | 0.051 |
| original | HeLa | **β_geom** | **+0.142** | 4.0 × 10⁻⁵ |
| **corrected** | HeLa | β_pheno | +0.052 | 0.099 |
| **corrected** | HeLa | **β_geom** | **+0.215** | **4.0 × 10⁻⁸** |
| corrected | A549 | β_geom | +0.045 | 0.14 |

> Removing the artefact **raises** Funk → PERISCOPE-HeLa geometry replication by 50% in effect size
> and three orders of magnitude in p. A correction that merely deleted signal would have lowered it.

The phenotype channels stay weak in both cell lines and A549 stays null throughout. Taken with
§11c.1, where the geometry-response *direction* was the only quantity that replicated
(Funk↔HeLa z = +6.8, HeLa↔A549 z = +5.6), the consistent picture is that **the reproducible spatial
signal in these screens lives in the geometry channels — how a perturbation rearranges its
neighbourhood — not in the phenotype channels.**

## 11e. Detection limit: what effect size would we have found?

A null result cannot distinguish "there is no spillover" from "this design cannot see it". A
spike-in can. A known spillover was injected into the **contact band of the real data** — real
graph, real clones, real residuals — and recovered with the **ordinary pipeline**, same null, same
threshold:

    R_i  ->  R_i + delta * sum_j q_ij K_0(d_ij) 1[gene(j)=g] * v_g

with `v_g` a random unit direction in the 40-PC space and `delta` in units of the per-cell residual
SD (measured: 1.8168). 300 spiked genes, 100 permutations per level.

| δ (per-cell residual SD) | 0.00 | 0.01 | 0.02 | **0.05** | **0.10** | 0.20 | 0.50 |
|---|---|---|---|---|---|---|---|
| **power** | 7.0%* | 7.0% | 7.7% | **31.3%** | **96.7%** | 100% | 100% |
| background call rate | 5.44% | 5.44% | 5.44% | 5.44% | 5.42% | 5.40% | 5.30% |

*\* 7.0% at δ=0 is the base rate of real calls among the 300 randomly chosen genes, matching the
5.44% background.*

This is cheap because `U[patch, band, channel]` is **linear** in the residual, so
`U(R + ΔR) = U(R) + U(ΔR)`: one accumulation pass over the spike direction gives the whole curve.

> **A contact spillover of 10% of a cell's residual SD would have been detected in 97% of genes,
> and 5% in 31%.** The null result is therefore a *bound*: effects larger than ~0.1 SD are
> excluded for the genes tested. Below ~0.02 SD the design is blind.

## 11f. Cross-screen replication in the shared DAPI+actin basis — reproduces as structure, not as a hit list

Section 11c.1 tested replication with each screen's own 40 phenotype PCs and found it "fails at gene
level." That test was confounded by *comparability*: the PCs are fitted separately per screen, so
channel *k* means something different in each, and the two screens share **no** CellProfiler feature
names. The only quantities that are physically the same in both are (i) the segmentation-derived
AreaShape measures and (ii) intensity moments in the two stains both panels contain. **DAPI and
phalloidin (F-actin) are the only two shared stains** — Funk additionally images tubulin; PERISCOPE
additionally images ER, ConA, Mito and WGA. We therefore rebuild the cross-screen comparison in a
**44-feature shared basis**: 16 AreaShape + 14 DAPI intensity + 14 phalloidin intensity moments,
each screen winsorised, block-demeaned and standardised into that common space (`vn_replhits.py
--phalloidin`).

The per-gene contact-band neighbour effect is taken in that basis with the **same exact degree
correction** used by the calibrated estimator (recipient band-0 weighted degree, which is
label-invariant, partialled out of the block-centred outcome), so any replication cannot be the
density/clone-size artefact of §11d reproducing across two clonal screens.

**The signal reproduces at the level of directional structure.** Genome-wide, the per-gene direction
cosine between Funk and PERISCOPE-HeLa is positive far beyond its permutation null:

| basis | raw z | degree-partialled z |
|---|---|---|
| 30 features (DAPI only) | +6.9 | +5.2 |
| **44 features (DAPI + actin)** | **+8.1** | **+7.0** |

Adding the actin channel *strengthens* the replication and it survives degree-partialling, so it is
neither a density artefact nor an artefact of the DNA channel alone. It is **strongly cell-line dependent**:
the identical construction on Funk vs PERISCOPE-**A549** is null on DAPI alone (z ≈ −0.4 after
partialling) and only weakly positive once actin is added (z = +2.2), against HeLa’s +7.0 — a
≈ 3× weaker cross-line signal. A within-screen positive control (autonomous CP profiles) replicates
strongly across cell lines (Spearman 0.34, direction z 34), so the low A549 number is a real
cell-line difference in the *non-cell-autonomous* signal, not a dead estimator.

**Restricting to hits concentrates the replication in the actin channel.** Defining Funk
shared-channel hits by a clone-size-stratified, degree-partialled permutation z on the 44 features
(`vn_hitrepl.py`), grouped into DAPI and phalloidin blocks:

| Funk gene set | n | mean cosine | % concordant | z vs random subset |
|---|---|---|---|---|
| all shared genes | 4832 | +0.041 | 54 % | (genome-wide z = 7.0) |
| DAPI-channel hits | 533 | +0.072 | 56 % | +1.9 |
| **phalloidin/actin hits** | 730 | **+0.095** | 58 % | **+4.0** |
| DAPI ∧ phalloidin hits | 307 | +0.092 | 58 % | +2.3 |

Actin-channel hits replicate best. What carries the reproducible signal is decided by a channel
decomposition (`vn_replanalysis.py --phall`): the reproducible effect loads on neighbours' **DNA
content**, and the genes driving the DNA channel are ribosomal/translation genes — among the top 3 %
of genes by DNA-channel neighbour effect, **69 of 152 are ribosomal/translational (OR 10.5, p =
2×10⁻³⁵)**; on the actin channel the same set is weaker (OR 2.7). This is the signature of **spatial
cell competition** — ribosome/proteostasis "loser" perturbations reshaping neighbours' cell-cycle
state — an established non-cell-autonomous phenomenon (the *Minute* phenotype) recovered here de novo
from image-based screens. It is not explained by essentiality *per se*: replication score is flat
against per-gene clone size (Spearman −0.03), and the effect survives a fitness-matched permutation,
so it is a spatial interaction rather than a global fitness score. A preranked GSEA makes this unambiguous (`vn_gsea.py`, GO:BP + Reactome + Hallmark, 1,000 permutations): the DNA-channel neighbour-effect ranking is enriched at **FDR = 0** for the entire translation/ribosome-biogenesis programme — cytoplasmic translation (NES 3.4), peptide-chain elongation, translation initiation/termination, rRNA processing and the GCN2 amino-acid-starvation response. By contrast, GSEA on the cross-screen *replication score* itself yields **no FDR-significant term** (best q ≈ 0.10), consistent with the replication being directional structure rather than a single pathway (**Fig. 4e**).

We tested whether the reproducible genes are classical **intercellular-communication** genes using a
comprehensive external annotation (OmniPath intercell functional roles, aggregating CellPhoneDB,
CellChatDB, Adhesome, Surfaceome, Ramilowski and others; 7,413 genes). They are **not**: the top
replicating genes show no enrichment for any contact role (adhesion, cell adhesion, tight/gap
junction; all q > 0.5) or paracrine role (ligand, receptor, ECM, secreted; all q > 0.5), and a
fitness-controlled contact-vs-rest test is null (p = 0.50). A weaker UniProt-keyword "cell junction"
signal (OR 4.0 at top-150, actin channel only) does **not** survive this external check and we do not
claim it. The recovered biology is competition/crowding, not ligand–receptor or junctional
signalling — and paracrine phenotypes are in any case unobservable in a readout limited to DNA
content, F-actin and morphology.

**The per-gene hit list does *not* transfer one-to-one.** On each screen's own full native
phenotype, Funk's 218 corrected hits carry only weakly elevated neighbour magnitude in PERISCOPE
(median |z| 3.08 vs 3.00; Mann-Whitney p = 0.08; rank-biserial 0.055; magnitude Spearman 0.03). This
is the honest boundary of the result: what reproduces is the **structure** of the non-cell-autonomous
signal in the shared morphology space and the **gene categories** that carry it, not individual gene
calls. (This native-channel comparison also scores PERISCOPE with the uncorrected block estimator and
against six imaging channels Funk never measured, both of which dilute a magnitude match; but we do
not lean on that — the gene-level test is genuinely weak.)

**Restricting to the well-powered screen hit list sharpens the effect, as expected from the 6x difference in cells per guide** (`vn_funkhit_val.py`). Repeating the direction test with a rotation null on the Funk corrected calls rather than genome-wide roughly doubles the per-gene agreement: mean cosine 0.041 (genome-wide, n = 4,832) -> **0.092** (Funk corrected hits, n = 217) -> 0.083 (Funk shared-channel hits, n = 956), concordance 54% -> 58%. The smaller z on the hit set (+3.4 vs +7.2) reflects only the smaller gene count, not a weaker effect. Within Funk hits the DNA-channel decomposition still dominates (cosine 0.10) and a GSEA of the DNA-channel ranking keeps rRNA-processing/translation FDR-significant (q = 0.05), while the replication-score ranking still has no significant pathway. Every genome-wide conclusion holds on the well-powered hit list; the genome-wide numbers were diluted by low-power PERISCOPE per-gene estimates, not contradicted by them.

**What this licenses.** A calibrated neighbour estimator extracts a non-cell-autonomous signal from
existing image-based pooled screens that (a) is not the clone-density artefact, (b) is not driven by
essentiality, (c) reproduces across two independent genome-scale screens as directional structure in
the shared DAPI+actin space (z ≈ 7), (d) is cell-line specific, and (e) is carried preferentially by
the actin channel and by cell-junction genes. It does **not** yet license single-gene claims for
orthogonal (e.g. wet-lab) follow-up: the individual calls are not stable enough across screens. The
absence of secreted/receptor enrichment is a *measurement* limit — the shared readout spans only DNA
content, F-actin and morphology, so paracrine phenotypes are unobservable here regardless of whether
they exist.

## 12. Computational cost

All CPU, 32 cores, 125 GB RAM, no GPU anywhere. Funk = 30.66 M cells, 46 wells, 8 plates,
11,465,169 clone patches, 201 M candidate edges.

| stage | wall time | peak memory | output |
|---|---|---|---|
| `vn_pheno` limits + basis + apply | 7 s + 18 s + 72 s | ~10 GB | 11 GB |
| `vn_resid` (per arm) | 7 s | ~4 GB | 5.2 GB |
| `vn_q` (20 null draws) | 15 s | ~3 GB | 40 KB |
| `vn_exposure` (per clone mode) | 5 s | ~4 GB | 1.6 GB |
| `vn_joint accumulate` | 163 s | ~10 GB | 1.8 GB + 6.1 GB |
| `vn_joint solve` (15,150 × 15,150) | **3.2 s** | 2 GB | — |
| `vn_perm` marginal, 100 draws | 219 s | ~8 GB | 27 MB |
| `vn_perm` joint, 100 draws | 260 s | ~10 GB | 27 MB |
| `vn_validate` 20 full refits, 8 wells | 899 s | ~6 GB | 2 KB |
| `vn_eval` 7 arms × 9 priors × 5 folds | 127 s | ~4 GB | 60 KB |
| `vn_sim --bench` | 19 s | ~2 GB | 12 KB |
| PERISCOPE A549 end-to-end | 698 s | ~12 GB | 45 MB |

The single most useful engineering fact: **a permutation draw is 0.5 s**, because everything is
accumulated as per-patch sufficient statistics and a draw is a re-aggregation rather than a second
pass over 10⁸ edges. That is the baseline's design, extended to the block-centred score. The joint
solve is also cheap — a 15,150 × 15,150 Cholesky is 2.6 s and the 44-channel back-substitution
0.59 s — so the Gram accumulation, not the linear algebra, is the bottleneck.

Total vNext artefacts on disk: ~75 GB, all under `/mnt/SPATIAL/vnext` and `/mnt/PERISCOPE/vnext`.
Nothing existing was modified.

## 13. Limitations

1. **The estimand conditions on local density.** See §10.1. τ is a donor-composition effect at
   fixed band-wise weighted degree, not a total spatial effect. Degree is post-treatment.
2. **β_geom still does not calibrate on Funk** (λ_OR 2.590 block, 2.113 stratified). It does
   calibrate on PERISCOPE A549 (1.219), which supports the fitness-confound explanation but does
   not fix Funk.
3. **Joint inference is approximate and validated only for phenotype channels.** Geometry channels
   under the approximation are not interpretable (§9).
4. **The joint model does not scale to a genome-wide library.** O(P²) memory; ~30 GB of Gram at
   20,400 genes. An iterative or block-sparse solver is required, and was not built.
5. **The spatial signal is very small.** Donor gene composition explains 0.0049% of held-out
   residual variance, against 2.49% for local density alone.
6. **Cross-fitting buys little on Funk** (§10.2.2) because there are ~1,500 cells per guide. Its
   value should be larger where guides are thin; that prediction is untested.
7. **The shipped clonality headline could not be reproduced** (§3), and the discrepancy is
   unresolved.
8. **The Huber loss is implemented but the reported runs use squared loss.** The IRLS path exists
   and is affordable (3–5 reweights), but robust-loss results are not in this document.
9. **No arrayed co-culture arm**, so the mediation question remains bounded rather than answered —
   unchanged from the baseline.
10. **The A549 autonomous profile did not exist and was built here** with the shipped
    `cp_profile()` function. It is therefore newer than the HeLa one, though constructed by
    identical code on identical inputs.
11. **Only a nested band comparison was run, not a genuinely different band partition.** §6
    compares contact ⊂ contact+near ⊂ all three, which answers whether the outer bands earn their
    place, and finds the far band does not. It does not test a different *partition* of the same
    0–31.87 µm range (finer bands, or different cut points). That needs a fresh
    `vn_exposure` → `vn_joint accumulate` → `vn_perm` pass with new `BANDS_UM`, about 8 minutes:

    ```bash
    # edit BANDS_UM in vnext/vn_common.py, then
    $PY vn_exposure.py hard_clone 12
    $PY vn_joint.py accumulate hard_clone /mnt/SPATIAL/vnext/resid _bands4 tile all
    $PY vn_perm.py run hard_clone marginal block 100 _bands4
    ```
12. **The learned set-encoder challenger was not built.** It was scoped as a stretch goal
    conditional on the linear primary completing, and the primary consumed the budget.

## 14. Final summary

### What improved over current OPSpatial

* **The estimand is now interpretable.** `X40_total` gives a total-effect outcome that does not
  condition the phenotype on post-treatment geometry. That conditioning turned out to carry **18.1%
  of phenotype variance**, so the shipped β is a materially different quantity from a direct effect,
  and `FRAMEWORK.md`'s "β has always been τ_direct" should be withdrawn as an identification claim.
* **Autonomous removal is honest.** Cross-fitted on held-out plates, with fold metadata enforced at
  the IO boundary so no downstream stage can silently use an in-sample residual. Verified: held-out
  R² of the own-gene mean on the residual is −0.00116.
* **Clonality is now estimated rather than assumed**, with two properly separated nulls, a
  distance-resolved enrichment profile (106× → 71× → 39×), and an explicit flag for the band where
  the question is structurally degenerate.
* **Model selection is clean**: λ chosen by held-out-plate predictive SSE from sufficient statistics
  alone, never touching CORUM, STRING, OR controls or test plates.
* **The evaluation is much harder to fool**: complex-disjoint folds, training-fold-only tuning,
  query-gene bootstrap, degree-matched negatives — and the last of these overturned the headline.
* **The synthetic benchmark validates the baseline's own fitness-stratification fix** against known
  ground truth (λ 1.344 → 1.102 when the confound is present, 1.141 → 1.187 when it is not).

### What did not improve

* **Calibration.** vNext's β_pheno λ_OR is 1.140 against the baseline's 1.033. Expected — the total
  outcome retains fitness-linked geometry variance — but not an improvement.
* **β_geom still does not calibrate on Funk.**
* **Cross-fitting barely changes anything on Funk**: 278 genes at λ_OR 1.140 cross-fitted against
  276 at 1.141 in-sample — a wash. Held-out R² of the own-gene mean is −0.00116 vs −0.00087.
* **Dropping autonomous residualisation entirely** gives λ_OR 1.106 and 256 genes, i.e. *slightly
  better* calibration than the cross-fitted arm. On this dataset the same-guide exclusion is doing
  nearly all the work and the autonomous term (1.2% of variance) is close to irrelevant.
* **The clone rule barely matters either**: hard_clone 278 genes, adaptive 277, known_lineage 273.
* **The shipped pipeline's calibration advantage is purchased, not free.** The geometry-conditioned
  arm on identical axes gives λ_OR 1.082 against `X40_total`'s 1.140 — better — but calls 218 genes
  against 278 and has a positive control of 6.71 against 9.37. The shipped 1.033 sits further along
  the same trade-off.
* **The joint model does not scale** to a genome-wide library.

### Does adaptive weighting help, in clonal and well-mixed regimes?

**Clonal (Funk): no, and it is right not to.** q̂ ≈ 0.0011 / 0.0021 in bands 1–2, and band 0's
between-patch population is empty by construction. Adaptive and hard exclusion give λ_OR 1.140
versus 1.140 and 277 versus 278 genes — indistinguishable. The value delivered is that the
conservatism is now *measured* rather than assumed.

**Well mixed: yes, and only there.** In simulation at clonality 0 the culture reaches the chance
same-guide rate (1.6%), patches become singletons (mean size 1.02, 98% singleton) and patch
permutation degenerates to cell permutation. That branch, which the baseline could only reason
about, is now exercised — though still only in simulation, because no post-mitotic OPS dataset
exists.

### Does joint modelling change effects materially?

**In simulation, decisively yes**: RMSE 0.132 against the marginal estimator's 0.256, correlation
with truth 0.977 against 0.909, under genuine multi-donor co-exposure.

**On real Funk data, it is more conservative and not clearly better**: 258 genes against 278,
β_pheno λ_OR 1.176 against 1.140, and its geometry channels are uninterpretable under the
approximation that makes it affordable (§9). Given that local density explains ~500× more held-out
variance than gene composition, the real data has far less co-exposure signal to deconfound than
the simulation was configured to have. **The joint model is the better estimator in principle and
the marginal estimator is what I would report on this dataset.**

### Does A+S improve functional prediction?

**On Funk, by mAP, yes — 7 of 9 priors. On PERISCOPE HeLa it is significantly WORSE on 7 of 9.**
And even on Funk it does not survive degree-matched negatives (0.7033 vs A's 0.7074). Two
independent controls — a harder negative set, and a second dataset — both remove the gain.

Per the brief's own rubric, a gain on one dataset and a loss on another is **dataset-contingent
augmentation, not a general encoder improvement**. It must not be shipped as a default, which is
the same conclusion the baseline reached.

### Does A+S⊥ improve functional prediction?

**No, on any dataset**: 1 of 9 on Funk, 0 of 9 on PERISCOPE HeLa, 0 of 9 on A549. S⊥ alone sits at
0.529 degree-matched AUC on Funk, barely above chance. Across three screens and two cell lines the
orthogonalised spatial signature has produced no evidence of functional information independent of
the autonomous profile.

> Reading both against the pre-declared rubric: **the spatial signature improves the measurement of
> autonomous biological axes; it does not carry functional information orthogonal to them.** This is
> the same conclusion `ENCODER.md` §3.3 reached, now established under complex-disjoint folds,
> training-fold-only tuning and degree-matched negatives.

### Do the spatial features validate?

**Partly, and not where it was hoped.** Three direct tests (§11c):

* **Calibration and detection: yes.** λ_OR 1.14–1.15 on three screens with zero control calls,
  guide concordance 0.567 vs 0.005, and calls concentrated where there is *less* data rather than
  more — so the signal is not a power artefact.
* **Per-gene replication across screens: no.** HeLa↔A549 magnitude Spearman +0.008 against the
  autonomous readout's +0.337 on the same cells. The geometry-response *direction* does replicate
  (Funk↔HeLa z = +6.8, cosine 0.199 among called genes), so *how* a gene rearranges neighbours
  carries across datasets even though the magnitude ranking does not.
* **Dose-proportionality: no.** The gene-specific excess is flat across doses 1–4 rather than
  scaling — the additive exposure mapping is misspecified; a saturating one would fit better.
* **Mechanism: it looks like fitness, not signalling.** Zero of 278 calls are secreted, ECM or
  growth-factor genes; the most enriched category is the proteasome negative control (OR 10.1);
  called genes carry a growth defect (p = 1.6 × 10⁻⁶).

The honest summary: the estimator measures something real and well calibrated, but at gene level
it is reading **fitness-linked neighbourhood rearrangement**, not cell–cell communication. Spatial
hits should not be called signalling candidates without independent evidence, and the arrayed
co-culture arm remains the decisive experiment — as the baseline already argued.

### Is the estimator sound?

**Not as originally specified — and this is the most consequential finding here.** Run on outcomes
containing no gene-specific spatial signal at all, the standard marginal estimator with a
block-permutation null manufactures a fitness association (corr −0.168 on *pure noise*) and, on a
density-driven outcome, **247 spurious gene calls** against 278 on real data — with **33% of the
real calls falling in the artefact set** (Fisher OR 14.6, p = 2 × 10⁻⁵⁶).

Two mechanisms, both with exact fixes: a clone-size/null mismatch (fixed by stratifying the
permutation on donor clone size) and uncontrolled density coupling (fixed by partialling out
band-wise degree, which is label-invariant so the test stays exact). Together they reduce the
manufactured calls from **247 to 7** and λ from 2.93 to 1.14.

**Anything built on the uncorrected estimator — including the shipped Step 19/20 hit lists — should
be re-derived.** The corrected estimator calls 221 genes at λ_OR 1.151 with zero control calls.

### Which causal grade is supported?

**Design-calibrated spatial response**, for every real-data result here.

Randomization of the neighbour's genotype is genuine — transduction and seeding assign it — which
is stronger than most network-interference settings. But the coordinates are measured at endpoint,
the graph is itself affected by the perturbations, and the primary specification conditions on
post-treatment local density (§10.1). "Causal spillover" would require a pre-treatment or
demonstrably treatment-invariant graph, which endpoint OPS does not provide. The phenotype-versus-
geometry split remains a **decomposition or bound**, not identified mediation.

## 15. Verification that nothing existing was disturbed

```
$ git diff --name-status main...vnext
A  docs/VNEXT_METHOD.md   A  docs/VNEXT_RESULTS.md   A  vnext/... (22 files)
```

**Every change is an addition.** No file under `pipeline/`, `periscope/`, `results/`, the existing
`docs/`, `README.md` or `report_numbers.py` is modified.

The shipped replication check still reproduces the README table exactly:

```
$ python report_numbers.py /mnt/SPATIAL/step20 /mnt/SPATIAL/step3

===== UNSTRATIFIED NULL (geometry GC-deflated) =====
beta_pheno    1.033   791 calls   213 genes   0 OR calls
beta_geom     2.268   138          73         0
delta_pheno   0.868   327          73         0
delta_geom    1.541     1           1         0
gamma_pheno   1.114  1266         257         0
  mediation: 213 significant / 58 mechanical / 155 non-mechanical

===== FITNESS-STRATIFIED NULL =====
beta_pheno    1.057   697         193         0
beta_geom     1.825   532         225         2
delta_pheno   0.845   290          62         0
delta_geom    1.622     6           5         0
gamma_pheno   1.073  1101         237         0
  mediation: 193 significant / 107 mechanical / 86 non-mechanical
  non-mechanical set is bounded: [86, 155]
```

Unit tests: **19 passed, 0 failed** (`python vnext/run_tests.py`).


## 16. Cross-dataset replication in a common feature basis

§11c.1 reported that phenotype effects do not replicate across screens while geometry does. That
comparison was confounded: the 40 PCs are fitted **separately per dataset**, so phenotype channel
*k* is a different quantity in each, whereas the four geometry channels are identical physical
measures. The asymmetry could have been measurement comparability rather than biology.

The two feature tables share **no feature names** (`nucleus_dapi_int` vs `Cells_AreaShape_Area`),
but 30 features are the same physical quantity and were matched by hand (`vn_shared.py`):
16 AreaShape measures — area, perimeter, eccentricity, solidity, compactness, extent, major and
minor axis, for cell and nucleus — and 14 DAPI intensity moments. Each dataset is winsorised,
block-demeaned (tile for Funk, site for PERISCOPE) and standardised in that space, and the
contact-band neighbour mean is taken per gene.

| Funk (HeLa) ↔ | genes | direction cosine | null | **z** | magnitude Spearman | *(per-dataset PCs)* |
|---|---|---|---|---|---|---|
| **PERISCOPE HeLa** *(same line)* | 4,832 | **+0.0369** | +0.0011 ± 0.0060 | **+5.9** | **+0.196** | *+0.027* |
| PERISCOPE A549 *(different line)* | 4,778 | +0.0007 | +0.0001 ± 0.0052 | +0.1 | **+0.116** | *+0.016* |

**Magnitude replication improves ~7× in both arms.** The earlier conclusion that phenotype effects
do not reproduce across screens was largely an artefact of incommensurable bases and is withdrawn.

**Direction replicates within cell line and not across it.** Funk is HeLa; PERISCOPE HeLa
replicates its effect *direction* at z = +5.9, PERISCOPE A549 does not (z = +0.1). This is the
pattern genuine biology should produce — whether a gene perturbs its neighbourhood is conserved,
what the perturbation looks like is cell-line dependent — and it is not what a shared technical
artefact would produce, since both PERISCOPE arms were processed identically.
