# Local cell density generates false discoveries in spatial-interference screens

*Narrative and evidence map for the vNext work. Method: [VNEXT_METHOD.md](VNEXT_METHOD.md).
All measured numbers: [VNEXT_RESULTS.md](VNEXT_RESULTS.md). Code: `vnext/`.*

---

## Figures

**[Figure 1](figures/figure1.png)** — the artefact. (a) Synthetic outcomes carrying *no*
gene-specific spatial signal, on the real graph and real clone structure: a density-driven outcome
yields **247** gene calls against 278 on real data. (b) 92 of those 278 real calls (**33%**) are
also called on pure density — Fisher OR 14.6, *p* = 2×10⁻⁵⁶. (c) A simulation sweep with no true
spillover anywhere: the artefact is **absent without clone-size variation** and scales with it,
reaching the magnitude measured on real data. (d) Two exact corrections cut false calls
**247 → 7**.

**[Figure 2](figures/figure2.png)** — the correction recovers truth. (a) With a known spillover
present, power roughly **doubles** at small effect sizes (28.4% → 57.0%). (b) False-discovery rate
at the smallest effect: partialling out degree gives 1.0% against the shipped fitness-stratified
null's 5.3%. (c) The permutation null governs calibration; only degree conditioning changes the
point estimate, lowering RMSE **42%**. (d) Detection limit on real data — spillover above 0.1
residual SD is excluded at 97% power.

![Figure 1](figures/figure1.png)

![Figure 2](figures/figure2.png)

## The one-sentence claim

**Neighbour-mean estimators applied to clonal pooled screens convert gene-specific differences in
clone size and local density into gene-specific "spillover" calls; on a real genome-scale screen
this accounts for a third of the discovered hits, and two exact, permutation-preserving
corrections remove 97% of it.**

---

## Why this matters beyond one dataset

Spatial pooled screening is expanding quickly — optical pooled screens, Perturb-map, spatial
CRISPR — and the analysis pattern is near-universal: build a neighbour graph, average some outcome
over each perturbation's neighbours, and calibrate against a label permutation. That pattern has a
failure mode that has not been described, and it is structural rather than incidental:

* perturbations change **growth**, so clone size varies systematically by gene;
* clone size changes **local density**;
* local density changes almost any cell-level outcome;
* the permutation null replaces a gene's clones with *average-sized* clones from the same tiles.

The observed statistic and its null are therefore computed over different clone-size distributions,
and any outcome–density coupling turns that mismatch into a systematic z-shift. Nothing about this
argument is specific to a dataset, a cell line, or an imaging panel.

---

## Evidence map

### 1. The artefact exists and is large — shown by deleting the biology *(Fig 1a)*

Real graph, real clone structure, real per-gene patch-size distributions; only the **outcome** is
replaced by something with no gene-specific spatial signal. Any surviving association is 100%
artefact. *(§11d.1, `vn_bias.py`)*

| synthetic outcome | null | corr(\|z\|, clone size) | λ | genes called |
|---|---|---|---|---|
| pure noise | block | **−0.168** | 1.06 | 1 |
| pure noise | clone-size | −0.009 | 1.05 | 2 |
| density-driven | block | −0.183 | **2.93** | **247** |
| *(real data)* | block | *−0.187* | *1.21* | *278* |

Pure noise alone reproduces almost the entire fitness association seen on real data.

### 2. It contaminates the real hit list *(Fig 1b)*

*(§11d.2, `vn_overlap.py`)* — 92 of 278 real calls (**33.1%**) are also called on the pure-density
synthetic; expected by chance 13.7; **Fisher OR 14.6, p = 1.9 × 10⁻⁵⁶**; ρ(\|z\|real, \|z\|artefact)
= +0.19.

### 3. It is general, and dose-responsive in its cause *(Fig 1c)*

Simulation sweep with **no true spillover anywhere**, crossing gene-specific fitness spread against
outcome–density coupling. *(§11d, `vn_generality.py`)*

| fitness spread | naive | +degree | **+clone-size** | corrected |
|---|---|---|---|---|
| 0.00 | −0.034 | −0.049 | −0.033 | −0.014 |
| 0.25 | −0.100 | −0.138 | **+0.003** | +0.008 |
| 0.50 | **−0.211** | −0.173 | **−0.046** | −0.011 |

| density coupling | naive | **+degree** | +clone-size | corrected |
|---|---|---|---|---|
| 0.00 | 1.022 | 1.019 | 1.045 | 1.042 |
| 0.50 | **1.133** | **1.049** | 1.045 | 1.057 |
| 1.00 | **1.113** | **1.055** | 1.028 | 1.087 |

Three results in one experiment: the artefact **requires** clone-size variation (absent at spread
0), it **scales** with it (−0.03 → −0.10 → −0.21), and the simulated magnitude **brackets the real
data** (−0.168 to −0.187). Two orthogonal channels, each fixed by its own correction.

### 4. Two corrections, both exact

Neither is an approximation, and neither is a post-hoc regression that would delete real biology
along with the confound.

| correction | why it is exact |
|---|---|
| **clone-size-stratified permutation** | a patch is exchanged only with a patch of the same physical footprint in the same tile, so fitness is conditioned out *by construction*; the contrast becomes "given a donor clone of this size, here, does its identity matter?" |
| **degree partialled out of the outcome** | band-wise weighted degree is **label-invariant** — a sum of edge weights, independent of which gene any donor carries — so removing it before accumulation leaves the permutation test exact |

A third, optional correction removes **recipient cell size**, because the geometry channels are not
size-invariant (1st-neighbour distance correlates +0.47 with `cell_area`, percent touching −0.25):
a perturbation that merely enlarges its neighbours would otherwise register as spatial.

### 5. The corrections work *(Fig 1d, Fig 2)*

*(§11d.5, `vn_densecheck.py`)* — pure-density synthetic through each pipeline:

| pipeline | λ | genes called |
|---|---|---|
| original | **2.926** | **247** |
| + degree | 1.155 | 10 |
| + degree and clone-size | **1.141** | **7** |

**97% reduction in manufactured calls.**

### 6. They recover signal rather than erasing it

This is the check that separates a correction from a blunt filter. *(§11d.8)*

| | original | corrected | + size-invariant |
|---|---|---|---|
| genes called | 278 | 221 | 199 |
| guide concordance (called genes) | 0.567 | **0.583** | — |
| Funk → PERISCOPE-HeLa β_geom replication | +0.142 (p 4e−5) | **+0.215 (p 4e−8)** | **+0.210 (p 3e−7)** |

Removing the artefact **raises** cross-dataset replication by 50% in effect size and three orders
of magnitude in p, and raises reagent reproducibility, while calling fewer genes. A correction that
merely deleted signal would do the opposite. The geometry replication also survives conditioning on
cell size, so it is genuine local packing rather than neighbour enlargement.

### 6b. The correction recovers TRUTH, not merely fewer calls *(Fig 2a-c)*

Removing artefacts is not the same as getting the right answer — a method that calls nothing has
no false positives. The test that decides it: put a **known** spillover and the confound in the
same data, and ask which estimator recovers the true senders.

At a spillover magnitude of 0.05 (the realistic regime — donor gene composition explains 0.0049%
of held-out variance on real data), 8 replicates, 400 genes, half true senders:

| estimator | power | FDR | corr with truth | RMSE |
|---|---|---|---|---|
| naive | 28.4% | 3.1% | 0.756 | 0.0416 |
| **fitness-stratified** *(the shipped fix)* | 30.6% | **5.3%** | 0.756 | 0.0416 |
| +clone-size | 30.7% | 2.8% | 0.756 | 0.0416 |
| +degree | 52.4% | **1.0%** | **0.874** | **0.0242** |
| **corrected** | **57.0%** | 2.6% | **0.874** | **0.0242** |

**Power doubles, RMSE falls 42%, and the shipped fitness-stratified null delivers none of it.**
At large effects every estimator converges, which is why the artefact has gone unnoticed: it only
matters in the regime these screens actually occupy.

A structural point falls out of the same table. The permutation null governs **calibration** —
power and FDR — while only conditioning on degree changes the **point estimate**. Rows sharing a
degree treatment have identical corr and RMSE. Fixing the null alone cannot fix a biased estimate.

### 7. The null result is a bound, not an absence *(Fig 2d)*

*(§11e, `vn_spike.py`)* — a known spillover spiked into the contact band of the **real** data and
recovered with the **ordinary** pipeline:

| δ (per-cell residual SD) | 0.02 | 0.05 | 0.10 | 0.20 |
|---|---|---|---|---|
| power | 7.7% | 31.3% | **96.7%** | 100% |

Contact spillover above ~0.1 residual SD is **excluded** for the genes tested.

### 8. Effects replicate across screens once measured in a common basis

In a hand-matched 30-feature space shared by both screens *(§9 below)*: magnitude Spearman
**+0.196** (Funk↔PERISCOPE-HeLa) and **+0.116** (↔A549), roughly **7× the per-dataset-PC estimate**;
direction cosine z = **+5.9** within cell line, +0.1 across. Effect magnitude is conserved across
cell lines; effect direction is cell-line specific.

### 8b. What survives, on three screens

Corrected estimator, Funk: **199–221 genes**, λ_OR 1.15, **zero OR cutting-control calls**, band
decay 189/139/31. Phenotype and geometry calls are largely separable (101 phenotype-only,
63 geometry-only), and **45–49 of the baseline's 75 signalling genes are recovered** — KCTD10,
CUL3, CFL1, ARIH1, ATP2A2, CAND1, the CNOT complex.

Calibration transfers with **zero parameter changes**: λ_OR 1.140 / 1.151 / 1.150 on Funk,
PERISCOPE HeLa and A549 — two cell lines, two imaging panels, two pixel sizes, a fourfold change in
library size.

---

## What the paper should and should not claim

**Should:**
1. A named, quantified, *general* failure mode of the standard spatial-interference estimator.
2. Two exact corrections with a proof-of-concept on synthetic ground truth and a 97% reduction.
3. Evidence the corrections recover rather than destroy signal (replication and reagent
   concordance both rise while hit count falls).
4. A detection limit that makes the remaining null interpretable.
5. A practical recipe: *run your pipeline on a density-driven synthetic outcome; if it calls genes,
   you have this problem.*

**Should not:**
1. That spatial signatures add functional information beyond autonomous profiles — tested on 9
   priors and 3 screens; A+S⊥ helps on 1/9 Funk, 0/9 HeLa, 0/9 A549.
2. That the *direction* of a phenotype effect is conserved across cell lines — it is not
   (HeLa↔A549 z = +0.1). Only effect magnitude transfers across lines; direction transfers only
   within a line.
3. Causal spillover. The grade is **design-calibrated spatial response** throughout.
4. That the geometry signal is signalling: zero secreted, ECM or growth-factor genes among the
   calls, before or after correction.

---

## 9. The gap is now closed: effects DO replicate in a common basis

The phenotype channels appeared not to replicate across screens — but they were never measured in
a comparable space. The 40 PCs are fitted separately per dataset, so channel *k* means something
different in each, while the four geometry channels are identical physical quantities.

The two feature tables share **no feature names at all** (`nucleus_dapi_int` vs
`Cells_AreaShape_Area`), but **30 features are the same physical quantity** and can be matched by
hand: 16 AreaShape measures (area, perimeter, eccentricity, solidity, compactness, extent,
major/minor axis, cell and nucleus) and 14 DAPI intensity moments. Re-running the contact-band
neighbour effect in that common basis *(`vn_shared.py`)*:

| Funk (HeLa) ↔ | direction cosine | z vs gene-label null | magnitude Spearman | *(per-dataset PCs, for comparison)* |
|---|---|---|---|---|
| **PERISCOPE HeLa** *(same cell line)* | **+0.0369** | **+5.9** | **+0.196** | *+0.027* |
| PERISCOPE A549 *(different line)* | +0.0007 | +0.1 | **+0.116** | *+0.016* |

Two conclusions, and the first reverses an earlier one.

**Magnitude replicates across screens, ~7× better than the per-PC analysis suggested** (+0.196 and
+0.116 against +0.027 and +0.016). The earlier "phenotype effects do not replicate" was largely an
artefact of comparing incommensurable bases, not a property of the biology.

**Direction replicates within cell line but not across it** (HeLa↔HeLa z = +5.9; HeLa↔A549
z = +0.1). That is the pattern real biology should show: *whether* a gene perturbs its
neighbourhood is conserved; *what the perturbation looks like* is cell-line specific.

This materially strengthens the claim. The corrected estimator recovers spatial effects that
reproduce in an independent screen, in a common measurement space, against a permutation null —
which is the reproducibility evidence the work previously lacked.

## Immediate consequence for the existing pipeline

The shipped Step 19/20 hit lists were produced with the uncorrected estimator. **They should be
re-derived.** `vnext/vn_corrected.py` is a drop-in replacement that reuses the same sufficient
statistics.
