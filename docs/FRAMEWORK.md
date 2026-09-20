# Spatial phenotype analysis for optical pooled screens — the framework

*Supersedes the block-by-block description in STEP19_ENCODER.md. Code `s20/`, artefacts
`/mnt/SPATIAL/step20/`.*

## The reframing: this is causal inference under network interference

What we built as "four spatial feature blocks" is a known object. The sum
`Σ_j K(d_ij)·β_g(j)` is an **exposure mapping**; τ_g is a **spillover effect**; the clone patches are
**clustered interference**; the clone-label permutation is a **randomization test under a known
assignment mechanism**. Adopting that vocabulary does more to unify the framework than any
rewrite, because the four blocks stop being separate estimators and become parameters of one
interference model:

| our name | interference name |
|---|---|
| α | direct (own-treatment) effect |
| β | spillover effect under exposure mapping K |
| γ | effect modification by local context |
| δ | dispersion under interference |

And the design is unusually strong for this literature: in a pooled screen the neighbour's genotype
is assigned by transduction and seeding, so the **assignment mechanism is known and randomized**.
Most network-interference work is observational.

## The model

```
y_i          = α_g(i) + Σ_j K(d_ij)·β_g(j) + γ_g(i)·c_i + u_p(i) + ε_i
log var(ε_i) = ψ      + Σ_j K(d_ij)·δ_g(j)
```

α is estimated first (per-sgRNA global mean, `GM.npy`) and subtracted, so every neighbour statistic
is a **score on the residual** — β conditional on the ego's own effect, which four separate
estimators could not deliver. Measured: α carries only **1.15 %** of cell-level phenotype variance,
so this buys correctness rather than power.

## Clonality is the identifying assumption, not a nuisance

The natural experiment requires the neighbour's genotype to be as-if randomized. Clonal outgrowth
breaks that: **27.9 % of contact edges join same-guide cells in Funk (54× the permutation null),
45.9 % in PERISCOPE (765×)**. Roughly half the contact graph of a genome-wide screen is clonal.

The design is **cluster-robust, not cluster-collapsed**: every non-same-guide pair enters the
estimator (local dose preserved), and the patch label decides only what gets swapped in the
permutation. Deduplicating to one cell per alter patch — the obvious fix — discards real exposure;
negligible in Funk (dose ≥ 2 on 0.0149 % of exposed cells) but severe in PERISCOPE.

**This also defeats SpatialProp's central trick.** Zeroing the centre node's features forces a
purely non-cell-autonomous prediction in tissue, but in a pooled screen the centre's clone-mates sit
adjacent, so the model reads its genotype off the neighbourhood and rebuilds the cell-autonomous
channel. Masking features does nothing when the genotype is legible from the graph. Fix: mask at the
**patch** level, exclude same-guide neighbours at every hop.

**Post-mitotic falls out with no special case.** With no outgrowth, connected components of
same-guide cells within contact range are singletons, patch permutation degrades to cell
permutation, and the effective sample size rises to ~n cells. Clonality is *measured* (the fold
enrichment above), never assumed. Not yet validated on real post-mitotic data.

## Mediation — the only question that matters

τ_g = τ_direct + τ_geometry. Verified in `s12_feat.py`: the phenotype is winsorised, tile-demeaned,
and **residualised on cubic radial position plus `cell_first/second_neighbor_distance`,
`cell_number_neighbors_1`, `cell_percent_touching_1` and their squares**. So β on the phenotype has
always been τ_direct — the mechanical path was already conditioned out.

What was never measured is the mechanical path itself, so Step 20 carries the ego's geometry as four
additional outcome channels:

- **β_pheno** large, **β_geom** ≈ 0 → cannot be explained mechanically → signalling candidate
- **β_geom** large, **β_pheno** small → crowding

Caveat that does not go away: randomizing the neighbour's genotype does **not** randomize the
mediator, so this is a principled bound, not proof.

## What the exposure-mapping impossibility result does and does not say

[On the Impossibility of Specification Testing of Interference Models Based on Exposure
Mappings](https://arxiv.org/html/2605.09726) (2026) proves that worst-case Type I and Type II error
rates sum to one for any specification test of such models, ruling out a *uniformly consistent*
test. An earlier draft of this document treated that as a ceiling on the whole design. **It is not.**
Reading the paper rather than a summary of it:

1. **Estimation is untouched.** The result concerns *testing whether an exposure mapping is
   correctly specified*. The estimand τ_g(K) — the effect of a gene-*g* cell within 16 µm — is
   identified by randomization for **any fixed K**. Misspecification means τ_g(K) is not the total
   true spillover; it remains a well-defined causal contrast that we can estimate and bound.
2. **The impossibility is over *unrestricted* alternatives.** It is a minimax statement across all
   exposure mappings, all sample sizes, bounded outcomes, and alternatives maximally separated from
   the null. The authors state the remedy directly: *"Informative specification tests must therefore
   restrict the alternative model against which they seek to attain power."*
3. **Restriction restores possibility** — the same paper exhibits a uniformly consistent test for
   no-interference versus a network-linear-in-means model.

**Our band series is such a restriction, and it is signed.** A real contact-range effect must
*weaken* across the 0–15.94 / 15.94–23.90 / 23.90–31.87 µm bands while the neighbour count rises
24× and 32×; a technical gradient, batch effect or residual spatial autocorrelation must
*strengthen*. That is a directional alternative, not an arbitrary one, so it sits in the regime
where consistent testing exists. It should be reported as the specification test, not as an
apology.

What genuinely remains outside this design is **mediation**, not identification: randomizing the
neighbour's genotype does not randomize the geometric mediator. That — not the impossibility
result — is the argument for the co-culture arm.

*(Method note: the Hoshino & Yanagi nested-mapping test and the partial-identification work below
are cited from abstracts and search summaries, not yet read in full. Verify before relying on them.)*

## Adopted from the 2026 literature

> **Provenance warning.** Except where marked *verified*, everything in this section is cited from
> abstracts or search summaries. Treat each as a lead, not an established fact. Still unchecked:
> whether SpatialProp truly lacks a position-permutation null (asserted from reading its repo, never
> confirmed against the paper), and the Haghighi and CRISPR-StAR / Spatial Perturb-seq claims.

**MISTy does NOT prefigure this framework — checked, and an earlier claim here was wrong.**
`mistyR`'s documentation is explicit that the juxtaview and paraview predict a cell's marker from
its **neighbours' marker expression**: *"The juxtaview … captures the expression of all markers
available in the intraview within the immediate neighborhood of each cell."* The predictor is
expression, not a randomized treatment.

| | MISTy | here |
|---|---|---|
| predictor | neighbours' **expression** | neighbours' **randomized genotype** |
| estimand | associational variance explained (R²) | causal spillover under known assignment |
| inference | cross-validated p-value on R² gain | permutation over treatment labels |
| dispersion | mean only | δ variance model |
| clonality | not applicable in tissue | the identifying assumption |

What is genuinely shared is the multi-scale view idea — immediate neighbourhood versus
distance-weighted radius. The causal layer is not shared, and it is the part that makes a pooled
screen different from observational tissue. An earlier draft of this document cited MISTy as
evidence that the framework was "an assembly of known parts"; that was an over-correction based on
a search summary rather than the source.

- **Nested exposure-mapping specification tests** — [Hoshino & Yanagi, *J. Appl. Econometrics*
  2026](https://onlinelibrary.wiley.com/doi/10.1002/jae.70076): conditional randomization tests
  exploiting the hierarchy of nested mappings, sequential with FDR control. Our three distance bands
  are exactly such a family (contact ⊂ +near ⊂ all); this replaces the hand-run band placebo.
- **Held-out dispersion fitting** — [Practical Deep Heteroskedastic Regression
  2026](https://arxiv.org/abs/2603.01750), [Pathologies of Deep Heteroskedastic
  Regression](https://arxiv.org/pdf/2306.16717): representation collapse and variance overfitting
  are the named failure modes. δ is currently fitted on the same cells as the mean — the exact setup
  warned about. Fit it on the held-out plates.
- **ML-assisted variance reduction** — [arXiv 2606.08853](https://arxiv.org/abs/2606.08853):
  CUPED-style adjustment using a learned predictor of the ego's phenotype from its own features.
  Valid because it uses no treatment information; α-subtraction is the crude version.
- **Set encoders, depth 1** — [Graph Set Transformer 2026](https://arxiv.org/abs/2606.05116),
  SetNorm / Deep Sets++. Matches the measurement that depth-2 message passing is catastrophic
  (ESS 2.6).

**Not adopted:** microscopy foundation models (STED-FM, C3R, SAM derivatives). The bottleneck is
identification and effective sample size, not representation — Step 16 showed residualised spatial
retrieves at the permutation floor, so a better image encoder cannot help.

## Validation ladder

| level | what it kills |
|---|---|
| position permutation | model learning spatial autocorrelation instead of genotype |
| clone-label permutation | non-independence of sibling cells |
| **fitness-stratified** clone-label permutation | growth-rate mismatch between the library and the OR controls (**partial: β_geom 2.27 → 1.83, not 1.0**) |
| OR cutting-control λ | the double-strand-break response; must sit at 1.0 |
| band / placebo annuli | a real effect *weakens* as neighbour count rises 24× and 32× |
| held-out plates | LaC024A–D select, E/F + 025A/B report |
| **arrayed co-culture** | **the confound itself — the only level not bounded by the impossibility result** |

Co-culture: knockout and wild-type differentially labelled at low density; test whether wild-type
cells *touching* a knockout differ in **mean** (β) and in **spread** (δ), with transwell and
conditioned-medium arms separating contact-dependent from secreted. Eight genes, one plate.
Everything above exists to choose those eight well.

---

## Results — the unified model (Step 20)

5,021 genes × 220 components (3 bands × 44 channels, plus 44 dispersion, plus 44 moderation),
100 clone-label permutations. Bonferroni |z| > 5.469 over 1,104,620 tests.

Two nulls were run and both are reported below: the original clone-label permutation with
genomic-control deflation on the geometry channels, and the fitness-stratified permutation that
replaces it. Where they disagree, the disagreement is the result.

### The fitness-stratified null (the principled fix, run)

λ_OR is inflated on every **geometry-linked** channel — old block D (4.24), then β_geom (2.27), then
δ_geom (1.54). The cause is not miscalibration of the statistic: in a library of 5,072
**fitness-conferring** genes the average clone carries a growth defect while the olfactory-receptor
cutting controls grow normally, so OR genes genuinely differ from baseline on any
proliferation-sensitive quantity. Confirmed across datasets: both genome-wide PERISCOPE screens,
where most genes are non-essential, give λ_D = 1.77 and 1.67 against Funk's 4.24.

The fix is to permute patch → gene labels **within strata of tile × gene cell-count quartile**
(`s20_strat.py`, 235,277 strata, median 46 patches each, 10 singletons), so the null is matched on
the quantity that drives the inflation. 100 draws.

| block | λ_OR, unstratified | λ_OR, fitness-stratified | genes | OR calls |
|---|---|---|---|---|
| **β_pheno** (τ_direct) | 1.033 | **1.057** | 193 | **0** |
| β_geom (mechanical path) | 2.268 | **1.825** | 225 | 2 |
| **δ_pheno** (dispersion) | 0.868 | **0.845** | 62 | **0** |
| δ_geom | 1.541 | 1.622 | — | 0 |
| **γ_pheno** (moderation) | 1.114 | **1.073** | 237 | **0** |

**The fix is partial and must be reported as partial.** β_geom moved 2.268 → 1.825, not to 1.0.
Cell count explains roughly half the geometry inflation; the remainder is not a null-matching
artefact. Two candidate residual causes, neither tested: the fitness proxy (total cells per gene)
conflates growth rate with transduction efficiency and with death timing, and the geometry channels
are heavy-tailed independently of fitness. δ_geom got marginally *worse* (1.541 → 1.622), which is
consistent with the residual being distributional rather than confounding.

Every phenotype channel is unaffected by stratification and calibrates against the cutting controls
with **zero control calls** — which is the evidence that stratifying fixed a confound rather than
just shrinking everything.

### The mediation split

| | GC-deflated null | fitness-stratified null |
|---|---|---|
| β_pheno significant | 213 | 193 |
| …β_geom also significant (**mechanical**) | 58 | **107** |
| …β_geom ≈ 0 (**no mechanical path**) | **155** | **86** |

Neither number is the answer. GC deflation is conservative for calling something mechanical, so 155
is an **upper** bound — as stated before the stratified run, and the correction is large. But β_geom
is still inflated at λ_OR = 1.83 under stratification, so its threshold is anti-conservative and 86
is a **lower** bound.

> **The non-mechanical set is bounded between 86 and 155.** It cannot be pinned tighter without a
> geometry null that actually calibrates.

**What survives the choice of null: 75 genes** classified signalling under *both*
(`/mnt/SPATIAL/step20/signalling_robust.csv`). That is the number to report.

| gene | β_pheno | β_geom | δ_pheno |
|---|---|---|---|
| KCTD10 | 14.56 | 3.72 | 10.94 |
| CUL3 | 14.41 | 3.38 | 8.17 |
| CFL1 | 14.36 | 3.35 | 8.90 |
| PSMC6 | 13.99 | 3.44 | 8.16 |
| ARIH1 | 11.04 | **1.34** | 5.28 |
| ATP2A2 | 6.16 | 3.60 | 2.63 |

(stratified null; most of the proteasome sits in this set alongside PSMC6)

The split stays mechanistically coherent under the stricter null, which is the main evidence it
measures what it claims. **Mechanical under both**: ITGAV (β_geom 15.41), DNM2 (13.80), ITGB5
(12.60), TLN1 (11.48), RBX1 (9.87), RRM1 (15.09) — integrins, talin, dynamin, i.e. exactly the genes
whose loss should physically rearrange neighbours.

**KCTD10 remains the strongest single case**: largest β_pheno/β_geom ratio among high-effect genes
and the largest dispersion term of any gene (δ = 10.94). It is the CUL3 substrate adaptor for RhoB
with a documented junction-integrity role; CUL3 classifies identically, which is internal
corroboration rather than a lone hit.

**Three genes flip to mechanical under the stricter null**: CAPZB (β_geom 4.13 → 5.94), ATP2C1
(4.05 → 7.23), PAK2 (5.25 → 7.94). All three sat just below the old threshold. Since the stratified
null is the better-calibrated of the two, **the flip is evidence against them**, and the earlier
write-up naming CAPZB and ATP2C1 as signalling candidates is superseded. Note that this splits the
actin regulators — CFL1 robustly signalling, CAPZB and PAK2 flipping — a real distinction the
encoder draws, but not one worth interpreting until β_geom calibrates.

**RAB26, GGPS1 and GLI1 stay out of β entirely** (2.7–3.2, below threshold) while retaining
dispersion (δ = 8.05, 5.79, 4.73). They were never mean-shift senders; the unified model keeps them
in δ and correctly declines to call them in β — which the four-estimator version could not do.

### What the dispersion channel is doing

δ_pheno is the best-calibrated block in the model (λ_OR 0.845, zero OR calls, and *unchanged* by
stratification), and it is large for most of the robust core (KCTD10 10.94, CFL1 8.90, RBX1 8.39).
These perturbations change the **heterogeneity** of the neighbourhood response, not only its mean.
Because δ is the channel least contaminated by the fitness confound, it is the most trustworthy
signal in the model and the one least dependent on the 86–155 bound above.

**Caveat, unresolved**: δ is currently fitted on the same cells as the mean — the exact setup the
deep-heteroskedastic literature warns produces optimistic dispersion estimates. Held-out dispersion
fitting is pending and no δ claim should go to print before it.
