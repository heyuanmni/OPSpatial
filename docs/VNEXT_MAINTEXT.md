# Spatial interaction features from optical pooled screens: approach, limits, and what the data support

*Main-text draft. Figures: [1](figures/figure1.svg) · [2](figures/figure2.svg) ·
[3](figures/figure3.svg) (SVG/PDF/PNG in `docs/figures/`). Every number traces to
[VNEXT_RESULTS.md](VNEXT_RESULTS.md); methods in [VNEXT_METHOD.md](VNEXT_METHOD.md).*

---

## Introduction

Optical pooled screening (OPS) images hundreds of thousands to millions of cells whose genotypes
are read out in situ, and analysis to date treats each cell as an independent observation of its
own perturbation. That discards something the platform uniquely provides: every cell sits in a
neighbourhood of cells whose genotypes are also known, and whose assignment to that neighbourhood
was randomised by transduction and seeding. A pooled optical screen is therefore a large
natural experiment in cell–cell interaction — in the Funk screen, 30.7 million cells and
2.0 × 10⁸ neighbour pairs — and none of that structure enters standard analysis. Non-cell-autonomous
effects, by construction, are invisible to it.

Asking whether perturbing gene *g* changes the cells next to it is attractive for a second reason:
the exposure is randomised. Most inference about cell–cell interaction is observational, drawn from
tissue where neighbourhood composition is confounded with everything else. Here the neighbour's
genotype is assigned by a process independent of the recipient. The estimand — the effect on a cell
of having a gene-*g* cell within 16 µm — is identified by that randomisation for any fixed exposure
mapping.

The obstacle is that the same screens are clonal. Perturbed cells divide in place, so a cell's
neighbours are disproportionately its own siblings. In Funk, **52% of contact-range neighbour pairs
share a guide, a 106-fold enrichment over a null that breaks clone structure**, and the enrichment
decays with distance (71-fold at 16–24 µm, 39-fold at 24–32 µm; **Fig. 1a**). Clonality is not a
nuisance to be removed but the identifying assumption itself: it determines which donor–recipient
contrasts are independent. Below we develop an estimator for this setting, show that the obvious
version of it fails in a specific and quantifiable way, correct it, establish what effect sizes it
can detect, and report what the existing screens do and do not support.

## The naive estimator manufactures gene-specific calls from clone structure

The natural estimator averages a recipient outcome over the neighbours of each perturbation and
calibrates it against a permutation of donor labels within imaging fields. We first asked whether
that construction is sound, by removing the biology: keeping the real graph, the real clone
membership and the real per-gene clone-size distributions, and replacing only the recipient outcome
with one containing no gene-specific spatial signal. Any structure the estimator then reports is
necessarily artefactual.

It reports a great deal. With iid noise as the outcome, the estimator's per-gene |*z*| already
correlates with clone size at ρ = −0.168, against −0.187 on real data. With an outcome driven only
by local cell density — and no gene-specific term whatsoever — it calls **247 genes at genomic
inflation λ = 2.93**, against 278 calls on the real data (**Fig. 1b**). Comparing the two hit
lists, **92 of the 278 real calls (33%) are also called on the pure-density outcome** (expected by
chance 13.7; Fisher odds ratio 14.6, *P* = 1.9 × 10⁻⁵⁶).

Two mechanisms produce this. First, the permutation null replaces a gene's clones with
average-sized clones drawn from the same fields, so observed and null statistics are computed over
different clone-size distributions whenever growth varies by gene. Second, the estimator conditions
on nothing: local density explains 2.49% of held-out recipient variance against 0.0049% for donor
gene composition, roughly 500-fold more, so any gene whose clones occupy atypical density is
displaced systematically.

A simulation sweep confirms that this is a property of clonal screens rather than of one dataset
(**Fig. 1c**). With no true spillover anywhere, the artefact is **absent when clone size does not
vary by gene** and grows monotonically with that variation (ρ = −0.03, −0.10, −0.21 at increasing
fitness spread), reaching the magnitude measured on real data. The two mechanisms are separable:
clone-size variation drives the correlation, outcome–density coupling drives λ inflation, and
neither correction substitutes for the other.

## Two exact corrections

Both confounds admit corrections that preserve the exactness of the randomisation test, which
matters because the alternative — regressing the gene-level statistic on fitness — would delete
genuine biology along with the artefact. Proteasome or ribosome loss can plausibly produce a real
spatial phenotype, and a fitness regression cannot distinguish that from the confound.

We instead **stratify the permutation on donor clone size**, so a clone is exchanged only with a
clone of the same physical footprint in the same field. Fitness is then conditioned out by
construction and the contrast becomes: *given a donor clone of this size, here, does its identity
matter?* Separately we **partial band-wise weighted degree out of the recipient outcome**. Degree
is a sum of edge weights and does not depend on which gene any donor carries, so it is invariant
under the permutation and removing it leaves the test exact. A third, optional correction removes
recipient cell size, because the geometry channels are not size-invariant (first-neighbour distance
correlates +0.47 with cell area): a perturbation that merely enlarges its neighbours would
otherwise register as spatial.

Applied to the pure-density outcome, the corrections reduce false calls from **247 to 10 (degree
alone) and to 7 (both)**, with λ falling from 2.93 to 1.14 — a **97% reduction** (**Fig. 1d**).

## The corrections recover true effects, not merely fewer effects

Removing artefacts is not the same as being right; an estimator that calls nothing has no false
positives. We therefore placed a **known** spillover and the confound in the same data and asked
which estimator recovers the true senders.

At large effect sizes every estimator converges, which is why the problem is easy to miss. At the
effect sizes these screens actually occupy, the corrections are decisive. With spillover set to
0.05, across eight replicates of 400 genes half of which are true senders, power rises from 28.4%
to **57.0%** — roughly two-fold (**Fig. 2a**) — while the false-discovery rate at that effect size
falls from 3.1% to 1.0% for degree conditioning (**Fig. 2b**), and the root-mean-square error of
the estimated effect falls **42%**, from 0.0416 to 0.0242 (**Fig. 2c**).

The shipped alternative — stratifying the null on each gene's total cell count — achieves none of
this (power 30.6%, FDR 5.3%, RMSE unchanged). A structural reason emerges from the same comparison:
**the permutation null governs calibration, while only conditioning on degree changes the point
estimate.** Estimators sharing a degree treatment have identical RMSE regardless of their null
(**Fig. 2c**, two curves for five estimators). Fixing the null alone cannot fix a biased estimate.

## What effect sizes these screens can resolve

A null result is uninterpretable without a detection limit, so we spiked a known spillover into the
contact band of the real data and recovered it with the ordinary pipeline. Power is 7.7% at 0.02
per-cell residual standard deviations, 31.3% at 0.05, and **96.7% at 0.10** (**Fig. 2d**). Contact
spillover larger than roughly one tenth of a cell's residual standard deviation is therefore
excluded for the genes tested; below about 0.02 s.d. the design is blind. This converts the absence
of large effects from an absence of evidence into a bound.

## What the existing screens support

Applied across three screens — Funk HeLa and PERISCOPE HeLa and A549, two cell lines, two imaging
panels, two pixel sizes, a fourfold difference in library size — the corrected estimator calibrates
against olfactory-receptor cutting controls at **λ = 1.140, 1.151 and 1.150 with zero control
calls**, with no parameter changes (**Fig. 3a**).

Whether *effects themselves* reproduce requires care, because the two screens share almost nothing
directly: their CellProfiler feature tables have no column names in common, and **DAPI and
phalloidin (F-actin) are the only two stains both panels image** (Funk additionally images tubulin;
PERISCOPE additionally images ER, ConA, Mito and WGA). We therefore compare in a **44-feature shared
basis** built only from quantities that are physically identical in both — 16 segmentation-derived
shape measures, 14 DAPI intensity moments and 14 phalloidin intensity moments — applying the same
exact degree correction on each side, so that any agreement cannot be the clone-density artefact of
Fig. 1 reproducing across two clonal screens. In this basis the **direction** of the per-gene
neighbour effect reproduces far beyond its permutation null within cell line (*z* = 7.0, Funk HeLa
vs PERISCOPE HeLa) and is roughly three-fold weaker across it (*z* = 2.2 vs A549), while an
autonomous positive control replicates strongly across both cell lines (**Fig. 4a**). The actin
channel is essential to this: on DAPI features alone the same test gives *z* = 5.2, and adding
phalloidin raises it to 7.0.

What is this reproducible signal, biologically? A channel decomposition is decisive (**Fig. 4c**):
the reproducible effect is carried overwhelmingly by neighbours' **DNA content**, and the genes that
drive it are ribosomal and translation genes — among the top 3 % of genes by DNA-channel neighbour
effect, 69 of 152 are ribosomal/translational (odds ratio 10.5, *P* = 2×10⁻³⁵). This is the
signature of **spatial cell competition**: perturbing a cell's ribosome or proteostasis machinery —
the classic *Minute* "loser" genotype — reproducibly shifts the cell-cycle and DNA-content state of
its neighbours. A preranked GSEA of the DNA-channel neighbour effect is enriched at FDR ≈ 0 for the entire translation/ribosome-biogenesis programme (cytoplasmic translation NES 3.4; **Fig. 4e**), whereas GSEA on the cross-screen replication score alone yields no significant term. Restricting to genes with a significant shared-channel neighbour effect roughly
doubles the per-gene directional agreement (**Fig. 4b**), and none of this is explained by
essentiality *per se*: replication is flat against per-gene clone size (Spearman −0.03) and survives
a fitness-matched permutation, so it is a spatial *interaction*, not a global fitness score.

We tested directly whether the reproducible genes are classical intercellular-communication genes,
and they are **not**. Against a comprehensive external annotation of intercellular roles (OmniPath
intercell, aggregating CellPhoneDB, CellChatDB, Adhesome and others), the top replicating genes are
not enriched for any contact or paracrine communication role (adhesion, cell adhesion, tight and gap
junction, ligand, receptor, ECM; all *q* > 0.5, fitness-controlled *P* = 0.50 for contact roles).
The recovered non-cell-autonomous biology is competition and crowding, not ligand–receptor or
junctional signalling — and paracrine phenotypes would in any case be invisible in a shared readout
limited to DNA content, F-actin and morphology.

Pathway-level structure does **not** survive this test. In Funk the corrected calls partition
cleanly: genes affecting neighbours' phenotype without affecting their packing are enriched for the
proteasome and ubiquitin pathway (odds ratio 8.65, *q* < 0.001), while genes affecting packing
without phenotype are enriched for translation machinery (odds ratio 14.4, *q* < 0.001), each
depleted in the other set. The dissociation is attractive — both gene classes are maximally
essential, so a pure fitness confound would affect them identically — but it does not replicate.
Measured on a common continuous scale, the proteasome→phenotype effect is +0.158 in Funk and
−0.008 and +0.013 in the two PERISCOPE arms, **against a minimum detectable effect of 0.118 at 80%
power**, so this is genuine non-replication rather than insufficient power. Translation→geometry
replicates only partially and only in the matched cell line (+0.286 Funk, +0.084 HeLa, *P* = 0.004;
−0.031 A549) (**Fig. 3d**).

We therefore do not claim a validated pathway-level result, and we are explicit about the
*granularity* at which the signal does reproduce. What survives independent testing is the
**structure** of the non-cell-autonomous signal, not the individual calls: the corrected estimator
is calibrated across three screens; the **direction** of its neighbour effects reproduces within
cell line in the shared DAPI+actin morphology space (*z* = 7), concentrated in the actin channel and
in cell-junction genes; and it excludes contact spillover above 0.1 residual standard deviations.
The per-gene *hit list* does not transfer one-to-one — Funk's corrected hits carry only weakly
elevated neighbour magnitude in PERISCOPE's native phenotype (*P* = 0.08) — so gene-level
enrichments from a single screen remain hypotheses. The absence of secreted- or receptor-gene
enrichment is a measurement limit, not a biological result: the shared cross-screen readout spans
only DNA content, F-actin and morphology, so paracrine phenotypes are unobservable here.

## Discussion

The spatial signal in these screens is real but small — donor gene composition explains 0.005% of
held-out recipient variance, against 2.5% for local density alone. That ratio is the central
practical fact. It is why the artefact described here dominates the naive estimator, why it
vanishes at large simulated effect sizes, and why per-gene claims from a single screen are fragile.
It also sets expectations for the platform: OPS can bound cell-contact spillover and can rank
perturbations reproducibly by effect magnitude, but resolving pathway-level interaction biology
will need either substantially more cells per perturbation or a designed co-culture arm in which
the donor–recipient contrast is built in rather than inferred.

Two general lessons carry beyond this dataset. First, in any clonal screen, a permutation null
that shuffles perturbation labels without matching clone size is not exchangeable in the way it
appears to be, and the resulting inflation is invisible unless the pipeline is run on outcomes
known to contain no signal — a diagnostic we recommend as routine. Second, calibration and
estimation fail separately: a correctly calibrated null does not make a confounded point estimate
unbiased, and the two require different fixes.

---

## Figure legends

**Figure 1 | Clone structure causes a neighbour-mean estimator to manufacture gene-specific calls.**
**a**, Fraction of neighbour pairs sharing a guide, by distance band, in the Funk screen; numbers
give the enrichment over a permutation null that breaks clone structure. **b**, Genes called when
the recipient outcome is replaced by one containing no gene-specific spatial signal, on the real
graph and clone structure: iid noise, an outcome driven only by local density, and the same
density outcome under a clone-size-stratified null. Dashed line, calls on real data. **c**,
Simulation sweep with no true spillover anywhere: correlation between per-gene |*z*| and clone
size, as gene-specific fitness spread increases. Dotted line, the value measured on real data.
**d**, False calls on a pure-density outcome under each correction.

**Figure 2 | The corrections recover true effects at the effect sizes these screens occupy.**
A known spillover and the confound are present together; 400 genes, half true senders, eight
replicates. **a**, Power to recover true senders against true spillover magnitude. **b**,
False-discovery rate at the smallest effect size; bars are mean ± s.d. over replicates. **c**,
Root-mean-square error of the estimated effect. Only two curves are visible because the
permutation null governs calibration while only degree conditioning changes the point estimate.
**d**, Detection limit on real data: a known spillover spiked into the contact band of the Funk
screen and recovered with the ordinary pipeline. Dotted line, 80% power.

**Figure 3 | What the existing screens support.** **a**, Genomic-control λ against olfactory-receptor
cutting controls, three screens, no parameter changes. **b**, Cross-dataset replication of
effect magnitude, comparing per-dataset principal components with a hand-matched basis of 30
features that are the same physical quantity in both screens. **c**, Replication of effect
direction in the common basis, within and across cell line; dotted line, *P* = 0.05. **d**,
Pathway-level enrichment measured on a common continuous scale. The Funk dissociation
(proteasome→phenotype, translation→geometry) does not replicate; dotted line, the minimum effect
detectable in PERISCOPE at 80% power.

**Figure 4 | The non-cell-autonomous signal reproduces across two independent screens as structure,
not as a hit list.** All panels use the 44-feature basis shared by Funk and PERISCOPE (16 shape + 14
DAPI + 14 phalloidin intensity moments), with the exact degree correction applied on each side.
**a**, Genome-wide replication of neighbour-effect *direction* (per-gene cosine vs a permutation
null), for DAPI-only vs DAPI+actin bases, raw vs degree-partialled, HeLa vs A549; dotted line,
*z* = 1.96. **b**, Mean per-gene direction cosine for the full shared-gene set versus DAPI-channel hits, actin-channel hits and the calibrated Funk corrected hit list; any hit definition replicates about twice as strongly as genome-wide, the genome-wide value being diluted by low-power PERISCOPE per-gene estimates. **c**, Reproducible cosine carried by
each channel subspace (shape, DNA, actin), showing the ribosome/translation signal loads on
neighbours' DNA content. **d**, Enrichment of the top-150 replicating genes for proteostasis terms
(UniProt; orange, *q* < 0.05) versus intercellular-communication roles (OmniPath intercell; grey, all
n.s.): the reproducible signal is proteostasis/competition, not ligand–receptor or junctional
communication. **e**, Preranked GSEA (GO:BP + Reactome + Hallmark) of the DNA-channel neighbour-effect ranking; the ten leading gene sets are the translation/ribosome-biogenesis programme, all at FDR ≈ 0. GSEA on the replication score alone gives no significant term (not shown).
