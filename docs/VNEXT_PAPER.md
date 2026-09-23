# Recovering non-cell-autonomous perturbation effects from optical pooled screens

*Working manuscript. Figure order: Fig. 1 method schematic; Fig. 2 calibration, correction and
reproducibility; Fig. 3 how spatial features contribute to perturbation analysis; Fig. 4 biological
validation; Fig. 5 structure of the non-cell-autonomous signal.*

## Abstract

Optical pooled screens (OPS) image hundreds of intrinsic features in every one of millions of
perturbed cells, together with each cell's position and its neighbours' identities. That spatial
information has been used to describe tissue architecture but not to ask a causal question the data
already contain: does perturbing a gene change the phenotype of the cells *around* it? We show that a
naive neighbour-mean estimator cannot answer it — clonal expansion couples a perturbation to its own
neighbourhood, and local density explains ~500× more residual variance than gene identity, so the
estimator manufactures gene calls from clone structure (implied false-discovery proportion 0.67 in
the geometry channels, two olfactory-receptor cutting controls falsely called). We introduce two
corrections that are *exact* under randomization inference — partialling out label-invariant
neighbour degree, and permuting perturbation labels only within clone-size strata — which restore
calibration (genomic-control λ 2.46→1.43, FDP→0) without erasing signal, as confirmed by spike-in
recovery (97% power at 0.1 residual s.d.). Applied to two independent genome-scale screens (Funk and
PERISCOPE) the corrected estimator recovers a reproducible non-cell-autonomous signal: measured in
the DAPI+F-actin readout the two screens share, the direction of the per-gene neighbour effect
replicates within cell line (z = 7.0) and is cell-line specific. The signal is spatial **cell
competition** — perturbing a cell's translation/ribosome-biogenesis machinery reproducibly shifts
the cell-cycle state of its neighbours (GSEA of the DNA-content channel: cytoplasmic translation
NES 3.4, FDR ≈ 0) — and not classical ligand–receptor or junctional signalling, which is unenriched
against a comprehensive external annotation. The spatial signature reproduces at the level of
directional structure and gene category, not individual gene calls, and adds little functional
information orthogonal to the autonomous phenotype. The result is a calibrated method that turns
existing image-based screens into a readout of non-cell-autonomous competition, with an explicit
account of what it can and cannot resolve.

## Introduction

Image-based pooled screens link a CRISPR perturbation, read out in situ, to a rich single-cell
phenotype for millions of cells. Analysis has been almost entirely **cell-autonomous**: each guide
is summarised by the average phenotype of the cells that carry it. Yet the same images place every
cell in a spatial context — who its neighbours are and which guides they carry — and so in principle
support a different question: the **non-cell-autonomous** effect of a perturbation on the cells
around it. No prior OPS analysis estimates this; we proposed to, and this paper is the result,
including the reasons it is harder than it looks.

The obstacle is clonal expansion. A perturbed cell's daughters sit adjacent to it, so a cell's
neighbourhood is enriched for its own genotype, and any neighbour-based estimator can read the
recipient's own perturbation off its surroundings and rebuild the autonomous channel. Compounding
this, local cell density is a first-order determinant of morphology and is itself perturbation-
dependent (a gene that changes fitness changes clone size and hence local packing). An estimator that
ignores these does not measure spillover; it measures clonality and density. We therefore treat the
problem as causal inference under network interference, and the contribution is threefold: a
diagnosis of exactly how the naive estimator fails, two corrections that are exact rather than
approximate, and a calibrated cross-screen application whose positive result is a spatial
cell-competition signal and whose negative results (no orthogonal functional information; no
classical signalling; no single-gene transfer) are stated as plainly as the positive one.

## Results

### A calibrated estimator of neighbour effects (Fig. 1)

We estimate, for each gene *g*, distance band *b* and phenotype channel, the mean deviation of a
recipient cell's phenotype attributable to carrying a band-*b* neighbour perturbed in *g*
(**Fig. 1a–c**). The phenotype is the cell-intrinsic representation `X40_total` — 40 principal
components of 137 winsorised, technically-corrected intrinsic features, with all coordinate-derived
neighbourhood features excluded so the outcome is not conditioned on post-treatment geometry
(**Fig. 1b**). The recipient's own autonomous phenotype is removed by cross-fitted, leave-one-plate-
out residualisation, so no in-sample guide mean leaks into the neighbour statistic (**Fig. 1d**).
Neighbour exposure is built as a sparse cell×gene×band tensor over three contact/near/far micron
bands, with same-clone edges handled explicitly (**Fig. 1c**). Inference is by randomization: whole
clone patches are permuted as units within design blocks, and calibration is read against
olfactory-receptor (OR) cutting controls, which cut the genome but cannot generate a true spatial
signal, and against non-targeting guides (**Fig. 1e–f**). The two corrections that make this valid
(**Fig. 1g**) are developed next.

### The naive estimator manufactures calls; two exact corrections restore calibration (Fig. 2)

Run on outcomes that contain *no* gene-specific spatial signal — the real graph and clone structure
but an iid-noise, pure-density, or pure-clone-size outcome — the naive estimator still produces gene
calls (**Fig. 2a**). A pure-density outcome yields 247 spurious calls, and 92 of the 278 real calls
(33%) fall in that artefact set (Fisher OR 14.6, p = 2×10⁻⁵⁶). The mechanism is visible in the
geometry channels, where the effect is largest: the naive estimator inflates to genomic-control
λ = 2.46 with an implied false-discovery proportion of **0.67**, and calls two OR cutting-control
genes that cannot carry real signal (**Fig. 2b**).

Two corrections remove this, both *exact* under the permutation null (**Fig. 2c**). First, band-wise
weighted neighbour **degree is label-invariant** — it does not depend on which gene any donor
carries — so partialling it out of the block-centred outcome before accumulation leaves the
randomization test exact while removing the density coupling. Second, permuting perturbation labels
**only within clone-size strata** conditions out fitness by construction rather than regressing it
away, so a genuinely fitness-entangled gene (e.g. proteasome loss) keeps whatever real spatial effect
it has. Together they take the geometry block from λ 2.46 to 1.43, FDP 0.67 to 0, and OR calls 2 to 0
(**Fig. 2b**), and reduce phenotype-channel calls from 278 to 221 while leaving calibration intact.

The corrections recover signal rather than erasing it. Spiking a known contact-band spillover into
the real data (real graph, clones and residuals) and recovering it with the pipeline gives a
detection curve with 7.7%, 31% and **97%** power at 0.02, 0.05 and 0.10 residual s.d. (**Fig. 2d**);
effects below ≈0.1 s.d. are excluded, which makes a null interpretable rather than merely
uninformative. Calibration holds unchanged across three screens (Funk HeLa, PERISCOPE HeLa and A549:
λ_OR 1.14/1.15/1.15, zero control calls; **Fig. 2e**). Finally, the neighbour effect **reproduces
across two independent genome-scale screens**: in the DAPI+F-actin feature basis the two screens
share (below), the direction of the per-gene effect replicates at z = 7.0 within HeLa and survives
the degree correction, and restricting to the well-powered screen's hit list — the two screens
differ ≈6× in cells per guide — roughly doubles the per-gene agreement (**Fig. 2f**).

### How spatial features contribute to perturbation analysis (Fig. 3)

We next ask what the spatial signature adds to a functional map of perturbations. Embedding single
cells by their **autonomous** phenotype, their **spatial** context (neighbourhood geometry, the mean
phenotype of contacting neighbours, local density and same-guide neighbour fraction), or **both**
(**Fig. 3a–c**) shows that the spatial representation is not noise — cells organise in it — but its
structure is largely aligned with clonal and density axes rather than revealing an independent cell
state (**Fig. 3c**, coloured by clonality and density).

Quantitatively, against CORUM and STRING the spatial signature `S` recovers functional relationships
above chance but **worse than the autonomous signature** `A` (CORUM mAP 0.109 vs 0.226; the loss is
consistent across nine priors), and combining them barely improves on `A` alone (A+S mAP 0.231,
Δ +0.005; **Fig. 3d**). The decisive test is orthogonalisation: the component of `S` orthogonal to
`A` and to organisation covariates, `S⊥`, carries almost no functional signal (mAP 0.033), and
`A+S⊥ ≈ A` (0.228 vs 0.226; **Fig. 3e**). Spatial features therefore largely re-measure axes the
autonomous phenotype already captures; their value is not orthogonal functional information but the
distinct **non-cell-autonomous** claim they license — that a perturbation changes *other* cells —
which autonomous profiling cannot make. A channel decomposition of the reproducible effect
(**Fig. 3f**) sets up the biology: for the translation/ribosome module it loads overwhelmingly on
neighbours' DNA-content channel (replication cosine 0.81, against 0.20 for actin), whereas the
adhesion/junction module is balanced across channels.

### The reproducible non-cell-autonomous signal is spatial cell competition (Fig. 4)

Funk and PERISCOPE share **only two stains** — DAPI and phalloidin (F-actin); Funk additionally
images tubulin, PERISCOPE additionally ER, ConA, Mito and WGA — and no CellProfiler feature names in
common. We therefore compare in a 44-feature shared basis (16 shape + 14 DAPI + 14 phalloidin
intensity moments), degree-corrected on both sides. Direction replicates at z = 7.0 in HeLa (adding
the actin channel raises it from 5.2 to 7.0) and is ≈3× weaker in A549 (z = 2.2), while an autonomous
positive control replicates strongly across both cell lines — a real cell-line difference in the
non-cell-autonomous signal, not a dead estimator (**Fig. 4a**). Restricting to Funk hits — taken per
imaging channel separately and as a union — every channel's hits replicate (DAPI z = 3.7, tubulin
4.1, phalloidin 5.4, shape 4.6, union 4.7), with actin-channel hits strongest and any hit definition
replicating ≈2× more strongly than genome-wide (**Fig. 4b**).

What is the signal, biologically? Two channel readouts must be kept apart. Genome-wide, the
replicating direction is carried slightly more by actin than by DNA (per-channel replication cosine
0.052 vs 0.040), and among the strongest Funk senders the signature *energy* is actin-led (51.5% of top-sender energy; PC1 is 68% actin,
Fig. 5b). But the component that carries a biological programme — the ribosome/translation module —
loads on neighbours' **DNA content** (cosine 0.81 vs 0.20 for actin), the channel least exposed to
segmentation bleed. Consistent with this, a preranked GSEA of the DNA-channel neighbour-effect ranking is enriched at **FDR ≈ 0** for the
entire translation/ribosome-biogenesis programme — cytoplasmic translation (NES 3.4), peptide-chain
elongation, translation initiation and termination, rRNA processing and the GCN2 amino-acid-
starvation response (**Fig. 4c,d**). Among the top 3% of genes by DNA-channel neighbour effect, 69 of
152 are ribosomal/translational (OR 10.5, p = 2×10⁻³⁵). This is the signature of spatial **cell
competition**: perturbing a cell's ribosome or proteostasis machinery — the classic *Minute* "loser"
genotype — reproducibly shifts the cell-cycle state of its neighbours. It is not explained by
essentiality per se: replication is flat against per-gene clone size (Spearman −0.03) and survives a
fitness-matched permutation, so it is a spatial *interaction*, not a global fitness score.

The effect is competition, not communication. Against a comprehensive external annotation of
intercellular roles (OmniPath intercell, aggregating CellPhoneDB, CellChatDB, Adhesome, Surfaceome
and others; 7,413 genes), the reproducibly-replicating genes are **not** enriched for any contact or
paracrine communication role — adhesion, cell adhesion, tight or gap junction, ligand, receptor or
ECM (all q > 0.5; fitness-controlled p = 0.50; **Fig. 4d,e**). GSEA of the cross-screen replication
score itself yields no FDR-significant pathway, consistent with the replication being directional
structure rather than a single mechanism. Two caveats bound the interpretation and are not artefacts
to be explained away: the per-gene *hit list* does not transfer one-to-one across screens
(native-channel magnitude Mann-Whitney p = 0.08), so replication is at the level of structure and
gene category; and the shared readout spans only DNA content, F-actin and morphology, so paracrine
phenotypes would be unobservable here whether or not they exist.

### The structure of the neighbour effect (Fig. 5)

Characterising the reproducible signal beyond a hit list, five properties recur. First, it is
**low-dimensional**: the top-sender neighbour signatures have a participation-ratio dimensionality of
2.4 of 44, with PC1 (56% of variance) + PC2 (31%) accounting for 87% (**Fig. 5a**). PC1 is an
actin-dominated **competition polarity** (**Fig. 5b**) — proteostasis and actin-machinery perturbations
at the loser pole, Rho/growth-transcription at the other — that aligns at cos 0.96 with an
independently-defined fitness-loser axis; PC2 is a neighbour size/growth axis. Two controls anchor PC1
without circularity: olfactory-receptor cutting controls sit at the origin, and non-targeting guides —
the only cells in a knockout screen spared the double-strand-break fitness cost — are the single most
extreme *winner*-pole perturbation of 5,050 (**Fig. 5a**). Second, it is **short-range**: measured
per distance band against the same stratified null, the effect halves within about one cell diameter
and falls to about a third at 24–32 µm, and the competition modules decay slightly faster than the
genome average, so no module shows the extended range of a diffusible factor (**Fig. 5c**). Third, it
is **sender-specific but receiver-general**: which pathway is perturbed determines whether a cell
disturbs its neighbours, but a cell's response to loser neighbours barely depends on its own genotype
(14 of 5,050 recipient genotypes differ from the average, with no shared pathway), and the response
rises monotonically with loser exposure, without saturation or synergy (**Fig. 5d**). Fourth, it is
**real complex-level biology**: subunits of a physical complex, hit by independent guides, produce
near-identical neighbour signatures against a magnitude-matched null (ribosome z = 26, proteasome
z = 12–16, Arp2/3 core; the strong subunits of every testable complex cohere at ≥ 0.88; **Fig. 5e**),
and the core signature is not inherited by name — S6 kinases, PA28/PI31 and tissue-specific
L-paralogs carry no core-like signal (**Fig. 5f**). Fifth, the one strongly-signalled complex pair
with opposite signatures is **PPP1R12A↔RHOA** (cos −0.77) — myosin phosphatase versus contractility,
a known actomyosin antagonism (**Fig. 5g**) — and no paralog pair opposes above the signal floor
(**Fig. 5h**).

## Discussion

The spatial signal these screens contain is real but small — donor gene composition explains ~0.005%
of held-out recipient variance against 2.5% for local density alone — and that ratio is the central
practical fact. It is why the naive estimator is dominated by the density artefact, why per-gene
calls from one screen are fragile, and why the reproducible biology that survives is the one with the
largest true effect: cell competition, in which fitness "loser" perturbations reshape the
proliferative state of neighbouring cells. Recovering that signal de novo, calibrated and reproduced
across two independent genome-scale screens, is what the method delivers; it turns existing
image-based screens into a readout of non-cell-autonomous competition without new experiments.

The structure of that signal is informative in its own right. Decomposed over the shared
DAPI/phalloidin/shape features, the non-cell-autonomous phenotype is **actin-dominated** — 51% of the
signature energy sits in the phalloidin channels, 2.2× the per-feature energy of DNA or shape — and
the senders that drive it are enriched, complex by complex, for the ribosome (40S), the proteasome
(19S/20S) and, as the mechanistic bridge, the Arp2/3 actin-nucleation complex. Members of each complex
independently produce near-identical neighbour signatures (against a magnitude-matched null, the
strong subunits of every testable complex cohere at ≥ 0.88, ribosome z = 26, proteasome z = 12–16,
Arp2/3 core +0.95), so this is genuine complex-level biology
rather than per-gene noise, and the signature is not inherited by gene name (regulators such as the S6
kinases and PA28 carry no core-like signal). Proteostasis loss
and actin-machinery loss converge on the same readout — a change in neighbours' cytoskeletal state,
bidirectional in sign — which is what a mechanical winner/loser account of cell competition predicts.
We report this as a *design-calibrated spatial response*, not identified mechanism: when the effect is
orthogonalised against the sender's own morphology, a conservative 12–17% survives (still above
background), because a cell that mechanically remodels its neighbours' actin is expected to co-change
its own, so that shared component is a lower bound on non-autonomy rather than proof of leakage.
External validation of the competition axis in an independent modality remains bounded by data
availability: no readily-accessible public spatial dataset simultaneously offers whole-transcriptome
coverage, cell-type annotation, single-cell resolution and a competition-active tissue, so the axis
rests for now on two OPS screens plus canonical competition biology.

Three lessons generalise. First, in any clonal screen a permutation null that shuffles perturbation
labels without matching clone size is not exchangeable in the way it appears, and the resulting
inflation is invisible unless the pipeline is run on outcomes known to contain no signal — a
diagnostic we recommend as routine. Second, calibration and estimation fail separately: a correctly
calibrated null does not make a confounded point estimate unbiased. Third, spatial features derived
from OPS should be validated at the granularity they support — here, directional structure and gene
category across screens, not single-gene calls.

What this does not yet support is a single-gene, mechanistically-novel discovery for orthogonal
follow-up: no gene both replicates cleanly and carries signalling biology beyond competition.
Resolving pathway-level interaction biology, or a paracrine channel, will require a screen designed
for the question — far more cells per perturbation, richer shared channels, or a co-culture arm in
which the donor–recipient contrast is built in rather than inferred from clonal accident. The
detection limit established here (contact spillover >0.1 residual s.d.) states what such a design must
beat.

## Methods (summary)

Full methods are in `VNEXT_METHOD.md`; measured results, ablations and criticism passes in
`VNEXT_RESULTS.md`. Briefly: phenotype `X40_total` (`vn_pheno.py`), cross-fitted residualisation
(`vn_resid.py`), clone-adaptive weights and clonality diagnostic (`vn_q.py`), sparse exposure and
joint/marginal estimators (`vn_exposure.py`, `vn_joint.py`), the corrected estimator with exact
degree partialling and clone-size-stratified permutation (`vn_corrected.py`), randomization inference
(`vn_perm.py`), spike-in detection limit (`vn_spike.py`), density-artefact and generality diagnostics
(`vn_bias.py`, `vn_generality.py`, `vn_benchmark.py`), signatures and CORUM/STRING evaluation
(`vn_signature.py`, `vn_eval.py`), single-cell UMAPs (`vn_umap.py`), cross-screen replication in the
shared DAPI+actin basis (`vn_replhits.py`, `vn_hitrepl.py`, `vn_channel_hits.py`, `vn_funkhit_val.py`),
GSEA and category enrichment (`vn_replanalysis.py`, GSEApy preranked; OmniPath intercell). All vNext
code and artefacts are additions; the shipped pipeline and results are untouched.

## Figure legends

**Figure 1 | Estimating non-cell-autonomous perturbation effects from an optical pooled screen.**
**a**, An OPS assigns each cell a guide in situ and images its intrinsic phenotype and position.
**b**, The outcome `X40_total`: intrinsic features only, technically corrected and frozen on training
plates; coordinate-derived neighbourhood features are excluded so the outcome is not conditioned on
post-treatment geometry. **c**, Neighbour exposure as a sparse cell×gene×band tensor over three
micron bands; same-clone edges flagged. **d**, Cross-fitted, leave-one-plate-out residualisation
removes the recipient's own autonomous phenotype. **e**, Randomization inference: whole clone patches
permuted within design blocks. **f**, Calibration against OR cutting controls and non-targeting
guides. **g**, The two exact corrections — degree partialling and clone-size-stratified permutation.

**Figure 2 | The naive estimator manufactures calls; the corrections restore calibration without
erasing signal.** **a**, Gene calls on outcomes with no gene-specific spatial signal (iid noise,
pure density, density under the clone-size-stratified null); dashed line, calls on real data.
**b**, Geometry-channel genomic-control λ, implied FDP and OR-control calls, naive versus corrected.
**c**, Schematic of the two exact corrections. **d**, Spike-in detection curve: power to recover a
known contact-band spillover spiked into the real data; dotted line 80% power. **e**, Calibration
(λ_OR) across three screens, no parameter changes. **f**, Cross-screen direction-replication z,
genome-wide versus the well-powered hit list.

**Figure 3 | How spatial features contribute to perturbation analysis.** **a–c**, Single-cell UMAPs
on autonomous features (a), spatial-context features (b) and both combined (c); points coloured by
autonomous axis, local density and same-guide neighbour fraction. **d**, CORUM/STRING mAP for
autonomous `A`, spatial `S` and `A+S` signatures across nine priors. **e**, Orthogonalised spatial
`S⊥` and `A+S⊥`: the spatial-only functional signal orthogonal to autonomous is near zero.
**f**, Channel decomposition of the reproducible neighbour effect (shape, DNA, actin) for the
translation and adhesion/junction gene modules.

**Figure 4 | The reproducible non-cell-autonomous signal is spatial cell competition, not
signalling.** **a**, Direction-replication z in the shared DAPI+actin basis: DAPI-only vs +actin,
raw vs degree-partialled, HeLa vs A549. **b**, Replication of Funk hits taken per imaging channel
separately and as a union; every channel replicates, actin strongest, hits ≈2× genome-wide.
**c**, Channel decomposition: the ribosome/translation module's reproducible effect loads on
neighbours' DNA content, while the genome-wide replicating direction is shared across DNA and actin.
**d**, Preranked GSEA (GO:BP + Reactome + Hallmark) of the DNA-channel neighbour-effect ranking: the
translation/ribosome-biogenesis programme at FDR ≈ 0; the replication-score ranking yields no
significant term. **e**, Enrichment of top replicating genes for proteostasis terms (UniProt) versus
intercellular-communication roles (OmniPath intercell, all n.s.).

**Figure 5 | The structure of the non-cell-autonomous signal: low-dimensional, short-range,
sender-specified cell competition.** **a**, Top-300 sender neighbour signatures (44 shared features)
projected on their first two principal components, uncentred so the origin is "no neighbour effect";
participation-ratio dimensionality 2.4 of 44. Coloured by CORUM complex; open circles, the 28
olfactory-receptor cutting controls (neutral); star, non-targeting guides (uncut, the extreme winner
pole). **b**, Share of PC1 and PC2 loading energy by channel; PC1 aligns with an independently defined
fitness-loser axis (cos 0.96). **c**, Distance decay of the noise-debiased neighbour effect across
contact (0–16 µm), near (16–24 µm) and far (24–32 µm) centroid-distance bands, normalised to contact,
by channel (strong senders, mag ≥ 2.5) and by module; every band is scored against its own
clone-size-stratified permutation null. **d**, Left, recipient-genotype susceptibility: per recipient
gene, the slope of its loser-axis response on loser-surroundedness, as z against the average gene
(29.4 M recipient cells; curve, N(0,1); 14 of 5,050 genes BH-significant). Right, response by decile of
loser-surroundedness, all recipients and recipients with ≥ 6 cross-guide neighbours (95% CI).
**e**, Within-complex coherence (mean pairwise cosine) for every CORUM complex with ≥ 3 strong
subunits: all subunits (open), strong subunits only (filled), and a magnitude-matched null for all
subunits (±2 s.d.; z at right). **f**, Leave-one-out cosine of each strong core subunit to its complex
centroid (dots) versus name-alike regulators (×) and a magnitude-matched background of random weak
genes (box, 5–95%); regulators fall within the background. **g**, Per-feature neighbour z of PPP1R12A
(MYPT1) versus RHOA, coloured by channel (cos −0.77). **h**, Signature magnitude of both members of
curated paralog pairs (dotted line, strong floor mag 2.5) and their cosine. All panels computed by
`vnext/vn_fig5.py` from `funk_shared_z.npz`, `hit_polarity.npz`, `fig5_shared_bands.npz`
(`vnext/vn_fig5_data.py`) and CORUM; numbers in `fig5_numbers.json`; §17 of `VNEXT_RESULTS.md`.

## Predictions, and the experiments that would falsify them

The estimand is a *design-calibrated spatial response*: assignment is randomized by transduction, but
coordinates are measured at endpoint and the contact graph is itself perturbed. Three confounds are
therefore controlled statistically rather than eliminated by design — clonality, whole-cell
under-segmentation, and barcode misassignment — and a two-colour co-culture removes all three at once,
because genotype is read from a fluorophore, masks are drawn per population on spectrally separate
markers, and the mixing ratio is set by pipetting rather than clonal outgrowth. The predictions that
design would test are stated with the numbers they come from in `VNEXT_VALIDATION.md`; the three that
most directly expose the central claim are: (i) an unperturbed reporter cell's actin and proliferative
state shift monotonically, without synergy, with the number of proteostasis-perturbed cells it touches,
and not with olfactory-receptor cutting controls; (ii) PPP1R12A- and RHOA-perturbed senders move
neighbours in **opposite** directions, the signed prediction that distinguishes a regulatory readout
from a generic sickness axis; and (iii) the effect is abolished when contact is prevented, the
discriminator the screen itself cannot supply, since a monolayer cannot separate juxtacrine
transmission from a very-short-range secreted factor. A negative result on (i) in co-culture would
indicate that the signal is a clonality or segmentation artefact that survived every statistical
control, and we state it in that form deliberately.

One design note that falls out of the calibration and applies to any knockout screen: **non-targeting
guides are not a neutral comparator here.** They are the only uncut cells in the dish, and they sit at
the single most extreme winner pole of 5,050 perturbations (cos −0.89 with the loser axis). The
olfactory-receptor cutting controls — which cut the genome but knock out nothing expressed — are what
sits at neutral, and they are the correct reference for any competition contrast.

## Data and code availability

The primary screen data are the published single-cell CellProfiler measurements of Funk et al.
(Harvard Dataverse, doi:10.7910/DVN/VYKTI5) and the PERISCOPE HeLa and A549 screens; no new
experimental data were generated. All vNext analysis code is in `vnext/`, with the frozen
configuration and code hashes in `vnext/FROZEN.json` and consolidated numbers in
`RESULTS_INDEX.json`. Every figure panel names the script and artefact that produced it. The vNext
work is **additions-only**: no file under `pipeline/`, `periscope/`, `results/` or the original
`docs/` was modified, and the shipped baseline still reproduces its published table exactly
(`report_numbers.py`).
