# vNext — what to test at the bench, and why these experiments and not others

*Companion to [VNEXT_PAPER.md](VNEXT_PAPER.md) and [VNEXT_RESULTS.md](VNEXT_RESULTS.md). Every
prediction below is stated with the measured number it comes from, so a negative result is
interpretable rather than merely disappointing.*

---

## 0. What the screen establishes, and the three things it cannot

The corrected estimator recovers a reproducible non-cell-autonomous signal across two independent
genome-scale screens. Its causal grade is **design-calibrated spatial response** — assignment is
randomized by transduction, but coordinates are measured at endpoint and the contact graph is itself
affected by the perturbations. Three confounds are controlled statistically but not eliminated by
design:

| confound | how the screen handles it | what still leaks |
|---|---|---|
| **Clonality** — a cell's neighbours are enriched for its own genotype | same-guide edges dropped; whole clone patches permuted within clone-size strata | the identifying assumption is that *different*-guide contacts are as-if random; clone geometry still shapes who touches whom |
| **Segmentation bleed** — F-actin is cortical, so a boundary mask can borrow a neighbour's signal | interior (nucleus-footprint) phalloidin carries 75–85% of the effect, ρ = 0.93 with whole-cell | whole-cell **under**-segmentation (two cells in one mask) is not excluded; the definitive control is mask erosion on raw images, which we cannot run (read-only) |
| **Barcode misassignment** — a mis-called sibling carries the sender's whole phenotype | contamination ceiling from the neighbour/own "mirror" slope across 58 channels | a bound, not a measurement |

**A two-colour co-culture removes all three simultaneously**, which is why it is experiment #1 and
not an optional add-on. Genotype is read from a fluorophore rather than an in-situ barcode; masks
are drawn per population on spectrally separate markers; and the mixing ratio is set by pipetting
rather than by clonal outgrowth. Nothing else in this list changes the paper's causal grade.

**The detection limit tells you what to power for.** Spike-in recovery gives 7.7% / 31% / **97%**
power at 0.02 / 0.05 / **0.10** residual s.d. Effects below ≈0.1 s.d. were never resolvable here, so
that is the floor a validation must clear — and it is a comfortable target by imaging (≈1,600 cells
per arm for 80% power at 0.1 s.d. on a two-sample contrast; far fewer on a within-well contact-number
slope, which is the better-powered design).

---

## 1. Ranked hypotheses

### H1 — Mechanical cell competition is contact-transmitted and additive *(do this first)*

**Claim.** A cell whose translation or proteostasis machinery is perturbed — the classic *Minute*
"loser" genotype — shifts the actin state and proliferative state of the cells it physically
touches, in proportion to how many such contacts they have.

**Evidence.** DNA-channel GSEA FDR ≈ 0 for the whole translation/ribosome-biogenesis programme
(cytoplasmic translation NES 3.4); 69/152 of the top 3% DNA-channel senders are
ribosomal/translational (OR 10.5, p = 2×10⁻³⁵); replicates across screens at z = 7.0 in the shared
basis; contact-dominated with no paracrine band; dose-additive with no epistasis once local density
is controlled; complex-coherent (40S coherence 0.82, z = +23.5; 20S 0.83; PA700 0.76).

**Design.** HeLa-GFP (unperturbed reporter) + HeLa-mCherry carrying sgRNA against **PSMC6** or
**PSMA6** (proteasome), **RPS24** or an RPL subunit (ribosome). Mix at 1:1, 1:9 and 9:1; fix at the
screen's timepoint; stain phalloidin, DAPI, EdU.

> **Use olfactory-receptor cutting controls as the neutral arm, not non-targeting.** This is not a
> stylistic preference — the corrected polarity axis says non-targeting cells are the **most extreme
> winner-pole genotype in the entire library** (polarity −24.9, rank 1 of 5,050, cos −0.89 with the
> loser axis), because they are the only *uncut* cells in the dish and therefore the fittest. The 28
> OR genes are the ones that sit at neutral (median polarity −1.4 against an all-gene median −0.5):
> they cut the genome exactly like any other guide but knock out nothing expressed in HeLa. An NTC
> comparator is an **active winner arm**, and using it will inflate any competition contrast.

**Readout.** Per *GFP* cell: number of touching mCherry cells → its actin intensity, nuclear DNA
content, EdU index.

**Predictions, and what kills them.**
- **Monotonic increase without synergy** across 0/1/2/3+ KO contacts — each additional loser contact
  adds, with no threshold and no super-additive jump. (The response rises across all ten exposure
  deciles; the "inverted-U" once reported in §17.10 was a basis error and is withdrawn.)
- **Absent for the OR arm.** A positive OR arm means the effect is the Cas9 cutting response, not the
  knockout.
- Direction: proteostasis/ribosome loss **raises** neighbour actin.
- **Transwell is the mechanism experiment, not a foregone conclusion.** The corrected distance decay
  is short-range but *not* contact-exclusive: relative to the contact band, the genome-wide effect
  retains ≈67% at 16–24 µm and ≈34% at 24–32 µm, and 65% of strong senders still exceed |z| > 5 in
  the middle band. With HeLa centroid spacing, band 1 is still largely first-shell, so this is
  consistent with either mechanical propagation through the monolayer **or** a very-short-range
  secreted factor — the screen cannot separate those, and the transwell arm is precisely what does.
  A partial transwell effect would mean a diffusible component the shared readout could not see.

**Why it is #1.** It is the paper's headline claim, it is the only experiment that upgrades the
causal grade, and it retires the segmentation caveat by construction.

---

### H2 — The genetic bystander γH2AX effect

**Status: analysis running** (`vnext/vn_gh2ax.py`). Ranking and design below are conditional on it
surviving the contamination and cell-cycle controls; if it does not, H2 drops off this list and that
negative belongs in the paper.

**Claim.** Knockouts that generate replication-associated DNA damage raise γH2AX in *untouched*
neighbouring cells — the radiation-induced bystander effect, with the lesion delivered genetically
rather than by irradiation.

**Autonomous validation, already measured and independent of the neighbour result.** Ranking all
5,050 genes by their own γH2AX: the top is exactly canonical replication stress — RRM1 +4.77,
CHEK1 +3.75, RPA1 +3.65, PCNA, POLE, RRM2, MMS22L, DONSON, TICRR — plus the spliceosome (SF3B2/3/5,
SNRPA1, PLRG1), the established R-loop route to fork collapse. And **H2AX knockout is the single
lowest gene in the library on both γH2AX readouts** (nuclear mean −0.31, foci 0.26; rank 1/5050 on
each). Deleting the substrate removes the stain: the channel measures what it claims.

**The mechanistic discriminator is unusually clean here.** The classical bystander effect is
gap-junction dependent, and **HeLa are the standard gap-junction-deficient line** — they are the
workhorse for connexin-transfection studies precisely because they couple poorly (weak Cx45 only).
So a contact-dependent bystander effect in HeLa largely excludes the textbook junctional route and
points at a different carrier.

**Design.** Co-culture as in H1, with mCherry cells carrying sgRNA against **RRM1**, **RPA1** or
**PCNA** versus non-targeting and OR. Score γH2AX foci in the **GFP** population only.

**Carrier triage** (each arm is a different mechanism, and the HeLa background already argues against
the first):
- gap-junction blocker (carbenoxolone) — predicted **no effect**, since the coupling is largely absent
- ROS scavenger (NAC) — tests a short-range diffusible oxidative carrier
- STING or cGAS knockout in the **receiver** — tests cGAMP transfer
- extracellular-vesicle depletion — tests contact-range vesicular transfer

**Built-in negative control.** H2AX-knockout receivers have no substrate to phosphorylate, so the
bystander signal must vanish in them. Note this arm is **power-limited in the screen** (≈6,800 H2AX
cells genome-wide, so only a few hundred DSB-sender contacts) — it is far better powered in
co-culture, where you choose the ratio.

**Why it ranks second and not first.** Highest novelty in the list, but it is one screen (γH2AX is
not a PERISCOPE channel, so it cannot be cross-validated), and it is the claim most exposed to the
cell-cycle confound — S-phase cells carry more γH2AX, and these perturbations shift neighbours' cell
cycle. The DNA-content-conditioned and G1-only arms exist to separate "new damage" from "more S-phase
neighbours", and the answer decides whether this is a phenomenon or a cell-cycle shadow.

---

### H3 — The signature is signed: PPP1R12A and RHOA push neighbours in opposite directions

**Claim.** The estimator recovers directional regulatory logic, not merely "this gene disturbs its
neighbours".

**Evidence.** Across all complexes with enough signal to test, **every** one cohered (floor +0.88).
The single strongly-signalled pair with *opposite* signatures is **PPP1R12A ↔ RHOA** at cos −0.77 —
myosin phosphatase versus contractility, a bona-fide actomyosin antagonism. Both are individually
strong (magnitude 4.39 and 2.87).

**Design.** The cheapest experiment here: co-culture with mCherry cells carrying sgPPP1R12A or
sgRHOA; measure neighbour GFP actin. **Prediction: opposite signs, same assay, same day.**

**Why it matters disproportionately for a methods paper.** A reviewer's likeliest objection is that
the readout is a generic stress/sickness axis. A sign flip between two genes on the same pathway,
predicted in advance from the signature, is the most economical refutation of that — and it costs one
plate.

---

### H4 — KCTD10–CUL3–RBX1 acts through RhoB in the *sender*

**Claim.** The largest coherent effector module for the neighbour-actin arm is the cullin-RING ligase
complex that ubiquitinates RhoB.

**Evidence.** Four of the top five senders overall are DNM2 (13.8), ITGAV (10.1), **KCTD10 (9.8),
CUL3 (8.7)**, RBX1 (8.3) — and KCTD10/CUL3/RBX1 are the three named components of one documented
complex controlling barrier function via RhoB.

**Design.** Epistasis in co-culture: sgKCTD10 mCherry ± RhoB co-depletion, placed **in the sender**,
then separately in the receiver. **Prediction: rescue when RhoB is removed from the sender, not the
receiver** — because the screen says the effect is sender-specified and receiver-general (only 14 of
5,050 recipient genotypes differ from the average response, with no shared pathway among them, I² =
30%). **YAP1 is one of those 14** and is the one mechanotransduction-plausible name in the set —
worth carrying as a receiver arm, but as a lead only, not an established modifier.

**Caveat to design around.** KCTD10 and CUL3 are also very large *autonomous* hits, and
orthogonalising against the sender's own morphology leaves a conservative 12–17%. Co-culture is what
separates these, since the receiver's readout is measured in a different colour from the sender's.

---

### H5 — DNM2 is the largest single sender in the library

**Exploratory.** |z| = 13.8, 1.4× the next gene. Dynamin-2: endocytosis, membrane fission, actin
regulation. No committed mechanism — which is why it is last — but it is the largest effect available
and therefore the easiest to detect if you want a discovery arm rather than a validation arm.

---

## 2. What a negative result would mean

Stated in advance, so the experiments are falsifying rather than confirmatory:

- **H1 negative in co-culture** → the screen signal is a clonality or segmentation artifact that
  survived every statistical control, and the paper's central claim does not hold. This is the
  outcome the method most needs to be exposed to.
- **H1 positive but non-additive** → the exposure mapping is misspecified; §17.10's additivity
  (and with it the sufficiency of the linear estimator) needs revisiting.
- **H1 positive in transwell** → there *is* a paracrine channel; the screen missed it because the
  shared readout spans only DNA, F-actin and morphology, exactly the measurement limit already
  flagged.
- **H2 negative after cell-cycle conditioning** → the bystander reading is a cell-cycle shadow, and
  it should be reported as such rather than dropped.
- **H3 sign flip absent** → the signature encodes disturbance magnitude but not direction, and the
  regulatory-logic claim in Fig. 5f must go.

## 3. Sequencing

One plate answers **H3** and is the cheapest insurance for the methods claim. **H1** is the
experiment the paper needs. **H2** is the one that would make it a phenomenon paper rather than only
a methods paper — pending the analysis now running. H4 and H5 are follow-ups, not gating.
