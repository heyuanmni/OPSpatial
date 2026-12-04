# Briefing: OPSpatial vNext — what is established, what is dead, and where the data live

You are working on a reanalysis of the **Funk et al. optical pooled CRISPR screen** (HeLa, 5,050
essential genes, 31M cells, imaged at **day 3**; channels DAPI / γH2AX / phalloidin(F-actin) /
tubulin + AreaShape). A calibrated estimator recovers **non-cell-autonomous (neighbour) effects**:
for each gene, how perturbing it changes the phenotype of the *different-guide* cells touching it.

Causal grade for every number: **design-calibrated spatial response**. Not identified mechanism.

## The estimator (why the numbers are trustworthy)
Contact band only; same-guide edges excluded; recipient neighbour **degree partialled out**
(label-invariant, so the randomization test stays exact); donor patch labels permuted within
**tile × clone-size strata**; **olfactory-receptor (OR) cutting controls subtracted inside every
draw**. Zero OR-control calls at family-wise thresholds throughout. 200-draw permutation null,
verified normal (|skew| ≤ 0.044), so parametric tests are valid.

## HARD-WON CAVEATS — violating these has produced false findings repeatedly this session

1. **SIZE–INTENSITY CONFOUND (most important).** Cell/nuclear size mechanically determines DAPI
   statistics. Measured corr(size, measure) across genes:
   - DAPI **texture** (std/mad/max/upper-quartile): **−0.731**  ← heavily confounded
   - DAPI **mean**: **−0.776**  ← heavily confounded
   - DAPI **integrated** (total DNA, a sum): **+0.306**  ← mild, usable
   - **phalloidin: +0.024**, **tubulin: −0.011**  ← CLEAN, size-independent
   Any claim on DAPI texture/mean, or on morphology/size features, must be size-adjusted or it is
   probably geometry. Prefer phalloidin, tubulin, or DAPI-integrated.
2. **MULTIPLICITY.** The gene × feature grid is ~38,000 tests. Uncorrected rules produce ~13–50
   false positives. Always Benjamini-Hochberg the whole grid.
3. **CONTAMINATION (barcode miscalling).** A miscalled recipient contributes the sender's OWN
   profile: S = ε·A + T. Bounded at **ε ≤ 2%** (nucleus-compartment floor); at that rate 92% of the
   spatial signal survives. **Key consequence: genes with a LARGE neighbour effect and a SMALL
   autonomous effect are structurally contamination-immune**, because there is no A for ε to act on.
4. **DAY 3 TIMEPOINT.** Almost nothing has dropped out (only 3% of genes below 70% of the
   non-targeting clone size), so depletion is NOT a usable QC signal. Use **guide coherence** —
   agreement among a gene's 4 independent sgRNAs on its own phenotype. Genome median +0.409.
   A gene below ~+0.3 has a dead reagent (e.g. DBF4 +0.187, MCM2 +0.008 — both useless).
5. **PERISCOPE CANNOT VALIDATE COMPETITION.** It is imaged at day 7 with strong survivorship against
   exactly the competition senders (ribosome/proteasome extra-depleted 1.5–1.7×, 2.7× fewer contact
   edges). Its cross-screen "replication" (z=7.0) is carried by the other 98% of genes, NOT by the
   competition module. Treat Funk as the only screen that can test this.

## ESTABLISHED FINDINGS (size-adjusted, guide-replicated)
- **Proteasome → neighbour cytoskeleton.** phalloidin **+34.6**, tubulin **+19.0** (size-adjusted).
  Neighbour size effect −0.2, so structurally immune to the size confound. n=34, complex-coherent.
- **Ribosome → neighbour DNA content.** DAPI-integrated **+13.0** size-adjusted (it *doubles* under
  adjustment). n=72. **No cytoskeletal effect at all** (phalloidin −2.2, tubulin −0.6) — so the two
  modules are ORTHOGONAL, which is the cleanest dissociation in the data.
- Cullin-RING (CUL3/RBX1/KCTD10): phalloidin +23.8, tubulin +17.8, but neighbour size −4.4.
- The signal overall is ~2-dimensional, short-range, sender-specific/receiver-general, additive.

## STATUS OF PRIOR LEADS — three categories, read carefully

### (A) KILLED BY A CONTROL — do not re-propose in this form
- **Sign flips on DAPI texture / mean, or on morphology-size features.** corr(size, measure) is
  -0.73 / -0.78, so these manufacture apparent flips. The proteasome DAPI flip REVERSED after size
  adjustment (self -3.92 -> +5.33). 78 of the original 90 "flips" were in this confounded space.
- **Spliceosome -> neighbour CHROMATIN.** DAPI-integrated = -0.0. There is no DNA-content effect.
- **DSB-specificity of the gamma-H2AX bystander effect.** The one DSB-specific readout
  (cell_gh2ax_foci_count) is cell-mask measured, sits at 112% of its contamination bound, AND is
  size-confounded (+0.402). Nuclear readouts rank ribosome/proteasome ABOVE DSB senders.
- **"No prior OPS analysis estimates neighbour effects."** Perturb-FISH (Cell 2025) and Spatial
  Perturb-seq both do. The defensible narrow claim: retrospective, morphological, genome-scale,
  with statistical rather than design-based clonality control.

### (B) MECHANISM DEAD, GENE VERY MUCH ALIVE
- **DNM2 via engulfment / entosis / macrophage phagocytosis.** The engulfment module does not
  support it and entosis contractility genes anti-correlate. BUT that test was crude (all strong
  genes share the dominant PC1 axis, so raw cosine is a weak discriminator; PC1 was not residualised).
  **DNM2 itself is the single strongest lead in the whole analysis** — unexplained +24.1,
  neighbour/autonomous ratio 3.2, guide coherence 1.00, roughly double the next gene. Propose DNM2
  freely; just do not import macrophage biology into a HeLa monolayer.
- **Spliceosome as a sender.** The chromatin route is dead, but the module has tubulin **+11.3** on a
  clean channel. Spliceosome -> neighbour microtubules is open and was independently flagged earlier
  in this project as a Funk-only lead.

### (C) OPEN / UNTESTED — explicitly NOT dead, and under-explored
- **Sign flips on the SIZE-INDEPENDENT channels were never properly searched until now.** Redone on
  phalloidin + tubulin only (corr with size +0.024 / -0.011), BH over 18,704 tests, they yield
  **4 flips in 3 genes**: **PAK2** (nucleus_tubulin_mean self -5.66 / nbr +4.36; and
  nucleus_tubulin_lower_quartile -6.31 / +4.39), **PSMD6** (nucleus_tubulin_max -5.95 / +4.43),
  **DNM2** (cell_phalloidin_int +6.97 / -4.61). All q = 0.031. These ARE contamination-immune by
  construction — miscalling adds +eps*A and can never invert a sign. PAK2 with two independent
  tubulin flips is a genuinely new and unexplored lead.
- **CDC7.** A poor COUNTERFACTUAL (ratio 1.0, unexplained +3.4) but that is one lens, not a verdict.
  Its neighbour magnitude is 99th percentile and its guide coherence is 0.987, so the reagent and the
  effect are real. Its partner DBF4 has a DEAD REAGENT (guide coherence +0.187 vs genome median
  +0.409), so DDK-dependence is **untested, not refuted**. If CDC7's effect is NOT through DDK that
  would be a non-canonical function — a legitimate open question.
- **gamma-H2AX, nuclear measures.** These are only mildly size-dependent (+0.12 to +0.15), so the
  core result is NOT a size artifact: set-level z +4.82 (p=0.005), own->neighbour rho +0.238 which
  survives cell-cycle control (DNA-conditioned +0.255, G1-only recipients +0.213), and the DSB class
  is 17x more gamma-H2AX-selective than the ribosome class relative to neighbour DAPI (ratio 7.62 vs
  0.44). What is dead is absolute DSB-specificity, not the axis.

## THE COUNTERFACTUAL FRAME (the most productive lens so far)
Rank genes by neighbour effect **unexplained by their own autonomous profile** (cross-fit ridge,
R²=0.471), on clean channels, size-adjusted, guide-replicated. This converges with contamination-
immunity: high neighbour/autonomous ratio = nothing for bleedover to act through.
Top: **DNM2** (unexplained +24.1, ratio 3.2, guides 1.00 — double the next gene), CFL1 +12.1,
CUL3 +11.7, PSMC6 +11.7, **MARK2** +10.0 (PAR-1 polarity kinase, ratio 2.1), RBX1 +9.8, ERH +8.2,
UBAP1 +8.1 (ESCRT-I), **TM2D1 +7.9 / TM2D2 +7.4** (obscure paralog PAIR, both scoring — internal
validation), ATP6V0C +7.5, ARIH1, NEDD8, MED7, CS, KLF5, DDX3X.

## DATA FILES
- `/mnt/SPATIAL/vnext/counterfactuals.csv` — 92 genes: nbz, auto, resid (unexplained), ratio, guide
- `/mnt/SPATIAL/vnext/rerank.json` — module × channel, raw and size-adjusted
- `/mnt/SPATIAL/vnext/gh2ax/stat.npz` — genes, obs_or, z_or, auto, names, feats, is_or (58 channel
  features + 10 γH2AX). `draws.npz` = 200-draw null. `suff.npz` = per-patch sufficient statistics.
- `/mnt/SPATIAL/vnext/guide_discord.npz` — guide-level self/neighbour z per channel (20,218 guides)
- `/mnt/SPATIAL/vnext/spatial_only/hits.json` — per-channel and global PC hit calls, PHATE purity
- `/mnt/SPATIAL/vnext/discord_feature.csv`, `discord_complexes.csv` — the RETRACTED flip lists
  (use only as a gene inventory, never as evidence)
- `/mnt/SPATIAL/vnext/bleedover.json`, `bleedover2.json` — contamination bounds
- `/home/unix/hni/OPSpatial/docs/VNEXT_RESULTS.md`, `VNEXT_PAPER.md`, `VNEXT_VALIDATION.md`
- Python: `/home/unix/hni/anaconda3/envs/sentinel/bin/python`. You may compute new statistics from
  the npz files; do not modify anything under `/home/unix/hni/OPSpatial/pipeline`.

## WHAT IS VALUED
A gene's **unexpected role or mechanism is worth more** than a large effect in a known pathway.
Recovering textbook cell competition is validation, not discovery. The prize is a gene whose
neighbour effect is not predicted by its known function — and which suggests a translational angle
(druggable node, disease link, therapeutic context).
