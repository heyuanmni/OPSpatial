# Cross-validation log (autonomous 6-hour run)

Started 2026-10-09T05:07Z; deadline 2026-10-09T11:07Z.

Standing rules: read-only on remote resources; downloads go to /mnt/XVAL; every external claim is
verified against a primary record (DOI/PMID metadata) before it is cited; a result that fails to
replicate is reported as such.

## Findings under test
- F1 autonomous contrast: replication/splicing pole vs ribosome-biogenesis pole; foci-dominant DDR signature
- F2 neighbour contrast is ~85-90% predictable from autonomous (new fraction ~5-17%)
- F3 five calibrated residual genes (DNM2, PPP1CB, RRM1, FBXW7, CDC42) + proteasome PA700-20S-PA28
- F4 neighbour effect scales with guide strength within gene (ratio ~1.0)
- F5 nuclear topological defects are not recoverable in HeLa nuclei

## Log

### A1. Funk et al. published per-gene scores vs our autonomous contrast
4,959 genes shared with our scorable set
| Funk feature | our feature | rho (PCA arm) | rho (M1n) |
|---|---|---|---|
| nucleus_DNA_integrated | nucleus_dapi_int | -0.063 | +0.007 |
| nucleus_DNA_mean | nucleus_dapi_mean | +0.128 | -0.012 |
| cell_DNA_mass_displacement | cell_dapi_mass_displacement | +0.159 | +0.156 |
| nucleus_gH2AX_mean | nucleus_gh2ax_mean | -0.141 | -0.120 |
| cell_tubulin_mean | cell_tubulin_mean | -0.084 | -0.091 |
| cell_tubulin_mass_displacement | cell_tubulin_mass_displacement | -0.007 | -0.125 |
| cell_actin_mean | cell_phalloidin_mean | +0.059 | -0.007 |
| nucleus_area | nucleus_area | -0.238 | -0.059 |
| nucleus_eccentricity | nucleus_eccentricity | -0.183 | -0.010 |
| nucleus_form_factor | nucleus_form_factor | -0.222 | -0.236 |
| nucleus_solidity | nucleus_solidity | -0.361 | -0.272 |
| cell_area | cell_area | -0.238 | -0.087 |
| cell_eccentricity | cell_eccentricity | +0.274 | +0.196 |
| nucleus_correlation_DNA_gH2AX | nucleus_K_dapi_gh2ax | +0.127 | +0.113 |
| cell_correlation_tubulin_actin | cell_K_tubulin_phalloidin | +0.214 | +0.201 |
| cell_correlation_DNA_tubulin | cell_K_dapi_tubulin | +0.254 | +0.274 |

median rho -0.035 (PCA arm); 0 of 16 features have rho > 0.3; 10 below 0.1
overall: Spearman(sum of -log10 p across Funk features, our contrast norm) = +0.759

### A2. Replogle K562 Perturb-seq (CIN score, number of DEGs) vs our autonomous contrast
3,958 perturbations shared; 3,945 with a CIN score
- CIN score vs our gH2AX FOCI COUNT contrast (signed): rho = +0.028  (n=3945)
- CIN score vs our gH2AX foci AREA contrast        : rho = +0.026
- CIN score vs our nuclear gH2AX MEAN contrast      : rho = -0.031
- number of DEGs vs our contrast magnitude          : rho = +0.322  (n=3958)
- ... and vs support (cells/gene) alone              : rho = -0.258  (so partial on support below)
- DEGs vs contrast magnitude, partial on support    : rho = +0.324
- CIN vs foci count, partial on contrast magnitude  : rho = +0.009  (is the DDR link more than "bigger effect = bigger effect")

### A3. CZ Biohub A549 label-free phase embedding: do our neighbours stay neighbours?
807 genes shared with their 1,000-gene panel (we have 5,022; they have 1052)
- 5-NN overlap between our contrast space and their phase space: 0.130  (chance 0.006, permuted 0.006) -> 21.0x
- 10-NN overlap between our contrast space and their phase space: 0.134  (chance 0.012, permuted 0.013) -> 10.8x
- 20-NN overlap between our contrast space and their phase space: 0.149  (chance 0.025, permuted 0.027) -> 6.0x
- gene-gene cosine similarity, ours vs theirs (RSA): Spearman +0.275 over 325,221 pairs
- DNM2: in their panel = False
- PPP1CB: in their panel = False
- CDC42: in their panel = False
- RRM1: in their panel = True
- FBXW7: in their panel = False


> **CORRECTION to A1 above (05:2x UTC):** the table compared Funk's score with |our contrast|. Funk's scores are
> SIGNED (negative scores exist, ranks run from most positive to most negative), so that comparison was invalid.
> The overall-magnitude correlation (rho +0.759) is a different statistic and stands. Redone below with signs.

### A1 (corrected). Funk published signed scores vs our signed autonomous contrast
4,959 genes. Spearman across genes; bootstrap 95% CI for the PCA arm.
| Funk feature | our feature | rho PCA arm [95% CI] | rho M1n |
|---|---|---|---|
| nucleus_DNA_integrated | nucleus_dapi_int | +0.749 [+0.735, +0.766] | +0.540 |
| nucleus_DNA_mean | nucleus_dapi_mean | +0.924 [+0.917, +0.930] | +0.893 |
| cell_DNA_mass_displacement | cell_dapi_mass_displacement | +0.786 [+0.774, +0.798] | +0.672 |
| nucleus_gH2AX_mean | nucleus_gh2ax_mean | +0.832 [+0.820, +0.844] | +0.770 |
| cell_tubulin_mean | cell_tubulin_mean | +0.878 [+0.870, +0.887] | +0.828 |
| cell_tubulin_mass_displacement | cell_tubulin_mass_displacement | +0.851 [+0.840, +0.862] | +0.813 |
| cell_actin_mean | cell_phalloidin_mean | +0.906 [+0.899, +0.912] | +0.869 |
| nucleus_area | nucleus_area | +0.934 [+0.929, +0.939] | +0.817 |
| nucleus_eccentricity | nucleus_eccentricity | +0.908 [+0.901, +0.914] | +0.875 |
| nucleus_form_factor | nucleus_form_factor | +0.884 [+0.876, +0.892] | +0.815 |
| nucleus_solidity | nucleus_solidity | +0.888 [+0.880, +0.896] | +0.835 |
| cell_area | cell_area | +0.935 [+0.929, +0.941] | +0.805 |
| cell_eccentricity | cell_eccentricity | +0.813 [+0.800, +0.824] | +0.503 |
| nucleus_correlation_DNA_gH2AX | nucleus_K_dapi_gh2ax | -0.449 [-0.474, -0.425] | -0.455 |
| cell_correlation_tubulin_actin | cell_K_tubulin_phalloidin | +0.413 [+0.387, +0.438] | +0.417 |
| cell_correlation_DNA_tubulin | cell_K_dapi_tubulin | +0.049 [+0.024, +0.079] | +0.064 |

median rho +0.864; 13/16 above 0.5, 14/16 above 0.3, 2/16 below 0.1

Our autonomous PC1 / PC2 expressed in FUNK's published feature scores (Spearman):
| Funk feature | PC1 | PC2 | PC3 |
|---|---|---|---|
| nucleus_DNA_integrated | -0.27 | -0.34 | -0.06 |
| nucleus_DNA_mean | +0.72 | -0.45 | -0.04 |
| cell_DNA_mass_displacement | -0.29 | -0.21 | +0.06 |
| nucleus_gH2AX_mean | -0.12 | -0.79 | -0.19 |
| cell_tubulin_mean | +0.12 | -0.70 | +0.04 |
| cell_tubulin_mass_displacement | -0.15 | -0.34 | +0.05 |
| cell_actin_mean | +0.09 | -0.70 | +0.50 |
| nucleus_area | -0.86 | +0.25 | -0.03 |
| nucleus_eccentricity | -0.30 | +0.24 | -0.18 |
| nucleus_form_factor | +0.47 | -0.12 | +0.12 |
| nucleus_solidity | -0.03 | +0.07 | +0.09 |
| cell_area | -0.85 | +0.25 | +0.04 |
| cell_eccentricity | +0.04 | +0.03 | -0.16 |
| nucleus_correlation_DNA_gH2AX | +0.45 | +0.03 | -0.12 |
| cell_correlation_tubulin_actin | +0.18 | -0.48 | +0.32 |
| cell_correlation_DNA_tubulin | -0.03 | -0.32 | +0.17 |


### B0. PERISCOPE guide identity (data-engineering finding)
- PERISCOPE's cached guide ids are renumbered per plate (0 of 20,421 genes share an id set across plates), so
  they cannot link a guide across plate halves. The rich table carries the 20-nt sgRNA barcode.
- Rich and cache rows line up exactly on 6 of 9 plates; plates F, J, K have 214/242/263 more rich rows than the
  cache (cells dropped upstream). Aligned by content: prep `xy` == `Cells_AreaShape_Center_X/Y` exactly.

## B2. PERISCOPE guide dose-response (replication of Analysis 2) — 05:30 UTC
Guides linked across plate halves via 20-nt sgRNA barcode (PERISCOPE cache guide ids are renumbered per plate). Common axes, disjoint halves, IV-disattenuated; thresholds NS=60, NB=150 cells.
Within/between slope ratio: top 20% 0.78 [0.48,1.09]; top 50% 0.96 [0.60,1.37]; all 1.36 [0.49,3.02]. Within-gene reliability 0.18-0.45 (Funk 0.70-0.87).
Reading: point estimates bracket 1 and agree with Funk (0.95 [0.86,1.04]), but CIs are 3-8x wider; consistent, low power. Top-20% and top-50% CIs exclude 0 (gene-identity-only is rejected); all-genes CI is too wide to say. Does not separate shadow / common cause / miscall (all predict proportionality). Figure: docs/figures/dose_guides_pscope.png

## B1. PERISCOPE residual screen (replication of Analysis 1) — 05:50 UTC  **DOES NOT REPLICATE**
Same pipeline, calibrated on 382 OR controls (lambda 1.11, 0/382 OR called; clean null). PERISCOPE calls 3 genes (PYCRL, PLPP2, CCT6A), none of the Funk five.
- DNM2: Funk z 11.0 -> PERISCOPE z 0.28 (rank 7805/20420). PPP1CB 5.5 -> -1.35. RRM1 4.3 -> -0.87. FBXW7 4.0 -> +0.97 (rank 3257). CDC42 3.9 -> -0.71.
- Cross-screen Spearman of residual z over 4,839 shared genes: -0.012 (p=0.39). Funk top-50 residual genes: mean PERISCOPE z -0.18 (null -0.01).
- Proteasome (PSM*, 41 genes): mean z +0.41 Funk, -0.39 PERISCOPE. No enrichment q<=0.05 in any set.
Caveat on interpretation: PERISCOPE neighbour-contrast reliability is very low (sender split-half 0.013; magnitude replication 10% of ceiling), so a residual built on it has little power; this is a failure to replicate, not evidence the Funk hits are false. But it also means the five genes (incl. the DNM2/PPP1CB/CDC42 biology story) are SINGLE-SCREEN findings and must be described as such. Also different cell line states/library (Cas9 KO CRISPR-KO in both, but different imaging/readouts).

### B3. Cross-screen magnitude check (power anchor for B1) — 05:40 UTC
Per-gene contrast L2 norm (PCA arm, 4,868 shared genes), Spearman: autonomous within-Funk halves 0.846, within-PERISCOPE halves 0.506, cross-screen 0.544 (ceiling sqrt(.846*.506)=0.65 -> 84%). Neighbour: within-Funk 0.451, within-PS 0.361, cross-screen 0.334 (ceiling 0.40 -> 83%).
So neighbour-effect MAGNITUDE (energy) transfers across screens near ceiling, at the rank level (note norms are partly driven by shared autonomous strength and support, so this is not evidence of independent neighbour biology). The specific residual (neighbour beyond autonomous) does not transfer (B1, rho -0.01). The residual is a small (~12-17%) leftover from a subtraction, so it needs high reliability to replicate; PERISCOPE's residual reliability was not measured separately.

## C2. Literature verified against Crossref — 05:45 UTC
- Kawaguchi, Kageyama, Sano, Nature 2017, doi:10.1038/nature22321 (defects +-1/2 in neural progenitor cultures; cells accumulate at +1/2 defects). Verified.
- Yumimoto et al., J Clin Invest 2015, doi:10.1172/jci78782 "F-box protein FBXW7 inhibits cancer metastasis in a non-cell-autonomous manner" (host stromal FBXW7 loss -> NOTCH -> CCL2). Verified. Supports FBXW7 as a non-cell-autonomous gene, but via host stroma/immune, not neighbour tumour cells.
- Cell Death Discovery 2023, doi:10.1038/s41420-023-01494-y "Biallelic FBXW7 knockout induces AKAP8-mediated DNA damage in neighbouring wildtype cells" (colorectal co-culture; KO cells damage WT neighbours, not reverse; AKAP8 secreted). Verified metadata. **Most direct literature support for one of the five Funk residual hits (FBXW7)**, but single study, colorectal model, paracrine/secreted mechanism (contradicts our contact-scale H2 framing), and FBXW7 did NOT replicate in PERISCOPE (z=+0.97).
- Dickey et al., Nucleic Acids Res 2012, doi:10.1093/nar/gks795 bystander DNA damage depends on replication and transcription (radiation bystander; context for neighbour gH2AX).
- Tasdemir et al., EMBO J 2013, doi:10.1038/emboj.2013.139 senescent cells propagate senescence non-autonomously.
Not found: any paper showing DNM2, PPP1CB, CDC42, RRM1 loss affects neighbours in mammalian cell culture. No HeLa nematic-defect literature found (Saw, Kawaguchi are MDCK/NPC); our null result on nuclear defects in HeLa is not contradicted.

### B4. Where the five genes sit in each screen (contrast L2 norm rank; universes differ: Funk 5,050 pre-selected genes, PERISCOPE 20,422 genome-wide, so ranks are not directly comparable)
DNM2: Funk self 78 / nbr 1 (of 5050); PERISCOPE self 65 / nbr 1877 (of 20422, top 9%). PPP1CB: 11 / 306; 617 / 248 (top 1.2%). RRM1: 1 / 3; 419 / 1280. FBXW7: 46 / 5; 209 / 1740. CDC42: 415 / 305; 348 / 11295 (median).
Reading: the guides work in PERISCOPE (all have strong autonomous effects, top 3%); DNM2, PPP1CB, RRM1 and FBXW7 also have above-average neighbour energy there (top 1-9%), but CDC42 does not. The *residual* beyond the autonomous prediction is what fails to replicate. DepMap portal download is behind a Cloudflare Turnstile challenge (not circumvented); skipped.

## A4. Full-GO test of the contractility hypothesis (H1), both screens — 05:55 UTC
Rank test on magnitude-matched residual z against all genes; 2,700 GO sets (5-400 genes). Funk: no set survives correction over all sets (min q 0.25). Within a post-hoc family of 89 cytoskeleton/adhesion/proteostasis-named sets: focal adhesion (n=154) shift +0.35, p 9e-4, q 0.04; proteasome complex q 0.04; Arp2/3 nucleation p 0.02 (q 0.20). The family was chosen after seeing the list, so these q are optimistic.
PERISCOPE (same sets, same test): focal adhesion shift -0.08 p 0.52; proteasome complex -0.19 p 0.18; Arp2/3 +0.15 p 0.38; none nominal. **H1 (contractility) and the proteasome enrichment do not replicate.**

## SUMMARY at 05:57 UTC (50 min of 6 h used; remaining leads judged low-yield, see below)
SUPPORTED externally: (1) autonomous axis vs Funk's published per-gene scores, median rho 0.86, 13/16 features >0.5; (2) autonomous contrast norm replicates in PERISCOPE at 84% of ceiling; neighbour energy norm at 83% of ceiling; (3) CZ Biohub A549 phase embedding kNN overlap 21x chance (k=5), RSA +0.28; (4) dose-response within/between ratio ~1 in both screens (Funk 0.95 [0.86,1.04], PERISCOPE 0.96 [0.60,1.37] top 50%) -> gene-identity-only neighbour effect rejected, shadow/common-cause/bleed not separated.
NOT replicated: residual-beyond-autonomous genes (DNM2, PPP1CB, RRM1, FBXW7, CDC42), proteasome, focal-adhesion/contractility sets; cross-screen residual z rho -0.01. Nuclear topological defects not recoverable in HeLa (internal).
Not testable here: K562 gH2AX (TP53-null), DepMap (Turnstile), per-cell CZB data (not public).
Literature: only FBXW7 has direct neighbour-effect precedent (AKAP8 paper, colorectal, secreted); no support found for DNM2/PPP1CB/CDC42/RRM1; general cell-competition context (proteotoxic/ribosomal loser cells) verified.

## B5. Power check for B1 (PERISCOPE residual) — 06:10 UTC
Null noise of the cross-half residual energy e (non-OR genes), by PERISCOPE support: sd 0.88 (<300), 0.27 (300-800), 0.16 (800-1500), 0.12 (>1500); Funk sd 0.04-0.09. Bulk mean e: Funk +0.0004 +- 0.0008, PERISCOPE -0.0013 +- 0.0019, i.e. the aggregate reproducible residual is ~0 in BOTH screens; the signal in Funk is concentrated in a few genes.
Per gene, if the Funk e were reproduced in PERISCOPE (e on comparable scale, an assumption: different feature spaces): DNM2 Funk e 3.10 vs PS noise ~0.27 (support 366) -> expected z ~11, observed e 0.13: **adequately powered, fails**. FBXW7 e 0.27 vs noise 0.16 -> expected z ~1.7, observed 0.97: compatible, uninformative. PPP1CB (0.52 vs ~0.9), RRM1 (0.34 vs ~0.9), CDC42 (0.14 vs ~0.27): expected z < 1, undetectable in PERISCOPE.
Verdict: DNM2 fails a powered replication (given the scale assumption); the other four are untestable with PERISCOPE. So "inconclusive" for four, "not replicated" for DNM2.

## D. Corrections applied — 06:25 UTC
Investor deck (artifact XW5MMG9KbBCeAso1KMLDCg, v5): cover 25,000 -> ~20,600 distinct; platform line; findings slide retitled ("Most of the neighbour effect is the cell's own phenotype", 83-88% predictable, residual not replicated); hypotheses H1/H2 marked single-screen/failed first replication, AKAP8 note; next-steps -> DNM2-focused. Manuscript doc: searched, contains neither "different biology" nor "25,000"; it lacks the new-information and cross-screen replication results (not added).

## E. Manuscript + DNM2 plan — 05:58 UTC
Manuscript doc: added section 'How much of the neighbour effect is new information?' before External validation, and subsection 'Does the residual replicate?' before Discussion. DNM2 follow-up plan: docs/DNM2_followup_plan.md.

## F. Density-affected phenotypes (user question) — xval_density.py, 30.66M cells
Pipeline inspection: the density measure in vn_cond_pca.py (DEG=5) is the mknn4 graph degree, which is capped by construction and correlates only 0.54 with local cell count within 150 px (log1p_n150, computed from all kept cells' coordinates, clone-mates included; the keep filter drops only 0.2-0.4% of cells, so no coordinates are lost). Clone exclusion removes edges from the sender graph only; log1p_n150/n75 are unaffected. The volcano/decay analyses already used log1p_n150; the PCA density contrast did not.
A. Feature level (within-tile partial r with log1p_n150): 73/192 features have |r|>0.10 (120 >0.05). With graph degree only 24 (92 >0.05). Crowding shrinks cells and nuclei (nucleus_area -0.19, cell_area -0.19, perimeter -0.24, feret -0.21), reduces integrated tubulin/phalloidin (-0.18/-0.17), and raises minimum intensities (DAPI/gH2AX/phalloidin/tubulin min +0.24; likely background/optical, so a cell-size and optics effect more than biology). Strongest density phenotype is size.
B. Gene level (effect modification, PCA arm, OR-referenced shuffle null): graph degree 33 calls (lambda_OR 0.98, 0 OR); full-coordinate density 45 calls (lambda_OR 1.23, 0 OR). Top: CHEK1, CAPZB, DONSON, CFL1, DNM2, RPS11, SF3B3, GRPEL1. 45/5,0xx ~ 0.9% of genes, consistent with the deck's "99.2% flat" claim; lambda 1.23 means mild inflation, so treat the 45 as candidates.

## G. Orientation: nucleus vs cell mask (xval_orient.py, 8 wells, 5.33M cells)
Cell-mask orientation recovered with the same bbox-aspect cosine calibration (s=1.11, fit rms 0.016 vs nucleus 0.0045; amplitude 0.41 vs 0.28). Cell and nuclear angles agree for elongated cells (<cos 2d> 0.75, all cells 0.44); elongation ranks correlate only 0.23.
Nematic order C(r) (elongated pairs; bins <8, 8-14, 14-20, 20-30, 30-45, 45-65, 65-90, 90-140 um): nucleus 0.57, 0.16, -0.02, 0.02, 0.015...; cell 0.83, 0.37, -0.26, 0.07, ~0. The cell field is stronger at contact range and anti-correlated at 14-20 um (neighbour cells at that spacing sit side by side, rod-like), but dies by 30 um. No long-range order in either.
Defects per 1000 cells: nucleus 23.2/23.1 real vs 24.4/24.4 shuffled (0.95); cell 24.3/24.5 vs 24.9/24.8 (0.98). No excess over shuffle, so no Saw-type defect structure in HeLa for either mask.
Contact: orientation vs bond direction, sign check +0.113 vs -0.013 for cell (nucleus +0.044 vs +0.004): cell masks align with the contact axis 2.5x more than nuclei. Neighbour-neighbour alignment 0.047 (cell), 0.042 (nucleus).
Density: order S rises weakly with density (r +0.05 nucleus, +0.045 cell; S by tertile 0.403/0.416/0.426 and 0.397/0.414/0.416). Tiny.
Maps: vn_cond_maps_umap_all.py -> docs/figures/maps_final_M1n_umap_a0.5_allgenes.png (all 5,021 genes in the neighbour panel; low-SNR genes faded). Also PHATE alpha 0 all-genes version: maps_final_M1n_allgenes.png (its autonomous panel wrongly ungated, use the UMAP file).

## H. Method engineering: power curve and whitened residual statistic (xval_power.py, xval_whiten_real.py)
Planted known residuals in the REAL halves (8% of genes, 7 energies, 3 seeds, FDR 5%); noise is real. Statistics: A raw cross-half energy (current), B noise-whitened energy (each PC divided by its OR/pool residual sd), E direction cosine.
Power (planted direction ~ residual covariance), PERISCOPE, low/mid/high support: energy 0.4: A 0.06/0.16/0.25, B 0.37/0.67/0.79; energy 0.8: A 0.31/0.53/0.72, B 0.74/0.94/1.00; energy 1.6: A 0.64/0.92/0.99, B 0.97/1.00/1.00. Funk: A reaches 0.74-0.97 at 0.2, B 0.98-1.00; at 0.05 A 0.10-0.36, B 0.59-0.81. Isotropic planted direction favours B even more (B needs ~5-10x less energy), so whitening is partly a reweighting toward low-variance PCs. E (cosine) is much worse; drop it. False-call fraction among calls: Funk A 0.087, B 0.109; PERISCOPE A 0.053, B 0.062 (target 0.05): slightly liberal. 0 OR controls called throughout.
Real data: Funk B calls 20 (A: 5; lambda_OR 0.43 on 28 controls, so conservative-looking but unreliable), top DNM2, RRM1, RBX1, PPP1CB, FBXW7, SOCS3, NIPBL, POLR2A, MAU2, ITGAV. PERISCOPE B calls 3 (same as A; lambda 1.12, 382 controls).
Replication unchanged: cross-screen Spearman of residual z A -0.012, B -0.035 (n=4,839); Funk top-50 genes mean PS z A -0.16, B -0.28; fraction above 1.64 is 2-4% (null 5%). DNM2 B z 12.7 -> 0.50; PPP1CB 6.3 -> -0.07; RRM1 7.3 -> -0.91; FBXW7 5.4 -> +1.33; RBX1 6.6 -> +1.88; POLR2A 4.8 -> -2.22.
Conclusion: the more powerful statistic finds 4x more first-screen residual genes and still none replicate, so the non-replication is not just a weak statistic. Not done: hierarchical guide-level shrinkage, contact-scale (<12 um) exposure re-pass.

## I. Guide-level partial pooling (xval_shrink.py)
Predict a guide's contrast in one plate half from the other half (halves are disjoint plates); features: the guide's own vector, the mean of its sibling guides, and (neighbour axis) the ridge prediction of the gene's neighbour vector from its autonomous vector. Pooled coefficients per count tercile, fitted on one gene-disjoint fold, scored on the other (R2 of the target; 4 guides/gene).
Funk, own-cell contrast: raw guide 0.045; rescaled 0.271; + sibling mean 0.356. Funk, neighbour contrast: raw -0.879 (worse than predicting zero); rescaled 0.003; + sibling mean 0.010; + autonomous prediction 0.031.
PERISCOPE (~256 cells/guide): own-cell 0.007 -> 0.015; neighbour 0.000 throughout; raw -0.84 / -0.99.
Reading: shrinkage helps the own-cell axis (+0.09 R2 over rescaling, Funk), but a single guide's neighbour vector is almost pure noise (R2 0.003) and even with pooling and the autonomous prior reaches only 0.03. What little is predictable comes from the autonomous prediction. A per-guide neighbour map built from raw vectors is mostly noise; a shrunk map would be mostly autonomous information. The estimator cannot be fixed by pooling alone; it needs more exposure information (contact-scale weighting, more cells).

## J. Is density a fitness effect? Same-guide cells in the density estimate (xval_density2.py, 8 wells, 5.33M cells)
Density in the pipeline (log1p cells within 150 px = 31.9 um) counts ALL kept cells, clone-mates included; recomputed from coordinates it agrees (r 0.91 with the cached value; the cache is capped differently). Of the 6.2 neighbours within 150 px, 2.0 (32%) are same-guide clone-mates (controls 34%).
Gene level: cells per gene (fitness proxy) vs mean local density Spearman +0.39; vs mean clone-mate count +0.55; vs other-guide density -0.26. So a gene's average density is partly a clone-size (fitness) readout.
Cell level, within-tile r of density with nucleus_area / cell_area / nucleus_perimeter / cell_dapi_min / nucleus_tubulin_int: total density -0.205 / -0.184 / -0.262 / +0.213 / -0.188; other-guide density -0.128 / -0.117 / -0.189 / +0.204 / -0.109; same-guide count -0.132 / -0.111 / -0.132 / +0.038 / -0.141. Controls only: -0.215 / -0.192 / -0.274 / +0.215 / -0.196 (81 features |r|>0.10). Within-gene (gene means removed): -0.204 / -0.183 / -0.261 / +0.212 / -0.187.
Reading: the crowding-to-size relation is not a between-gene fitness effect (identical within gene and in NTC/OR controls), but about 40% of its size is carried by clone-mates, whose smaller size is plausibly division-state (recent siblings), not crowding. Other-guide density is the cleaner crowding measure. The earlier 45-gene density-modification result (graph degree / total n150) used total density and should be re-run with other-guide density and clone-mate count as separate covariates before being interpreted.

## K. Density-modification rerun with other-guide density and clone-mate count (xval_density3.py, 30.66M cells)
Densities recomputed from coordinates for all 40 wells (cells within 150 px); other-guide and clone-mate densities are only weakly anti-correlated (r -0.157), so they are separable. Gene-level within-gene slope of the 40 PC scores on density, OR-referenced, stratified shuffle null:
 total density: 40 calls (lambda_OR 0.89, 0 OR); other-guide density: 40 calls (1.03, 0 OR); other-guide | clone-mate count (joint regression): 39 calls (1.27, 0 OR).
Overlap of calls: total vs other-guide 19 of 40; total vs joint 24; other-guide vs joint 32.
Stable across all three: CAPZB, CHEK1, CFL1, DNM2, RPS11, GRPEL1, EIF2B5, RBX1, ITGB1 (also ARPC4, DDX3X, RAC1 once clone-mates are removed). Lost when clone-mates are removed: DONSON, SF3B3, UTP3 (consistent with fitness / division-state). Actin and adhesion genes (CAPZB, ARPC4, CFL1, RAC1, ITGB1) dominate the clean list.
40/5,021 = 0.8%, so the deck's 99.2% flat statement still stands (counts 0.8% of genes with modified density response).

## L. Other OPS datasets: data availability check (2026-10-10)
- PNAS 2023 antiviral genome-wide OPS (Carlson et al., doi 10.1073/pnas.2210623120): Zenodo 10.5281/zenodo.5013414 holds Dataset S1 (per-gene means, genome-wide), S2 (single cells, secondary antibody screen: 653,557 cells, 343 genes + nontargeting 107,475 cells, 2,120 guides, 2 wells, 1,464 tiles, per-cell i/j positions and tile, sgRNA/gene, SeV, IRF3, DAPI, area: 7 features), S3 (single cells, secondary reporter screen: well,i,j,sgRNA,gene + one correlation), S4, S5. Raw images on gs://opspublic-east1/IRF3OpticalPooledScreen, a REQUESTER-PAYS bucket (not touched: would bill a project). Downloaded S2 to /mnt/XVAL/avail. Usable for a spatial neighbour test with few features; infection/IRF3 gives a real paracrine route, i.e. a possible positive control.
- U2OS CRISPRi (Labitigan et al., bioRxiv 10.1101/2022.12.27.522042, eLife reviewed preprint 94964): 366 genes, 1,098 guides + 20 non-targeting, 104k phenotyping FOVs; data availability NOT confirmed (Europe PMC has no open full text; eLife page does not load; no Zenodo hit).
- PerturbView (Kudo et al., Nat Biotechnol 2025, 10.1038/s41587-024-02391-0): statement says images "will be available on IDR"; no matching IDR screen among the 105 listed; Nature page behind an auth redirect (not followed). NOT confirmed.
- CZ Biohub A549 label-free atlas: no new public per-cell source found (unchanged: gene-level only).
- New finds: Whitney / OttoSeq (Kirby, Di Bernardo et al. 2026): HeLa-TetR-Cas9, 20,553 genes, 41,906 guides, 2 plates, Hoechst/COX4/phalloidin/ConA, analysis repo on Zenodo 20025545 (code/analysis, per-cell tables not confirmed). Etna (Walton et al., Nat Biotechnol): combinatorial HeLa, 360 essential genes + 280 combinations, 9 channels incl. gH2AX, raw images BioImage Archive S-BIAD3248, analysis Zenodo 20026318; would need reprocessing with Brieflow.
- PERISCOPE A549 (cpg0021, 11.2M cells) already local; cond cache not yet built.

## M. PNAS 2023 antiviral OPS (Zenodo 5013414, Dataset S2) neighbour reanalysis (xval_pnas.py)
653,557 cells, 343 genes + 100 NTC guides, 2 wells, 7 features (SeV, IRF3 cell/nuclear, DAPI-IRF3 corr, area, DAPI, RIG-I). Delaunay edges within tile (edges > 3x median NN dropped), 3.26M directed edges, 67% different-guide (clone-mates excluded); features log-transformed and tile-centred; NTC reference; null = 3,000 pseudo-genes of 6 random NTC guides; wells B1/B2 as independent halves. Note: all 343 genes are primary-screen hits, so autonomous effects are large (258/342 called, 2,120 guides).
Own-cell contrast reproduces across wells (Spearman 0.60-0.80 per feature; pooled r 0.85). Neighbour contrast barely does (Spearman 0.01-0.17; pooled r 0.114), even though the pseudo-gene null calls 234/342 genes: that null is not calibrated for this question (it does not capture reproducibility), so the count is not meaningful.
Key senders: MAVS, DDX58, IRF3 own-cell IRF3/RIG-I strongly down (z -20..-35); neighbour z modest and mostly negative on IRF3/RIG-I (MAVS -4.0/-5.3, DDX58 -2.4/-5.0, IRF3 -2.9/-2.7), RELA ~ -1.5. In an NTC-receiver-only design the IRF3 signs flip (IRF3 +12.8 / RELA +12.6 on irf3_cell). So the direction depends on the design: no clean paracrine positive control; bleed / receiver-genotype effects cannot be excluded with these intensity features.
New-information test (same logic as Funk): cross-well reproducible neighbour energy 3,185 z-units; after predicting the neighbour contrast from the other well's own-cell contrast (ridge, cross-fit) 456 remain: NEW FRACTION 0.14 (Funk 0.12-0.17). Most reproducible neighbour genes are fitness/essential: MCL1, EIF3G, COPS4, FBXO11, STAG2, CCNC, not the interferon pathway.
Conclusion: a third, independent OPS (different cell line/phenotype/lab) shows the same structure: neighbour signal mostly predictable from own-cell state, ~14% new, low cross-replicate reproducibility; no unambiguous paracrine signal even for MAVS/RIG-I/IRF3 knockouts.

## N. Dose-aware coupling model (xval_dose_model.py, Funk 30.66M cells)
Model: neighbour contrast of gene g = lambda * (own-cell contrast of g) * B, where B (40x40) is the receiver-on-sender coupling learned ONLY from control senders (OR + non-targeting, 1,584,588 different-guide edges): receiver PCs regressed on the sender cell's PCs, tile-centred. Receiver R2 from the sender's PCs = 0.105; B diagonal mean 0.097 (PC1 0.24, PC2 0.14, PC3 0.12, PC5 0.62, PC6 0.83).
Gene level (5,021 genes, cross-fit over plate halves): pooled coupling ratio 0.51 (strongest half of own-cell effects 0.54): perturbed senders' neighbours move about half as much per unit sender phenotype as controls' neighbours do for natural variation. Fitted gene-level OLS map own->neighbour has the same diagonal scale (0.090 vs 0.097), cosine(W,B) 0.63; per top PC slopes 0.16/0.10/0.13 vs control coupling 0.24/0.14/0.12 (PC1-3).
Residual reproducible neighbour energy: lambda 0 -> 1.00 of total; 0.25 -> 0.40; 0.50 -> 0.01; 0.75 -> -0.18; 1.0 -> -0.17. A single scalar (0.5) on the control-derived coupling removes ~99% of the energy-weighted reproducible neighbour signal, as did the 1,600-parameter ridge predictor (0.01). Caveats: energy is dominated by the strongest genes; lambda is fitted on perturbed genes; gene-level R2 of B*own alone is only 0.015 (it over-predicts noisy low-variance PCs; using the top 4 PCs R2 0.17, new fraction 0.42), so the result depends on weighting. The model cannot say whether the coupling is physical, environmental or biological, only that no gene-specific component is needed to account for the energy-weighted reproducible signal.

## O. Dose-aware coupling model across datasets (reproducible neighbour energy left, fraction of total)
dataset | coupling R2 in control senders | no model | fitted ridge | coupling model (control-derived B, one scalar) | best lambda
Funk HeLa (30.7M cells, 5,021 genes) | 0.105 | 1.00 | 0.01 | 0.01 | 0.5
PERISCOPE HeLa (21.4M cells, 20,038 genes) | 0.114 | 1.00 | -0.07 | 0.02 | 0.05 (0.03 -> 0.41, 0.10 -> -0.93)
PNAS 2023 S2 (0.65M cells, 342 genes, 7 features) | 0.020 | 1.00 | 0.30 | 0.01-0.03 | 0.5-0.75 (pooled ratio 0.37)
Reading: the one-parameter control-derived coupling removes ~97-99% of the energy-weighted reproducible neighbour signal in all three; it matches the 1,600-parameter ridge in Funk and PERISCOPE and beats it in PNAS (0.01-0.03 vs 0.30, small gene count). The coupling strength differs 10x: perturbed senders couple at ~0.5 of control strength in Funk and PNAS but ~0.05 in PERISCOPE. This is explanation, not detection power; the earlier bias-corrected 'new fraction' (12-17%) uses a different weighting and is not directly comparable.

## P. Complex members that differ reproducibly from their complex and from controls (xval_complex_outliers.py)
Method: per distinct CORUM complex (>=4 scored members; Funk 333, PERISCOPE 645), leave-one-out consensus of the other members, deviation = member - beta*consensus computed in each plate half from the other half's consensus, reproducible deviation D = d(half0).d(half1), z against 300 magnitude/support-matched non-member genes; 'active' = member's own cross-half energy z_e > 3 vs matched null. BH 5% over member-complex tests. Calibration: median z_D -0.63 / -0.34 (Funk self/nbr), -0.27 / 0.08 (PERISCOPE), sd 0.9-1.1.
Funk own-cell: 19 reproducible deviations, all active (RBX1 in 5+ cullin/CSA/3M/PRAME complexes z 6-11, PPP1CB in PP1c-Gbeta1 7.5, CAPZB in PI4K2A-WASH/WASH-CAPZ 5.7-5.9, DTL 5.8, FBXW7 4.7, PCNA 4.3-4.4). Funk neighbour: 13 active (DNM2 in PI4K2A-WASH z 20.8, FBXW7 in TNF-alpha/NF-kB complex 8.8, RBX1 6.2, TLN1 in polycystin-1 5.8, ELOB in PRAME 5.7, CAPZB 4.6, VCP in SELK 3.6, CUL3 3.6).
PERISCOPE own-cell: 18 (ATP2A2 11.0, RAC1 in NADPH oxidase 9.5-10.2, WDR77 9.9, ATP6V0C 9.1 and ATP6V1B2 7.6 in v-ATPase-Ragulator, ASCC3 9.0, EIF4E 8.4, ELOB 7.2, RPS28 in cytoplasmic ribosome 7.2, DDOST 5.3); neighbour: 7 deviations, 0 active.
Silent members of strong complexes: none in either screen.
Key caveat: every flagged member is a strong gene in a complex whose other members are weak/inactive in that screen (others' mean z_e 0.1-2.4). In complexes whose other members are coherent and active (Funk 22 tests, PERISCOPE 61 on own-cell axis; 1 and 0 on neighbour), no member deviates (max z_dev 0.8 and 2.6; none > 3).
Cross-screen: shared member-complex pairs 2,821; Spearman of z_dev Funk vs PERISCOPE +0.245 (own-cell), -0.062 (neighbour); Funk z_dev>4 pairs have mean PERISCOPE z_dev 0.57 (own-cell) and -0.16 (neighbour).
Not run: PNAS S2 (343 genes, no complex structure). Controls: null built from matched non-control genes (OR/NTC not used as the reference distribution here).

## Q. What do DNM2-perturbed cells do to their neighbours? (Funk; xval_dnm2b.py; 13,447 DNM2-donor edges, 372,231 OR-donor edges, 1.21M NTC-donor edges; clone-mates excluded; features standardised, tile-centred; bootstrap over the 40 wells)
Neighbours of DNM2 cells vs neighbours of OR-cut cells: 149 of 192 features |z|>3. Largest: cell phalloidin mean +0.39 SD (z 22-30), tubulin mean +0.37, gH2AX median +0.32, DAPI median +0.31, cell area -0.27, nucleus area -0.21, cell radius/axes -0.26..-0.28 (higher actin/tubulin/gH2AX/DAPI intensity, smaller cells). NTC donors vs OR donors: rms 0.006 (DNM2 rms 0.169), so it is DNM2-specific, not a cutting or baseline effect.
Guides: neighbour effect vectors of the 4 DNM2 guides correlate 0.98-0.99; amplitudes differ (phalloidin mean +0.48/+0.29/+0.48/+0.38), consistent with guide dose.
Density: receivers of DNM2 donors are slightly denser (+0.092 vs +0.064 OR, within-tile log1p n150); stratifying on receiver density tertile leaves the effect at ~93% (phalloidin +0.365), so it is not a crowding effect.
Distance: mean |effect| 0.233 SD (<12 um), 0.152 (12-25 um), 0.039 (>25 um); the profile is the same at all distances (r 0.98-1.0).
Own-cell DNM2 profile (6,254 cells): phalloidin +1.17 SD, tubulin +0.51, gH2AX +0.44, DAPI +0.36, cell area -0.22. Neighbour profile correlates 0.70 with it; neighbours show ~0.34x the actin shift, ~0.73x tubulin and gH2AX, ~0.86x DAPI, and a LARGER relative nuclear shrinkage (nucleus area -0.21 vs own -0.08).
Caveats: Funk only; the DNM2 residual did not replicate in PERISCOPE (powered test failed); bleed/shared-environment/coupling not excluded (profile partly resembles own-cell, decays with distance, strongest on cell-wide rather than nuclear-interior features).

## R. Is the DNM2 biology documented? (searched 2026-10-10; titles checked against Crossref)
Cell-autonomous, documented: Chua et al., PNAS 2009, doi:10.1073/pnas.0909812106 (Dyn2 orchestrates the global actomyosin cytoskeleton in epithelia; Dyn2 knockdown leaves stress fibres only laterally); Yamada et al., Int J Oncol 2016, doi:10.3892/ijo.2016.3592 (Dyn2-cortactin actin bundling, filopodia in lung carcinoma cells); Wang et al., Mol Biol Cell 2011, doi:10.1091/mbc.e10-09-0785 (Dyn2-FAK, focal adhesion dynamics; surface beta1-integrin ~3x higher on Dyn2 knockdown per the search summary, not opened); Yoo et al., Biochem Biophys Res Commun 2005, doi:10.1016/j.bbrc.2004.12.179 (Dyn2-syndecan-4, focal adhesion and stress-fibre formation); Trochet et al., J Exp Clin Cancer Res 2021, doi:10.1186/s13046-021-02045-y (review: Dyn2 in endocytosis, actin remodelling at lamellipodia, ruffles, podosomes; migration/invasion).
Non-cell-autonomous: no study found of Dnm2-null cells changing wild-type neighbours in mosaic culture, nor Dnm2 in mammalian cell competition; no direct DNM2-E-cadherin internalisation or integrin-recycling study found in the results (GeneCards lists cell-cell junction organisation: annotation only). Drosophila shibire/cell competition (Hoshika 2020, doi:10.1242/dev.179648, already verified) is the nearest.
Our own-cell DNM2 phenotype (phalloidin +1.17 SD, tubulin +0.51, smaller cells) is consistent with the documented actin/adhesion role; the neighbour effect is not documented.

## S. Genes with spatial z > autonomous z, reproducible in disjoint halves; literature on the top 5 (xval_candidates.py)
Criteria: own-cell z > 3; spatial z above the control null (PNAS 3.94, PERISCOPE 3.12); ratio spatial/autonomous > 1; reproducible = spatial z > 2 in EACH half separately (PNAS: wells B1/B2; PERISCOPE: plate halves) and cosine between the halves' whitened neighbour vectors > 0.3 (PERISCOPE OR-control null: median -0.01, 95% 0.27, 99% 0.38). PNAS half-whitening approximates half-data variance as 2x pooled.
PERISCOPE: 9 genes with ratio > 1 (KIF6, NPHS2, PNPLA6, INPP5E, C19orf70, MLST8, NEDD9, TMEM18, CTBP2; spatial z 3.3-4.2) and NONE reproducible (cosines -0.19..0.13). PNAS: 39 with ratio > 1, 20 reproducible. Top 5 by spatial z: COPS4 14.1 (own 4.4, ratio 3.2), HINFP 12.7 (8.5, 1.48; wells 14.5/3.6), SSB 11.1 (8.9, 1.26), MYO9B 10.1 (8.5, 1.20; wells 3.3/10.0), FAM153B 8.2 (6.6, 1.25). Next: NPAS4, B3GALT6, AGAP5, ENTPD4, PLEKHG1, SNHG28, DROSHA.
Signed per-feature z (SeV, IRF3 cell, IRF3 nuc, DAPI-IRF3 corr, area, DAPI, RIG-I): SSB own [-4.7 -8.3 -8.0 -5.8 -3.1 -1.6 -5.9] nbr [-1.9 -5.2 -1.1 2.2 3.4 -2.4 -5.5]; COPS4 own [-3.2 -3.3 -2.2 -1.4 1.1 3.6 -2.8] nbr [1.8 -6.5 -8.5 -12.7 -0.7 2.8 -8.3]; HINFP own [4.5 6.3 4.6 4.5 -2.5 5.0 4.5] nbr [3.1 2.5 1.2 -3.4 1.6 2.3 6.6]; MYO9B own [-1.2 1.9 2.8 2.9 3.5 -8.2 3.4] nbr [-1.0 -2.0 -2.0 -1.9 -6.5 7.0 1.2]; FAM153B own [-1.1 1.7 3.3 1.7 -2.8 1.5 1.4] nbr [-1.5 5.1 4.8 2.5 -2.2 5.8 4.1].
Literature (Crossref-verified): SSB/La: Mahony et al., Sci Rep 2017, doi:10.1038/s41598-017-15197-9 (La promotes RIG-I-mediated type I/III IFN after Sendai virus; knockdown in HEK293T raised infection and lowered IFN-beta/lambda1, CCL5 and IFN-lambda1 secretion; field contested). HINFP: Zheng et al., Oncogene 2022, doi:10.1038/s41388-022-02371-1 (HINFP downregulation induces SASP, promotes metastasis non-cell-autonomously, bladder cancer; only title/abstract seen); Xie et al., PNAS 2009, doi:10.1073/pnas.0905651106 (HINFP, the final histone H4 gene activator in cyclin E/CDK2 pathway). MYO9B: Chandhoke et al., Mol Biol Cell 2012, doi:10.1091/mbc.e11-09-0803 (Myo9b knockdown disrupts tight junction proteins and raises permeability; effect propagated to neighbouring cells, per search summary); Hegan et al., Cytoskeleton 2016, doi:10.1002/cm.21292 (Myo9b-null mice: impaired barrier). COPS4: no direct study; CSN-Notch (Serrate) signalling to neighbouring cells in Drosophila (RAI et al., BioStudies record doi:10.6019/s-biad3342; the journal article metadata was not confirmed); Graves et al., PLoS ONE 2012, doi:10.1371/journal.pone.0037615 (Notch activates Yorkie non-cell-autonomously; not CSN). FAM153B: 93% identical to FAM153A, pseudogene paralog FAM153CP; Vesuvius resource warns that two or more sgRNAs have multiple genomic target sites, potentially causing DNA damage (resource, not a paper); function unannotated.

## T. Same selection without any own-cell filter (spatial z > autonomous z; reproducible in disjoint halves; top 5 by spatial z)
Reproducible = spatial z > 2 in each half and cosine between halves > 0.3. No own-cell z gate, no pooled-null threshold. Control-like groups and OR controls excluded.
PNAS: 112 genes with spatial z > autonomous z; 32 reproducible; top 5 unchanged (COPS4, HINFP, SSB, MYO9B, FAM153B; section S).
PERISCOPE: 7160 genes with spatial z > autonomous z; 7 reproducible: LIPC 3.4 (own 2.0), ADI1 3.1 (own ~0), C17orf67 2.9 (0.6), RSPH14 2.6 (1.7), ELMO1 2.1 (-0.9), FAM13A 2.0, CCDC189 1.5. Null check: 0 of 382 OR controls pass the same criteria, so expected chance passes among ~20,000 genes are 0 by the point estimate but up to ~160 at the 95% upper bound (rule of three); 7 is not distinguishable from chance.
Literature (search summaries; ADI1 and ELMO1 papers Crossref-checked): LIPC hepatic lipase, secreted by liver, binds heparan sulfate proteoglycans; no study of expression in HeLa/non-hepatic cells found (minimal expression elsewhere per a secondary source). ADI1 acireductone dioxygenase, methionine salvage; tumour suppressor in HCC via SAM/caveolin-1 (doi checked below); no human knockdown phenotype found; not secreted. C17orf67 uncharacterised, predicted extracellular, locus linked to growth/scoliosis. RSPH14 ciliary radial spoke stalk protein, testis/airway-biased, no function in non-ciliated cells known. ELMO1: DOCK180 co-GEF for Rac, engulfment/migration, cell-autonomous in all sources found; no non-cell-autonomous study.
