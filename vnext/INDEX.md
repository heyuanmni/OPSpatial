# vnext/ script index

Generated from each script's docstring. Scripts stay **flat in `vnext/`** on purpose: about 100 of them
insert their own directory on `sys.path` and import siblings (`vn_common`, `vn_kernels`, `vn_q`,
`vn_shared`, `vn_fitness`, ...), the `run_*.sh` launchers call them by bare name from `vnext/`, and the GPU
launchers `scp` them by absolute path. Moving them into subfolders would break all three. Run
everything from `vnext/` (`cd vnext && python vn_x.py ...`).

Artefacts are written to `/mnt/SPATIAL/vnext`, `/mnt/PERISCOPE/vnext` and `/mnt/XVAL` (see
`artefacts/MANIFEST.tsv`); the small JSON/MD outputs are mirrored in `artefacts/`. Run logs are in `log/`.


## Core estimator library (imported by other scripts; keep these importable from `vnext/`)

| script | what it does |
|---|---|
| `vn_common.py` | OPSpatial vNext -- shared paths, fold machinery, admission rules and IO contracts. |
| `vn_kernels.py` | numba kernels for sparse Gram / cross-product accumulation. |
| `vn_q.py` | vNext [2] -- clone-adaptive independent-founder weights q_ij, and the well-mixed diagnostic. |
| `vn_shared.py` | vNext -- cross-dataset replication in a COMMON feature basis. |
| `vn_fitness.py` | vNext -- fitness-conditioned spatial effects. |
| `vn_graphs.py` | vNext -- candidate graph constructions, behind one interface. |
| `vn_joint.py` | vNext [3b] -- the joint multi-perturbation exposure-response model. |
| `vn_pheno.py` | vNext [1a] -- X40_total: the geometry-UNCONDITIONED phenotype representation. |
| `vn_resid.py` | vNext [1b] -- cross-fitted removal of the recipient's own (autonomous) phenotype. |
| `vn_exposure.py` | vNext [3a] -- the sparse exposure matrix E, its block centring, and the degree nuisance. |
| `vn_perm.py` | vNext [4] -- randomization inference. |
| `vn_stats.py` | vNext -- calibration, multiplicity and call tables for any vNext permutation output. |
| `vn_sim.py` | vNext -- synthetic generator and benchmark. |
| `vn_signature.py` | vNext -- perturbation-level signatures A_g, S_g, O_g and the autonomous-orthogonal S_perp_g. |
| `vn_modules.py` | Shared functional-module annotation for the Funk essential-gene library. |
| `vn_corrected.py` | vNext -- the DENSITY- AND CLONE-SIZE-CORRECTED estimator. |
| `vn_cond_models.py` | vNext -- the ladder: M0/M1/M2/M3 behind one forward(batch) -> mu. |

## Conditional model p(x | g, N, rho): cache, fits, calibrated contrasts (docs/VNEXT_CONDITIONAL_MODEL.md)

| script | what it does |
|---|---|
| `vn_cond_cache.py` | vNext -- per-cell cache for the conditional model p(x_i \| g_i, N_i, rho_i). |
| `vn_cond_cache_spike.py` | vNext -- per-cell cache for the conditional model p(x_i \| g_i, N_i, rho_i). |
| `vn_cond_train.py` | vNext -- train one ladder config and emit the per-gene sufficient statistics the paired ddR2 primary needs. |
| `vn_cond_sweep.py` | vNext -- load the cache ONCE, then run a whole sweep of fits in-process. |
| `vn_cond_pca.py` | vNext -- the PCA baseline: can the three contrasts be had with no learning at all? |
| `vn_cond_calib.py` | vNext -- calibrated per-gene tests, with two independent nulls and two independent control sets. |
| `vn_cond_contrasts.py` | vNext -- the three questions as calibrated per-gene tests. |
| `vn_cond_eval.py` | vNext -- the paired, gene-clustered ddR2 primary, with a pre-registered equivalence test. |
| `vn_cond_fair.py` | vNext -- PCA vs the learned model, with the comparison made FAIR. |
| `vn_cond_halfrel.py` | vNext -- HONEST split-half reliability: train on disjoint plate halves. |
| `vn_cond_seedrel.py` | vNext -- separate SGD noise from estimation noise in the disjoint-half reliability. |
| `vn_cond_spike.py` | vNext -- synthetic positive controls: power to recover a KNOWN sender effect. |
| `vn_cond_sparse.py` | vNext -- does the learned model beat PCA where support is THIN? |
| `vn_cond_shuffle.py` | vNext -- the null that cannot collapse: post-hoc stratified shuffle of FITTED contrasts. |
| `vn_cond_curve.py` | vNext -- the one contrast where the network is NOT dominated by closed form. |
| `vn_cond_recv.py` | vNext -- RECEIVER features: is a cell more or less responsive to neighbours than additive? |
| `vn_cond_guide_halves.py` | vNext -- gene-level AND guide-level closed-form contrasts in disjoint plate halves, cached once. |
| `vn_cond_newinfo.py` | vNext -- does the neighbour contrast carry anything the autonomous contrast does not? |
| `vn_cond_newgenes.py` | vNext -- analysis 1: which genes carry a neighbour effect the autonomous contrast does not explain? |
| `vn_cond_dose.py` | vNext -- analysis 2: does a guide's neighbour effect track that guide's own strength? |
| `vn_cond_decay.py` | vNext -- does the sender effect depend on contact distance, within the graph we actually have? |
| `vn_cond_decay_chan.py` | vNext -- is the near-contact excess boundary-borne (bleed) or interior-borne (real)? |
| `vn_cond_decay_leak.py` | vNext -- is the near-contact sender enrichment biology, or segmentation bleed? |
| `vn_cond_decay_strat.py` | vNext -- does contact distance matter AFTER local density is held fixed? |
| `vn_cond_interpret.py` | vNext -- HOW a perturbation differs from control, not whether it does. |
| `vn_cond_divergent.py` | vNext -- subunits that go with their complex on one contrast but not the other. |
| `vn_cond_volcano.py` | vNext -- neighbour z vs self z, within three levels of local crowding. |

## Conditional model: contrast maps (PHATE/UMAP/PCA, alpha titration, CORUM overlays)

| script | what it does |
|---|---|
| `vn_cond_alpha.py` | vNext -- how much magnitude should the map keep? Sweep it, and let CORUM choose. |
| `vn_cond_embed.py` | vNext -- PHATE vs UMAP vs PCA on the contrast directions, scored rather than eyeballed. |
| `vn_cond_magstruct.py` | vNext -- how much of the embedding's structure is effect MAGNITUDE? |
| `vn_cond_maps.py` | vNext -- the final maps, at the alpha and gate the sweep chose. |
| `vn_cond_maps_final.py` | vNext -- the presentation figure: PHATE at alpha = 0, labels that do not collide. |
| `vn_cond_maps_final_all.py` | vNext -- the presentation figure: PHATE at alpha = 0, labels that do not collide. |
| `vn_cond_maps_phate.py` | vNext -- the final maps drawn with PHATE instead of UMAP, scored at the SAME settings. |
| `vn_cond_maps_umap_all.py` | vNext -- the presentation figure: PHATE at alpha = 0, labels that do not collide. |
| `vn_cond_phate.py` | vNext -- PHATE maps of the per-gene contrast vectors, coloured by what the effect IS. |
| `vn_cond_titrate.py` | vNext -- alpha titration for the contrast maps, scored and shown. |
| `vn_cond_complexfig.py` | vNext -- CORUM complexes on the contrast map, deduplicated and legible. |
| `vn_cond_complexmap.py` | vNext -- one panel per CORUM complex on the alpha=0.25 PHATE map, annotated by Funk cluster. |
| `vn_cond_complexrainbow.py` | CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels. Neighbour panel keeps all scored genes, autonomous pa |
| `vn_cond_complexrainbow_phate.py` | CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels. Neighbour panel keeps all scored genes, autonomous pa |
| `vn_cond_complexrainbow_same.py` | CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels. Neighbour panel keeps all scored genes, autonomous pa |
| `vn_cond_complexrainbow_sil.py` | CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels. Neighbour panel keeps all scored genes, autonomous pa |
| `vn_cond_complexrainbow_sil_phate.py` | CORUM complexes as a rainbow on the UMAP (alpha 0.5) maps; everything else grey; no gene labels. Neighbour panel keeps all scored genes, autonomous pa |
| `vn_cond_functional_guides.py` | Functional categories on the PHATE (alpha 1.0) maps, all genes. Categories from GO term names (curated regex per category, gene assigned to the catego |
| `vn_cond_functional_guides_v2.py` | Functional categories on the PHATE (alpha 1.0) maps, all genes. Categories from GO term names (curated regex per category, gene assigned to the catego |
| `vn_cond_functional_phate.py` | Functional categories on the PHATE (alpha 1.0) maps, all genes. Categories from GO term names (curated regex per category, gene assigned to the catego |

## Does spatial add information beyond autonomous? (orthogonality, dispersion, CORUM/STRING mAP)

| script | what it does |
|---|---|
| `vn_eval.py` | vNext -- CORUM/STRING evaluation of the seven required feature arms. |
| `vn_as_grid.py` | vNext -- does the SPATIAL block add anything to the AUTONOMOUS one, at 58 vs 202 features? |
| `vn_symmetric_map.py` | vNext -- the additivity test with BOTH arms given identical statistical treatment. |
| `vn_comp_analyse.py` | How big is the composition term, and does it manufacture the self-vs-neighbour concordance? |
| `vn_comp_map.py` | vNext -- does the composition-corrected spatial signature add to autonomous in mAP? |
| `vn_comp_map_total.py` | vNext -- does the composition-corrected spatial signature add to autonomous in mAP? |
| `vn_composition_term.py` | vNext -- the composition term the estimator's residual leaves in. |
| `vn_dispersion_map.py` | vNext -- does WITHIN-GUIDE VARIANCE carry gene-level information beyond the mean? |
| `vn_disp_ncontrol.py` | Is the dispersion signature's retrieval an abundance artifact? |
| `vn_nesting.py` | vNext -- is the SPATIAL signature contained inside the within-guide VARIANCE? |
| `vn_sender_sign.py` | vNext -- is the SpatialProp SENDER signature just the autonomous profile, and with which sign? |
| `vn_scbd_corum.py` | vNext -- CORUM benchmark re-implemented to mirror Makino et al., "Supervised Contrastive Block Disentanglement" (arXiv:2502.07281), Appendix A.3. |
| `vn_auto_split.py` | vNext -- plate-group split-half of the AUTONOMOUS profile, so it can be whitened like the spatial one. |
| `vn_auto_total.py` | vNext -- the autonomous profile computed BOTH ways: total and geometry-conditioned. |
| `vn_spatial_only.py` | vNext -- perturbation-level analysis using ONLY the spatial (neighbour) features. |
| `vn_compare.py` | vNext -- the required-comparison grid, collected into one machine-readable table. |
| `vn_armcompare.py` | vNext -- head-to-head comparison of estimator arms on a common footing. |

## Confounds and diagnostics (clone leak, density, contamination, graph choice, power)

| script | what it does |
|---|---|
| `vn_cloneperm.py` | vNext -- is the same-guide edge exclusion needed, or does the null already handle the clone? |
| `vn_cloneperm_expo.py` | vNext -- exposures under the CLONE-PRESERVING null, for both edge policies. |
| `vn_sameclone_expo.py` | vNext -- exposure WITH same-guide (clone-mate) edges kept: a positive control for the confound. |
| `vn_leak_probe.py` | vNext -- measure the clonal leak DIRECTLY, without training anything. |
| `vn_shortcut.py` | vNext -- shortcut / leakage diagnostics on the REAL data. |
| `vn_bleedover.py` | vNext -- is the autonomous/spatial concordance real biology or perturbation-miscalling bleedover? |
| `vn_bleedover2.py` | vNext -- bleedover analysis, part 2: gene-level discordance, band profile, and plausibility. |
| `vn_samegene.py` | vNext -- isolate the same-GENE-different-guide bleedover route. |
| `vn_contamsim.py` | vNext -- CONTAMINATION SIMULATION.  Inject a known miscall rate and measure what it manufactures. |
| `vn_densecheck.py` | Run the PURE-DENSITY synthetic through the CORRECTED pipeline (degree partialled out of the outcome + clone-size-stratified null).  If the correction  |
| `vn_overlap.py` | Are the genes called on a purely DENSITY-driven synthetic outcome the SAME genes called on real data?  If so, the real calls are largely a density art |
| `vn_generality.py` | vNext -- is the density artefact GENERAL, or a quirk of one screen? |
| `vn_bias.py` | vNext -- is the PIPELINE biased toward calling fitness-affecting genes? |
| `vn_benchmark.py` | vNext -- the definitive benchmark: does the correction RECOVER TRUTH? |
| `vn_validate.py` | vNext -- does the frozen-information score approximation actually reproduce full refits? |
| `vn_precheck_triad.py` | vNext pre-check 4 -- is question (ii) identified, and is the Bramoulle lever available? |
| `vn_precheck_xj.py` | vNext pre-check 1 -- can the M3 `x_j` token be a primary arm, or does it leak? |
| `vn_precheck_xjdirect.py` | vNext pre-check 1b -- the channel that actually threatens the primary estimator. |
| `vn_graph_select.py` | vNext -- rank graph constructions on SIGNAL, with pre-registered protection. |
| `vn_nhop.py` | vNext -- N-hop titration of the neighbour effect. |
| `vn_nhop_official.py` | vNext -- official N-hop titration on the selected graph. |
| `vn_longrange.py` | vNext -- IS THE EFFECT ACTUALLY CONTACT-MEDIATED, OR A REGIONAL FIELD EFFECT? |
| `vn_ctrl_recipient.py` | vNext -- neighbour effects measured ONLY on control-guide recipients. |
| `vn_fullfeat.py` | vNext -- does the deposit contain neighbour signal we are discarding? |
| `vn_spike.py` | vNext -- minimum detectable effect, by spiking a KNOWN spillover into the REAL data. |
| `vn_guide_power.py` | vNext -- is the neighbour estimator powered at GUIDE level, not just gene level? |
| `vn_concordance.py` | vNext -- guide-level concordance. |
| `vn_concordance_recheck.py` | vNext -- redo every concordance number against BOTH autonomous profiles. |
| `vn_guide_profiles.py` | vNext -- per-GUIDE neighbour profiles, as an alternative to per-GENE. |
| `vn_nested.py` | vNext -- nested exposure-mapping comparison. |
| `vn_dose.py` | vNext -- dose-response: does the neighbourhood effect scale with donor exposure? |

## PERISCOPE transfer arm (frozen on Funk first; FROZEN.json)

| script | what it does |
|---|---|
| `vn_periscope.py` | vNext -- PERISCOPE transfer arm.  Every choice was frozen on Funk first (see FROZEN.json). |
| `vn_eval_pscope.py` | vNext -- the seven-arm CORUM/STRING evaluation, on PERISCOPE. |
| `vn_pscope_channels.py` | vNext -- PERISCOPE channel-resolved spatial-only neighbour statistic, for cross-screen PC hits. |
| `vn_pscope_cond_cache.py` | vNext -- PERISCOPE HeLa conditional cache, for external validation of the Funk result. |
| `vn_pscope_ctrlrecip.py` | vNext -- PERISCOPE HeLa under the Perturb-FISH design: recipients restricted to control guides. |
| `vn_pscope_halfsplit.py` | vNext -- split-half signatures for PERISCOPE HeLa, to test the whitened readout on a screen the method was not developed on. |
| `vn_pscope_lda.py` | vNext -- does the noise-whitened readout transfer to PERISCOPE HeLa? |
| `vn_pscope_repl.py` | vNext -- does Funk's conditional result replicate in PERISCOPE? |
| `vn_pscope_score.py` | vNext -- score the PERISCOPE conditional fits: calibration, then replication. |

## Cross-screen replication and hit-set structure (Results §11f, §16-17)

| script | what it does |
|---|---|
| `vn_replicate.py` | vNext -- cross-dataset replication of gene-level spatial effects. |
| `vn_replhits.py` | vNext -- DECISIVE cross-lab replication test + per-gene hit list. |
| `vn_replanalysis.py` | vNext -- biological read-out of the cross-lab replicating non-cell-autonomous signal. |
| `vn_hitrepl.py` | vNext -- HIT-RESTRICTED cross-lab replication (two complementary tests). |
| `vn_funkhit_val.py` | vNext -- run every replication/validation arm restricted to FUNK HITS. |
| `vn_crossscreen_pc.py` | vNext -- Funk vs PERISCOPE global spatial-only PC hits, and the DAPI/phalloidin PC run on replicating hits. |
| `vn_hitset_structure.py` | Structure of the non-cell-autonomous phenotype (Results §17). |
| `vn_fig5_data.py` | vNext -- Figure 5 data: band-resolved neighbour effects and the receiver axis IN THE SHARED BASIS. |

## Learned readouts / deep learning (all negative vs linear; docs/VNEXT_DL_BENCHMARK.md). GPU scripts run on hmni-hemaverse

| script | what it does |
|---|---|
| `vn_dl_ae2.py` | vNext -- unsupervised non-linear basis, done properly. |
| `vn_dl_agg2.py` | vNext -- aggregation-aware readout, at an aggregation scale where the signal actually exists. |
| `vn_dl_apply.py` | vNext -- apply the learned readout to every cell and rebuild the gene-level spatial signature. |
| `vn_dl_apply2.py` | vNext -- apply the curation-free learned readouts to every cell, in ONE pass over the wells. |
| `vn_dl_cache.py` | vNext -- build the training cache for a learned readout on PRIMARY (CellProfiler) features. |
| `vn_dl_cache2.py` | vNext -- training cache for a learned readout with NO curated labels. |
| `vn_dl_grid.py` | vNext -- does a learned readout beat PCA on the SAME primary features? |
| `vn_dl_grid2.py` | vNext -- does ANY learned readout beat the linear one, on held-out genes? |
| `vn_dl_quad.py` | vNext -- is there ANY neighbour information a non-linear readout can see that a linear one cannot? |
| `vn_dl_robust.py` | vNext -- robust aggregation: the other way a non-linear per-cell map can help. |
| `vn_dl_train.py` | vNext -- learned readout on PRIMARY (CellProfiler) features.  Runs on the A100 box. |
| `vn_dl_train2.py` | vNext -- learned readout, curation-free supervision, gene-disjoint folds.  A100 box. |
| `vn_full_apply.py` | vNext -- apply the full-data models to every edge and build split-half gene signatures. |
| `vn_full_apply_gpu.py` | vNext -- apply the full-data models to every edge and build split-half gene signatures. |
| `vn_full_cache.py` | vNext -- FULL-dataset, EDGE-LEVEL cache for the per-cell and joint-neighbourhood arms. |
| `vn_full_grid.py` | vNext -- do the full-data per-cell and joint-neighbourhood readouts beat the linear one? |
| `vn_full_train.py` | vNext -- full-dataset training, two arms, both A100s via DDP. |
| `vn_hop2_cache.py` | vNext -- padded hop-2 neighbour tables, so a 2-hop model arm can be trained. |
| `vn_hop_train.py` | vNext -- 1-hop vs 2-hop model arms, full data, both A100s. |
| `vn_ctx_cache.py` | vNext -- denser CONTEXT graph for the hop model arms. |
| `vn_sr_cache.py` | vNext -- cache for the SENDER and RECEIVER model arms, under a chosen graph. |
| `vn_sr_train.py` | vNext -- SENDER and RECEIVER encoding models. |
| `vn_sr_train2.py` | vNext -- sender and receiver effects, by two independent routes. |
| `vn_spatialprop.py` | vNext -- SpatialProp-style: predict the masked centre cell from its neighbourhood's composition. |
| `vn_sp_map.py` | vNext -- does the SpatialProp-style learned readout ADD anything to the autonomous profile? |
| `vn_sp_phate.py` | vNext -- PHATE of the SpatialProp-derived gene features, beside the linear readouts. |
| `vn_sp_report.py` | vNext -- assemble the SpatialProp-adds-nothing write-up from the durable artefacts. |
| `vn_map_train.py` | vNext -- train the readout directly on retrieval, instead of on a surrogate. |
| `vn_halfsplit.py` | vNext -- split-half gene signatures, so the readout can be whitened by its own noise. |
| `vn_halfsplit_ae.py` | vNext -- split-half gene signatures in the AUTOENCODER's non-linear basis. |
| `vn_halfsplit_agg2.py` | vNext -- split-half signatures for the aggregation-aware arm, the last live learned candidate. |
| `vn_halfsplit_tanh.py` | vNext -- split-half signatures for the ROBUST readout, to test whether bounded influence and noise whitening compose. |
| `vn_lda.py` | vNext -- the optimal LINEAR readout: whiten the gene signature by the estimator's own noise. |
| `vn_lda_ae.py` | vNext -- does the learned non-linear basis add anything on top of noise whitening? |
| `vn_quad_grid.py` | vNext -- score the hand-built non-linear readout against the linear one, same basis. |
| `vn_phate_learned.py` | vNext -- PHATE of the learned model readouts, beside the linear ones. |

## Biology read-outs (annotation, channels, gamma-H2AX bystander, discordance, topology)

| script | what it does |
|---|---|
| `vn_annot.py` | vNext -- is the spatial signal enriched for genes that COULD act non-cell-autonomously? |
| `vn_annot2.py` | vNext -- band-resolved, rank-based annotation enrichment. |
| `vn_channel_hits.py` | vNext -- define Funk hits per CHANNEL (all channels, separately and together), then validate. |
| `vn_gh2ax.py` | vNext -- the genetic BYSTANDER effect: do DSB-generating knockouts raise gamma-H2AX in NEIGHBOURS? |
| `vn_gh2ax_analysis.py` | Analysis of the genetic bystander gamma-H2AX effect (reads vn_gh2ax.py artefacts). |
| `vn_gh2ax_receiver.py` | Receiver side of the genetic bystander effect (reads the per-cell cache from vn_gh2ax.py). |
| `vn_discord_feature.py` | vNext -- Funk only.  Every gene x FEATURE self-vs-neighbour sign flip that survives full multiplicity control AND reproduces across independent sgRNAs |
| `vn_discord_parametric.py` | vNext -- parametric version of the self-vs-neighbour discordance test. |
| `vn_discordant.py` | vNext -- is any gene's SPATIAL signature opposed to its own CELL-AUTONOMOUS signature? |
| `vn_complex_discord.py` | vNext -- sweep every CORUM complex (and every gene) for SELF-vs-NEIGHBOUR channel discordance. |
| `vn_guide_discord.py` | vNext -- GUIDE-level self-vs-neighbour discordance. |
| `vn_polarity.py` | vNext -- DIRECTIONAL test: do cells orient relative to a perturbed neighbour? |
| `vn_topology.py` | vNext -- nuclear nematic order and topological defects, and whether they can be recovered here. |
| `vn_topology_scale.py` | vNext -- does ANY coarse-graining scale separate real director-field defects from shuffled ones? |
| `vn_umap.py` | vNext -- single-cell UMAPs: how spatial features organise cells vs autonomous features. |

## External cross-validation run, 2026-10-09/10 (docs/XVAL_LOG.md; outputs in /mnt/XVAL)

| script | what it does |
|---|---|
| `xval_A.py` | Cross-validation A: the AUTONOMOUS contrast against published tables and other modalities. |
| `xval_A1.py` | A1 (corrected): signed comparison of Funk's published relative-change scores with our contrast. |
| `xval_candidates.py` | Genes whose spatial z exceeds their autonomous z (ratio > 1, own-cell z > 3), significant against controls, and reproducible in disjoint halves. Repro |
| `xval_candidates2.py` | Genes whose spatial z exceeds their autonomous z (ratio > 1, own-cell z > 3), significant against controls, and reproducible in disjoint halves. Repro |
| `xval_complex_outliers.py` | Complex members that behave reproducibly differently from the rest of their complex and from controls. Per screen and axis (own-cell, neighbour), per  |
| `xval_density.py` | Are there density-affected phenotypes?  (user request, 2026-10-09) Density here is measured from the FULL kept-cell coordinate set (clone-mates includ |
| `xval_density2.py` | Is the density effect a fitness effect?  Density from the full coordinate set (clone-mates counted, as in the pipeline), split into other-guide neighb |
| `xval_density3.py` | Density-modification rerun with other-guide density and clone-mate count as separate covariates (all wells). Variants: T total log1p(n150 all cells);  |
| `xval_dnm2.py` | What do DNM2-perturbed cells do to their neighbours? (Funk, 30.66M cells; different-guide edges only, i.e. clone-mates excluded.) Reference: OR cuttin |
| `xval_dnm2b.py` | (no docstring) |
| `xval_dose_model.py` | Dose-aware coupling model.  Learn, from CONTROL senders only (OR cutting controls + non-targeting), how a receiver's 40-PC phenotype responds to the s |
| `xval_export_guides.py` | Functional categories on the PHATE (alpha 1.0) maps, all genes. Categories from GO term names (curated regex per category, gene assigned to the catego |
| `xval_orient.py` | Nuclear vs cell-mask orientation: agreement, nematic order C(r), defects vs shuffle, alignment to contacts, and dependence on density.  Reuses vn_topo |
| `xval_pnas.py` | PNAS 2023 antiviral OPS (Carlson et al.), Zenodo 5013414 Dataset S2: do perturbed cells change their neighbours' phenotype? 7 features/cell, positions |
| `xval_pnas_fig.py` | (no docstring) |
| `xval_pnas_volcano.py` | (no docstring) |
| `xval_pnas_volcano_pca.py` | (no docstring) |
| `xval_power.py` | Power curve for the residual (neighbour beyond autonomous) test, by planted energy and gene support, for three statistics: A raw cross-half energy (cu |
| `xval_pscope_halves.py` | Cross-validation B: PERISCOPE gene- and guide-level contrasts in disjoint plate halves. |
| `xval_shrink.py` | Guide-level partial pooling for the per-guide contrasts.  For each guide, predict its contrast in half B from half-A data: x1 = the guide's own half-A |
| `xval_volcano_both.py` | Spatial z over autonomous z, one z per gene over ALL features, PNAS S2 and PERISCOPE HeLa. z = normal-equivalent of the chi-square tail of the PCA-whi |
| `xval_whiten_real.py` | Power curve for the residual (neighbour beyond autonomous) test, by planted energy and gene support, for three statistics: A raw cross-half energy (cu |

## Figures and reports

| script | what it does |
|---|---|
| `vn_figures.py` | vNext -- Figures 1-3, Nature style, SVG + PDF + PNG. |
| `vn_fig5.py` | vNext -- Figure 5: the structure of the non-cell-autonomous signal. |
| `vn_fig_repl.py` | vNext -- Figure 4: cross-screen replication in the shared DAPI+actin basis, and its biology. |
| `vn_poster_panels.py` | vNext -- every analysis panel as a standalone, poster-ready figure. |
| `vn_poster_payload.py` | vNext -- rebuild the poster panel payload from durable artefacts. |
| `vn_svg_figs.py` | vNext -- four standalone SVG figures (text kept as text for Illustrator editing). |
| `vn_mirror_figs.py` | vNext -- per-perturbation comparison of the NEIGHBOUR profile against the AUTONOMOUS profile. |
| `vn_discord_figs.py` | vNext -- figures for the self-vs-neighbour discordance sweep.  Same poster style as vn_poster_panels.py: Liberation Sans, fixed type scale, 300 dpi PN |
| `vn_html_report.py` | vNext -- standalone HTML report: every figure plus the headline numbers, in one file. |
| `vn_report.py` | vNext -- consolidate every machine-readable output into one index. |

## Downstream invariance-constrained DL model (`dl/`, see `dl/PLAN.md`; negative result)

| script | what it does |
|---|---|
| `dl/ablation.py` | Ablation grid: toggle each built-in invariance, score dual-axis (mAP quality + OR-lambda validity). Rank by mAP AMONG variants passing validity (OR-la |
| `dl/collect.py` | Collect trained tau_*.npy, run dual-axis eval (mAP + OR-lambda validity), emit ranked table. usage: collect.py <dir_of_tau_npy> |
| `dl/data.py` | Assemble the frozen-encoder recipient-neighbour dataset for the downstream DL model. |
| `dl/eval.py` | Dual-axis evaluation for the downstream DL ablations. |
| `dl/gpu_train.py` | Standalone GPU trainer: trains all ablation configs, saves tau_{cfg}.npy. No vn_common/priors. usage: gpu_train.py <data_dir> <out_dir> <NG> [epochs] |
| `dl/model.py` | Downstream invariance-constrained interaction model (frozen encoder input). |
| `dl/run_cpu.py` | Full ablation on CPU with RAM-cached batches: train each config, dual-axis eval, emit table. |
| `dl/spike_eval.py` | Evaluate spike-in ablation: detection POWER (recover the 200 spiked sender genes) + CALIBRATION (OR cutting-controls stay null). The RIGHT criterion f |
| `dl/train.py` | Train the invariance-constrained interaction model; return tau (the per-gene spatial embedding). |

## Launchers and tests

| file | what it does |
|---|---|
| `run_tests.py`, `tests/test_vnext.py` | test suite (`python run_tests.py`, no pytest needed) |
| `run_ablations.sh` | joint/marginal permutation ablations |
| `run_periscope.sh` | PERISCOPE A549 + HeLa transfer arm |
| `run_factorial.sh`, `run_resume.sh` | conditional-model factorial sweep and resume (GPU sweep on hmni-hemaverse, calibration locally) |
| `vn_rerun_figures.sh` | rebuild every figure from durable artefacts |
| `vn_dl_run_gpu*.sh`, `vn_full_run_gpu.sh`, `vn_hop_run_gpu.sh`, `vn_sr_run_gpu.sh`, `vn_sp_run.sh` | copy a trainer to hmni-hemaverse `/data/opspatial_dl` and launch it |
| `FROZEN.json` | every choice frozen on Funk before PERISCOPE was run |

