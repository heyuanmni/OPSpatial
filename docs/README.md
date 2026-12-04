# docs/ map

Start with `../CLAUDE.md` (handoff: state, data, rules), then the documents below in the order listed.
`VNEXT_RESULTS.md` is the single source of truth for numbers; every other vNext document should
trace to it or to `XVAL_LOG.md`.

## vNext (branch `vnext`, PR #1)

| document | role | status |
|---|---|---|
| [VNEXT_RESULTS.md](VNEXT_RESULTS.md) | every measured number, §0–18, including the negative ones and all corrections | authoritative up to 2026-09-29 |
| [XVAL_LOG.md](XVAL_LOG.md) | 6 h external cross-validation run, sections A–T | authoritative for 2026-10-09/10; **not yet folded into RESULTS/PAPER** |
| [VNEXT_PAPER.md](VNEXT_PAPER.md) | working manuscript, Figs 1–5 (target: Nature Methods / Nature Biotech methods + phenomenon) | current draft; lacks the new-information and XVAL replication results |
| [VNEXT_METHOD.md](VNEXT_METHOD.md) | estimand, objective, assumptions, inference | current |
| [VNEXT_CONDITIONAL_MODEL.md](VNEXT_CONDITIONAL_MODEL.md) | conditional model p(x \| g, N, ρ): M0–M3 ladder, PCA baseline, calibration via stratified shuffle | current |
| [VNEXT_DL_BENCHMARK.md](VNEXT_DL_BENCHMARK.md) | learned readouts vs the PC readout (negative) | closed |
| [VNEXT_CLONE_EXCLUSION.md](VNEXT_CLONE_EXCLUSION.md) | why same-guide edge exclusion cannot be replaced by any permutation null | closed |
| [VNEXT_MOMENTS.md](VNEXT_MOMENTS.md) | dispersion signature contains the spatial one; autonomous bar 0.1830 | closed |
| [VNEXT_SPATIALPROP_MAP.md](VNEXT_SPATIALPROP_MAP.md) | SpatialProp-style learned readout adds nothing | closed |
| [VNEXT_MIRROR.md](VNEXT_MIRROR.md) | per-gene neighbour vs autonomous profile figures | closed |
| [VNEXT_VALIDATION.md](VNEXT_VALIDATION.md) | ranked wet-lab hypotheses with kill criteria | needs update: DNM2/PPP1CB/CDC42 did not replicate (XVAL B1/B5) |
| [DNM2_followup_plan.md](DNM2_followup_plan.md) | proposal, nothing run | open |
| [METHODS_FIGURE_BRIEF.md](METHODS_FIGURE_BRIEF.md) | brief for the poster method schematic | open |
| [VNEXT_MAINTEXT.md](VNEXT_MAINTEXT.md), [VNEXT_NARRATIVE.md](VNEXT_NARRATIVE.md) | earlier framings (Figs 1–3; "density artefact" narrative) | superseded by VNEXT_PAPER.md, kept for history |
| [vnext_report.html](vnext_report.html) | standalone HTML report, every figure + headline numbers (`vnext/vn_html_report.py`) | snapshot |
| [interactive/](interactive/) | interactive perturbation map | snapshot |

## Baseline (shipped Step 19/20 pipeline; do not modify)

[FRAMEWORK.md](FRAMEWORK.md), [ENCODER.md](ENCODER.md), [PARAMETERS.md](PARAMETERS.md), and the
top-level [README.md](../README.md). Note: FRAMEWORK.md's "β has always been τ_direct" framing is
wrong under potential outcomes (it conditions on post-treatment geometry); vNext's `X40_total` is the
primary outcome and `X40` is a labelled sensitivity arm.

## figures/

| path | contents | built by |
|---|---|---|
| `figure1-5.{svg,pdf,png}`, `fig4_replication.*` | manuscript figures | `vnext/vn_figures.py`, `vn_fig_repl.py`, `vn_fig5.py` |
| `poster/A–T_*.{svg,pdf,png}` | standalone poster panels | `vnext/vn_poster_panels.py`, `vn_discord_figs.py` |
| `svg/` | standalone SVG analysis figures (PHATE, mirror, modules, volcano) | `vnext/vn_svg_figs.py`, `vn_mirror_figs.py`, `vn_sp_phate.py` |
| `editable/` | copies of the manuscript and poster SVGs with text kept as text, for Illustrator | same as above |
| `maps_*`, `phate_*`, `embed_*`, `magstruct_*`, `titration_*`, `complex*`, `functional_*` | conditional-model contrast maps | `vnext/vn_cond_*.py` |
| `volcano_*`, `pnas_*`, `dose_guides*` | XVAL run figures | `vnext/xval_*.py`, `vn_cond_volcano.py` |

Rebuild all manuscript/poster figures from durable artefacts with `vnext/vn_rerun_figures.sh`.

## ../slides/

Two decks saved as artifact snapshots (2026-10-09): `spatialops_v2` (technical, 13 slides) and
`spatialops_investor` (8 slides; corrected 2026-10-09 to drop the non-replicating residual-gene claims).
