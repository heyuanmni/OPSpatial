# OPSpatial — handoff for the next session

Last active work: 2026-10-10. Handoff written 2026-12-04. Read this file, then `docs/README.md`
(the docs map), then `vnext/INDEX.md` (every script by topic). A shorter scientific briefing written
during the work is at `vnext/artefacts/SPATIAL/AGENT_BRIEF.md`.

## What the project is

Non-cell-autonomous (neighbour) effects in optical pooled CRISPR screens: for each perturbed gene, how
does it change the phenotype of *different-guide* cells touching it? Screens: **Funk** (HeLa, 5,050
essential genes, ~31M cells, day 3; DAPI/γH2AX/phalloidin/tubulin), **PERISCOPE** HeLa and A549
(genome-wide, day 7, ~6× fewer cells per guide), **PNAS 2023 antiviral OPS** (Zenodo 5013414 S2,
2 wells), **CZ Biohub A549** label-free (gene-level only; no per-cell data public).

- `main` = shipped baseline (Step 19/20 pipeline, `pipeline/`, `periscope/`, `results/`, README).
- `vnext` = research prototype, **PR #1**, **additions only**: never modify any file under
  `pipeline/`, `periscope/`, `results/`, the original `docs/*.md` (FRAMEWORK/ENCODER/PARAMETERS),
  `README.md` or `report_numbers.py`. `report_numbers.py` must keep reproducing the README table.

## Where things are

| what | where |
|---|---|
| vNext code | `vnext/` (flat on purpose; see `vnext/INDEX.md`). Run from `vnext/`. |
| Run logs | `vnext/log/` |
| Small results (all JSON/MD outputs, 3 MB) | `vnext/artefacts/{SPATIAL,PERISCOPE,XVAL}/` mirrors `/mnt/SPATIAL/vnext`, `/mnt/PERISCOPE/vnext`, `/mnt/XVAL` |
| Consolidated numbers | `vnext/artefacts/SPATIAL/RESULTS_INDEX.json` |
| Full artefacts (npz/npy/pkl, ~90 GB) | GCE persistent disk **`hmni-attached`** mounted at `/mnt` on VM **`hmni-misc`** (GCP project `lasagna-199723`, us-central1-a). File list with sizes: `vnext/artefacts/MANIFEST.tsv` |
| Upstream inputs | `/mnt/SPATIAL/step16` (Funk per-cell tables), `/mnt/SPATIAL/step19`, `/mnt/SPATIAL/step20`, `/mnt/PERISCOPE/step19rich` + `/mnt/PERISCOPE/rich` (incl. A549, 11.2M cells, 9 plates), `/mnt/CZB_OPS`, `/mnt/QPROF/groundtruth` (CORUM/STRING priors), `/mnt/XVAL/avail` |
| Frozen config | `vnext/FROZEN.json` (all choices fixed on Funk before PERISCOPE was run) |
| Python | `/home/unix/hni/anaconda3/envs/sentinel/bin/python` (pinned: `vnext/requirements-sentinel.txt`). Tests: `cd vnext && $PY run_tests.py` (19 pass) |
| GPU | VM `hmni-hemaverse` (us-central1-b, 2× A100, conda env `eva`, `/data` disk; trainers in `/data/opspatial_dl`, `/data/cond`). **Stopped**; start only for training, stop when idle; ssh is flaky for long commands (scp a script, run short commands). |

None of `/mnt` is in git: a session not on `hmni-misc` can read the numbers in `vnext/artefacts/` but
cannot rerun anything until the disk is attached (or the needed files are staged; build the transfer
list from the scripts that read the files, not by guessing).

## Where the science stands

Grade every real-data claim as a **design-calibrated spatial response**, never an identified mechanism.

1. **Spatial adds essentially nothing orthogonal to autonomous features.** A+S beats A on 7/9
   CORUM/STRING priors, A+S⊥ on 1/9. Within-guide dispersion (mAP 0.1403) beats and fully contains the
   spatial signature (0.0539); `S | mean + dispersion` = noise floor. Autonomous bar = **0.1830**.
   ~83–88% of reproducible neighbour energy is predictable from the autonomous contrast; true new
   information plausibly 5–10%.
2. **Cross-screen replication is structural, not gene-for-gene.** Direction in the shared 44-feature
   DAPI+phalloidin+shape basis replicates (z = 6.96, degree-partialled; HeLa only). Per-gene magnitude
   does not: self contrast reaches 57% of the attenuation ceiling, sender 10%. Proteostasis
   (40S ribosome, proteasome) + Arp2/3 are the complex-coherent senders = known cell competition.
3. **Signal shape:** ~2-D (competition polarity + neighbour size), actin-dominated, short range
   (~1.5× near/far after density matching), additive in dose, sender-specific / receiver-general.
   Non-targeting guides are the extreme *winner* pole; OR cutting controls sit at neutral.
4. **Residual genes do not replicate** (XVAL B1/B5): DNM2, PPP1CB, RRM1, FBXW7, CDC42 and the
   proteasome/focal-adhesion residual all fail in PERISCOPE (0/382 controls called; only DNM2 was
   powered there and it fails). Never present them as validated.
5. **Architecture:** conditional model M1n wins power, FDR and R² everywhere; PCA wins only Funk sender
   reliability. Deep downstream models never beat the linear estimator.

## Open threads (pick up here)

- Fold `docs/XVAL_LOG.md` (A–T) and the new-information result into `docs/VNEXT_RESULTS.md` and
  `docs/VNEXT_PAPER.md`; update `docs/VNEXT_VALIDATION.md` (residual genes did not replicate).
- PERISCOPE A549 conditional cache does not exist yet (`vn_pscope_cond_cache.py` is HeLa-only,
  ~75 s/plate) — the obvious third screen.
- Leakage: actin structure is boundary-controlled but not mask-erosion-verified (needs raw images,
  not available from the precomputed features).
- Unresolved discrepancy: shipped clonality headline 27.9% same-guide contact edges at 54× vs
  measured 52.0% at 106× (ratio ≈ 2 both ways, likely directed/undirected counting); originating
  script never found.
- `docs/DNM2_followup_plan.md`: proposal, nothing run. Map figures: gene labels collide in dense
  clusters.
- External validation in non-OPS data is blocked on data availability (needs whole-transcriptome,
  cell-typed, single-cell, competition-active tissue).

## Rules learned the hard way (each produced a wrong result at least once)

- **Outcome.** `X40_total` (cell-intrinsic features, no geometry regression) is primary. `X40` is
  residualised on post-treatment geometry: interpret only as a conditional sensitivity arm.
- **Controls.** Test against **OR cutting controls**; NTC guides do not cut, so they are for
  normalisation only. Always confirm the control count in a test is > 0.
- **Clone exclusion is load-bearing.** Same-guide edges must be excluded in the graph; no permutation
  null (edge or whole-clone) fixes the leak (R² 0.22 vs 0.0001). It is an estimand problem.
- **Nonlinear residual trap.** Removing the linear projection of S on A leaves a fake "orthogonal"
  residual when S = f(A). Test S⊥ against an untrained network on the same input, not against zero.
- **Reliability from disjoint training data.** Leave-one-plate-out fold halves share 7/8 of the
  training plates and inflate DL sender reliability by +0.74. Use `TRAINPLATES="0,1,2,3;4,5,6,7"` in
  `vn_cond_sweep.py`, score with `vn_cond_halfrel.py`. Divide out seed-to-seed SGD noise when
  comparing to deterministic PCA (`vn_cond_seedrel.py`).
- **One shared basis.** Per-fold PCA bases cancel when averaged (crippled PCA 17×, twice). Build one
  plate-balanced basis shared across folds and arms. Check which basis every 44-column array is in
  (X40_total 40+4 vs shared 44 features) before indexing by feature name.
- **Spike-in nulls** must be built from unspiked genes only (49.5% spiked collapsed power to ~0).
- **Density.** kNN degree (`deg_graph_all`) is capped by construction; use `log1p_n150` / `deg150`.
  Stratify on density before testing distance; drop sub-12 µm edges (split nuclei).
- **Direction.** Contrasts live in a ~3-D space, so median |cos| among magnitude-matched genes is
  ~0.4, not 0. Use magnitude-matched direction nulls; report block excess over each block's own noise.
- **Coherence claims** only for obligate CORUM complexes (not gene-name prefixes) and only above the
  signal floor (|mag| ≥ 2.5, ≥ 3 strong members).
- **Size–intensity confound.** DAPI texture/mean correlate −0.73/−0.78 with cell size across genes;
  size-adjust or use phalloidin, tubulin or DAPI-integrated.
- **Multiplicity.** gene × feature grids are ~38k tests; BH the whole grid.
- **Ops.** Never edit a running script (bash reads by byte offset); run long jobs from a private copy.
  Check process liveness by PID, not `pgrep -f` pattern. Keep all compute and storage in
  `lasagna-199723`. Buckets and pre-existing data are read-only. Terminate finished background agents
  once their report is on disk.
