# A unifying conditional model of perturbed-cell phenotype

One model, three contrasts, on the 202 CellProfiler features. Innovation is in the encoder
*downstream* of the image processor. All testing references OR cutting controls; non-targeting is
used only for normalisation.

    x_i  ~  mu(g_i, N_i, rho_i)

| question | estimand |
|---|---|
| **(iii) self** | `mu(g_i=g, N=empty, rhobar) - mu(g_i=OR, ...)` |
| **(i) sender** | `mu(g_i=OR, N={g}, rhobar) - mu(g_i=OR, N={OR}, ...)` |
| **(ii) density** | `[dmu/drho at g] - [dmu/drho at OR]` -- effect MODIFICATION |

Each is an exact finite-difference counterfactual on one fitted function, so nothing rests on a
post-hoc attribution argument.

## The ladder, and what won

Six architectures, all predicting the same conditional mean, differing only in how the
neighbourhood **exposure mapping** is specified (Aronow & Samii) and how density enters.

| config | R2 (8 folds, 5,021 genes) |
|---|---|
| M2 -- FiLM density + receiver-gated neighbour term | 0.0834-0.0836 |
| **M1n -- nonlinear density + additive self/sender** | **0.083552** |
| M0n -- nonlinear density, no gene information | 0.077451 |
| M1 / M3 -- linear density, all variants | 0.0536-0.0541 |
| M1 r=32 -- low-rank bilinear interaction | 0.052355 |
| M0 -- linear density, no gene information | 0.046777 |

**M1n is the recommended model.** It ties the most elaborate arm with a fraction of the machinery
and is the only one whose parameters map one-to-one onto the three questions:

    mu_i = b + MLP(rho_i) + Uout(U[g_i]) + Vout(agg_j V[g_j])
           ~~~~~~~~~~~~~~   ~~~~~~~~~~~~   ~~~~~~~~~~~~~~~~~~
           density          self effect    sender effect

Scalability: one fit is ~25 s on an A100 over 30.7M cells / 97.6M edges, 714k parameters, all
5,050 perturbations jointly. That is what made a 336-fit permutation null affordable at all.

## Decomposition of the apparent M2 advantage

M2 was initially reported as winning by 0.030. It does not. M2 was the only arm with a *nonlinear*
density path, so its advantage confounded "nonlinear density" with "gene x density interaction".
M0n and M1n were added as controls to separate them:

| contrast | ddR2 | 95% CI |
|---|---|---|
| nonlinear density (M0n vs M0) | **-3.07e-02** | [-3.08e-02, -3.05e-02] |
| + gene information (M1n vs M0n) | -6.10e-03 | [-6.95e-03, -5.40e-03] |
| **+ gene x density interaction (M2 vs M1n)** | **+1.64e-04** | [+4.69e-05, +2.67e-04] |

The interaction CI **excludes zero on the positive side**: M2 is *worse* than M1n. The gene effect
(-6.10e-03) matches the independently measured autonomous effect (0.0069), which is a useful
validation that the model recovers the right quantity.

## Every elaboration beyond "nonlinear density + additive genes" does nothing or hurts

| axis | effect |
|---|---|
| rank 0 -> 32 (bilinear receiver x sender) | **hurts**, -1.3e-03 favouring r=0 |
| fixed -> learned exposure (M1 -> M3, attention) | ~3e-05, at the noise floor |
| mean -> sum aggregation | ~3e-05, at the noise floor |
| exclude -> include clone edges | +4.8e-04 for M1; ~0 for M3 |
| + gene x density interaction | **hurts**, +1.64e-04 |

This reproduces Ahlmann-Eltze, Huber & Anders (*Nat Methods* 2025) in a different modality: no
added capacity beats the simple additive baseline. Here it is a *supporting* result -- it justifies
shipping the interpretable model rather than an elaborate one.

The near-zero include/exclude gap does **not** mean clone exclusion is unnecessary. Predictive R2
is not the sender estimand: the model is handed `g_i` directly, so re-learning it from clone-mates
is redundant for prediction while still contaminating the sender *contrast*.

## Pre-checks that changed the design

**x_j token disqualified.** The planned gate -- `traceR2(mean_j x_j -> A[g_i])` -- gave a false
PASS at 0.0003, because bleedover copies the neighbouring *cell* and a single cell is mostly noise
about its gene's mean (leak ~ eps^2 x R2_auto ~ 4e-4). The channel that actually threatens the
primary is `mean_j x_j -> x_i` directly:

| predictor of x_i | traceR2 | x autonomous |
|---|---|---|
| `A[g_i]` autonomous | 0.0069 | 1.0x |
| `rho` | 0.0012 | 0.2x |
| **`mean_j x_j` (exclude)** | **0.1723** | **25.0x** |
| `mean_j x_j` (include) | 0.2160 | 31.4x |

861x the sender effect, and nearly orthogonal to the autonomous effect (adding `A[g_i]` moves
0.1723 -> 0.1776), so it is shared microenvironment plus bleedover. Revised gate for any future
phenotype-token proposal: the **direct** channel, not the genotype-directed one.

**Graph choice.** On the band-0 different-guide graph, mean degree 0.76 and **46.8% of cells
isolated**. mknn4 gives degree 1.78 and 13.5% isolated. The cache uses mknn4.

**Identification.** Intransitivity 0.8817, so the Bramoulle identification lever is available.
rho variance: 1.9% between gene, 54.4% within gene between tile, **43.7% within gene within tile**
-- question (ii) is identified, and the small between-gene share means the `g_i -> rho <- g_j`
collider path is weak.

## PCA baseline, and the architecture fix that answers it

The deliverable is three per-gene contrast vectors, so the honest baseline is not a smaller network
but **no network**: project onto the top 40 PCs, then take group means and within-gene OLS slopes.
Same folds, same OR referencing, same tile-centring, same shuffle null, same FDR.

First pass, PCA won outright -- but the comparison was unfair in two ways that had nothing to do
with either method, and the network had a real architectural defect.

**Unfairness fixed.** (a) PCA contrasts were 40-d and the network's 192-d, while the null scores
`||contrast||`, so the network was accumulating noise over 152 dimensions PCA never saw. (b) `||.||`
weights every direction equally though they carry very different estimator noise. Both are now
projected onto the same per-fold PCA basis and also scored in a noise-whitened metric.

**The defect.** `Uout = Linear(64 -> 192)` confined all 5,050 gene effects to one *shared*
64-dimensional subspace. **M1d** replaces it with a direct full-rank `(NG x 192)` embedding, so the
MSE optimum is exactly the per-gene mean residual -- the quantity PCA computes in closed form.

| contrast | estimator | metric | lambda_OR | calls |
|---|---|---|---|---|
| self | PCA | whitened | 0.471 | 79 |
| self | M1n (rank-64) | whitened | 0.780 | 72 |
| **self** | **M1d (full-rank)** | whitened | 0.558 | **86** |
| sender | PCA | whitened | 0.543 | 40 |
| sender | M1n (rank-64) | whitened | **6.336** | 54 |
| **sender** | **M1d (full-rank)** | whitened | 0.722 | **44** |

**The bottleneck did not bind on PREDICTION but did bind on the CONTRASTS.** M1d reproduces M1n's
per-fold R2 to four decimals (0.0897 vs 0.0898, ...), so on MSE the rank constraint is invisible --
the shared subspace captures the variance that matters. But forcing every gene through one basis
entangles the OR controls with real genes, the controls inherit structure that is not theirs, and
lambda inflates: 6.336 -> 0.722 on sender once the constraint is removed. **R2 is the wrong
diagnostic for a contrast estimator**, and checking it led to the wrong conclusion twice.

With the fix, M1d matches PCA on calibration and makes more calls on both contrasts in the whitened
metric, with lambda < 1 throughout. Top genes agree across all three estimators (self: RRM1, CFL1,
CAPZB, RPA1; sender: DNM2, RBX1, CAPZB).

## Question (ii) is negative: density does not interact with perturbation

The full dose-response `mu(g, rho)` over a 9-point grid, decomposed:

| component | share of energy |
|---|---|
| constant (gene's mean level across rho) | **99.2%** |
| linear in rho -- PCA can see this | 0.8% |
| **curvature -- the network's exclusive capability** | **0.0%** |

Density has a large, genuinely nonlinear MAIN effect (M0n vs M0 = -3.07e-02, ~4x the entire
autonomous effect) but it is **not modified by genetic perturbation**. The network's hypothesised
exclusive advantage has nothing to capture: the phenomenon is absent, not merely hard to measure.
Consistent with M2 vs M1n = +1.64e-04 (M2 worse) and with PCA's linear slope at lambda 1.001.

An earlier pass reported gamma(g) via a finite difference at +/-0.5 SD, which collapsed the learned
curve to exactly the linear quantity PCA computes -- destroying the capability being tested. The
curve decomposition above is the fair version.

## RESOLVED: why the first calibration failed -- two independent causes

The first pass gave lambda_OR = 129 with 28/28 OR controls called. Two hypotheses were proposed and
BOTH turned out to be true, for different parts of the problem.

### H1 -- the permutation null collapses for embedding terms. CONFIRMED.

| contrast | \|\|real\|\| | \|\|null\|\| | ratio | verdict |
|---|---|---|---|---|
| `d_self` | 0.8309 | 0.1576 | **0.190** | COLLAPSED |
| `d_nbr` | 0.2320 | 0.1126 | **0.485** | COLLAPSED |
| `d_dens` | 0.0661 | 0.0669 | **1.013** | preserved |

Under permuted labels there is no learnable gene signal, so weight decay and the optimiser shrink
the embeddings toward zero; the null concentrates near 0 instead of preserving magnitude and
randomising direction, and z inflates for every gene. The decisive detail is WHICH terms collapse:
exactly the two **embedding** terms (`U[g]`, `V[g]`), while the density term is untouched -- because
`MLP(rho)` does not depend on gene labels at all, so permuting them cannot change it. That is a
mechanistic confirmation, not just a suspicious ratio.

**A label-permutation null is invalid for an embedding-based estimator.** This generalises well
beyond this project.

### H2 -- the OR cutting controls are heterogeneous. CONFIRMED.

Split-half across plate folds -- reproducible structure means the set is not null:

| contrast | OR split-half r | real-gene split-half r |
|---|---|---|
| `d_self` | **0.972** | 0.991 |
| `d_nbr` | **0.833** | 0.862 |
| `d_dens` | **0.771** | 0.877 |

The 28 OR controls reproduce across independent plates almost as strongly as real genes. They cut
at 28 different loci in different chromatin contexts with different efficiencies, and they carry
real, gene-specific, reproducible structure. **They are not a null set**, so lambda_OR is inflated
for a genuine reason independent of H1.

### Consequence

No cutting control is truly null in a CRISPR screen -- every guide does something, and the ORs
demonstrably do. Significance should therefore be read off the permutation distribution directly
(where it does not collapse), with control sets as a sanity check rather than the calibration
anchor.

**One combination currently survives:** the DENSITY contrast under the permutation null -- the one
place the null did not collapse -- gives **lambda = 1.354, 227 calls, 1 of 28 OR controls**. Nearly
calibrated, and the only trustworthy test of the three as things stand.

For the two embedding contrasts the null must be replaced. The cheapest valid construction is a
post-hoc stratified shuffle of the FITTED contrast vectors within cells-per-gene bins: it preserves
the magnitude distribution exactly, so it cannot collapse, and it tests the right thing -- whether
gene g's contrast is specifically associated with gene g.

A second yardstick is being added: 63 NTC pseudo-genes built by splitting the 246 non-targeting
guides (689,608 cells), NTC-referenced so they are homogeneous by construction. OR remains the
*reference* for the contrasts themselves -- NTC guides do not cut and so cannot subtract the DSB
response.

## The working testing layer: post-hoc stratified shuffle

Shuffle the FITTED contrast vectors among genes within strata of cells-per-gene. Preserves the
magnitude distribution exactly, so it cannot collapse; needs no retraining; and tests the right
question -- is gene g's contrast specifically associated with gene g, rather than being an
arbitrary vector of that size from a gene of comparable support.

| model | question | lambda_OR | calls | OR calls (28) | NTCps calls (63) |
|---|---|---|---|---|---|
| M1n | (iii) SELF | **0.676** | 77 | **0** | **0** |
| M1n | (i) SENDER | 4.077 | 47 | **0** | **0** |
| M2 | (iii) SELF | **0.904** | 74 | **0** | **0** |
| M2 | (i) SENDER | 7.432 | 41 | **0** | **0** |
| M2 | (ii) DENSITY | 3.178 | 52 | **0** | **0** |

**Zero control calls on both yardsticks, for every question, under both architectures.** lambda is
still above 1 for SENDER and DENSITY -- the OR controls sit slightly off-centre, exactly as H2
predicts, since they are not a null set -- but none reach significance, so FDR-level inference is
conservative and clean.

Note M1n has no gene x density interaction by construction, so `dmu/drho` is identical for every
gene and `d_dens` is structurally zero. **Question (ii) requires M2.** A first pass reported
lambda = 39729 for M1n's d_dens; that was floating-point noise divided by floating-point noise, and
the test is now skipped automatically for architectures where the term is structurally absent.

### Cross-validation: two unrelated estimators agree

| question | top genes |
|---|---|
| (iii) SELF | RRM1, CFL1, KCTD10, RPA1, CAPZB, RBX1 |
| (i) SENDER | **DNM2, RBX1, ITGAV, CUL3, KCTD10, TLN1** |
| (ii) DENSITY | RPA1, RRM1, RBX1, SF3B3, KCTD10, MCM10 |

The SENDER list is **identical between M1n and M2**, and it is the same set the completely
independent *linear* estimator ranked highest in the earlier mirror analysis (|S|: DNM2 67.3,
ITGAV 52.6, KCTD10 45.5, CUL3 43.4, TLN1 35.2, RBX1 34.9). Two unrelated estimators, convergent
answers -- adhesion/cytoskeleton (DNM2, ITGAV, TLN1) plus cullin-RING (RBX1, CUL3, KCTD10).

(ii) picks out replication genes (RPA1, RRM1, MCM10), which is the expected direction: proliferation
phenotypes should depend on local density through contact inhibition.

## Superseded first-pass calibration (kept for the record)

Calibrated against 20 retrained whole-clone label permutations:

| question | lambda_OR | calls | OR calls (of 28) |
|---|---|---|---|
| (iii) SELF | **129.3** | 4699 | **28** |
| (i) SENDER | 2.02 | 655 | 5 |
| (ii) DENSITY | 3.66 | 1424 | 8 |

Target is lambda ~ 1 with ~0 control calls. 4,699/5,021 genes called says the inflation is not
specific to the control set.

Two hypotheses, distinguished by `vn_cond_calib.py` (written, not yet run):

- **H1 -- the permutation null collapses.** Under permuted labels there is no learnable gene
  signal, so weight decay and the optimiser shrink embeddings toward zero; the null concentrates
  near 0 instead of preserving magnitude and randomising direction, inflating z for every gene.
- **H2 -- the OR controls are heterogeneous.** 28 loci, different chromatin, different cutting
  efficiency; if they carry reproducible gene-specific structure they are not a null set.

Design that separates them: two nulls x two control sets. The **fold** null (fold-to-fold variation
of the contrast across the 8 held-out plates) cannot collapse and tests the right question -- is the
effect reproducible across independent plates -- and is the same logic as the project's split-half
whitening. The **NTC pseudo-gene** control set (63 pseudo-genes from the NTC guides, NTC-referenced)
is homogeneous by construction, so it is sensitive to H1 alone.

    inflated on BOTH control sets -> H1, the null is at fault
    inflated on OR only           -> H2, trim the OR set

OR remains the *reference* for the contrasts either way: NTC guides do not cut, so they cannot
subtract the DSB response, which is why `nontargeting` is the most extreme winner-pole gene of
5,050 in this dataset.

Caveat to carry: Funk has only **28** OR controls, so lambda has a wide CI (the same encoder gave
lambda 4.235 on Funk vs 1.771 on PERISCOPE, which has 382). PERISCOPE is where the heterogeneity
question is actually powered.

Provisional top genes by the permutation z, pending recalibration -- SENDER: RBX1, DNM2, ITGAV,
KCTD10, CUL3 (cullin-RING plus adhesion/cytoskeleton); SELF: RRM1, DONSON, RPA1 (replication).

## Files

`vn_cond_cache.py` (per-cell cache, mknn4, `prep` only -- no `partial1`, 192 targets, raw density
from `{B14}` Z) - `vn_cond_models.py` (M0/M0n/M1/M1n/M2/M3) - `vn_cond_train.py` (single fit) -
`vn_cond_sweep.py` (load-once sweep; per-fit wall time was dominated by reloading 14 GB to train
for 25 s) - `vn_cond_contrasts.py` (first-pass testing) - `vn_cond_calib.py` (the 2x2) -
`run_resume.sh` (ordered resume).

Artefacts: `cond_cache_mknn4/` (14 GB), `cond_out/` (128 CPU fits), `cond_out_gpu/` (344 GPU fits),
`precheck_xj.npz`, `precheck_xjdirect.npz`, `precheck_triad.npz`.
