# Step 19 — a clonality-aware spatial encoder for optical pooled screens

*Code `/home/unix/hni/SPATIAL/s19/` (Funk) and `/home/unix/hni/PERISCOPE/p19_*.py` (PERISCOPE).
Artefacts `/mnt/SPATIAL/step19/` and `/mnt/PERISCOPE/step19rich/`. CPU only; no GPU used.*

**What it is.** Takes a cell × feature table and a cell coordinate table, returns one spatial feature
vector per perturbation, with every component z-scored against a clonality-aware permutation null so
the encoding is natively testable.

**The two asks.**
1. Do the spatial features improve functional clustering of perturbed genes?
2. Are they robust for statistical analysis of what spatial pattern a perturbation produces?

---

## 1. The encoder

204 components per perturbation, in a 40-PC phenotype space:

| block | dims | what it measures |
|---|---|---|
| **A** neighbour mean × 3 distance bands | 120 | the neighbour effect *and its range* |
| **B** neighbour SD at contact | 40 | heterogeneity — does the gene make its neighbourhood *more variable*, not merely shifted |
| **C** density-moderation slope | 40 | how the gene's own cells' phenotype depends on local context |
| **D** self-organisation | 4 | spacing, degree, percent-touching, log patch size |

Bands are specified in **microns**, not pixels — 0–15.94 / 15.94–23.90 / 23.90–31.87 µm — so the
same configuration transfers across datasets with different pixel sizes.

### 1.1 Clonality: cluster-robust, not cluster-collapsed

The estimator uses **every** non-same-guide pair. No deduplication, no merged measurements, local
dose preserved as data. The patch label is used **only** to decide what gets swapped in the
permutation null (whole clusters, never cells).

This corrects an earlier design. Step 18's pair layer deduplicated to the closest cell per
(ego, alter patch), which solves non-independence inside the *estimator* but throws cells away: an
ego touched by three cells of genotype X kept one. In Funk that was nearly a no-op — local dose ≥ 2
occurs on 0.0149 % of exposed cells — but in PERISCOPE ~46 % of contact edges are clonal, so it
would have discarded a large fraction of real exposure. Keeping every pair raised the Funk pair
count from 89.4 M to **138.1 M**.

Two things are deliberately kept separate, because conflating them is what would force a second
pipeline for non-dividing cells:

| | purpose | post-mitotic behaviour |
|---|---|---|
| **patch merging** | sibling cells are one observation, not N | collapses to identity (every cell its own unit) |
| **same-guide neighbour exclusion** | stops the ego's own perturbation leaking in via a neighbour sharing it | **always on** — nothing to do with division |

Clonality is therefore *measured*, not assumed, and the same code path handles both regimes: with no
outgrowth, connected components of same-guide cells within contact range are singletons, patch
permutation degrades to cell permutation, and the effective sample size rises to ~n cells.

*(Not yet validated on real post-mitotic data — no such OPS dataset was available. The `fold ≈ 1`
branch has only been reasoned about, not exercised.)*

### 1.2 The null is the reference

There is **no explicit reference subtraction**. Permuting patch → gene labels within block contrasts
each gene against a random draw of patches from its own blocks — i.e. against the *average patch*,
which carries a cutting guide and a real knockout. The implicit baseline is a **cutting population**.

It follows that `nontargeting` **should** read as significant (|z| ≈ 9 in block A): NTC guides do not
cut, so they genuinely differ from that baseline. It is a **positive control**, not baseline drift.
An earlier version subtracted the NTC row; that forced NTC to zero by construction, discarding real
signal and re-imposing a non-cutting baseline on a cutting screen. Reverted.

The correct yardstick is the **olfactory-receptor cutting controls**, which cut but hit nothing
expressed — they *are* the baseline, so genomic-control λ should sit at 1.0 for them.

---

## 2. Ask 2 — statistical robustness. Answered, and it is the stronger result.

Calibration against the OR cutting controls, Funk, 100 permutations:

| block | λ real | **λ OR control** | calls | genes | **OR calls** |
|---|---|---|---|---|---|
| A_bands | 1.203 | **1.043** | 754 | 199 | **0** |
| B_hetero | 1.018 | **0.877** | 258 | 66 | **0** |
| C_moderation | 1.388 | **1.105** | 1,438 | 266 | **0** |
| D_selforg | 8.018 | 4.235 | 2,890 | 2,048 | 13 |

Bonferroni over 5,021 genes × 204 components = 1,024,284 tests, |z| > 5.4556. Three of four blocks
calibrate at λ ≈ 1 with **zero control calls**. A user can state "gene X shows spatial pattern Y at
z = …" with a control-validated error rate rather than an assumed one.
Output: `spatial_calls.csv`, 5,340 gene × component calls over 2,105 genes.

### 2.1 Block D has no valid negative control here, and that is diagnosable

λ_OR = 4.24 for block D survived a fix that should have helped (patch-weighting the estimator to
match the permutation unit; it moved λ_OR only 4.14 → 4.24). The reason is not miscalibration:

**This library is 5,072 fitness-conferring genes.** The average patch therefore carries a growth
defect, while OR controls cut but hit nothing expressed and grow normally. Block D measures
spacing, degree, percent-touching and patch size — all proliferation-sensitive. So OR genes differ
from the baseline there for a *real* reason, exactly as NTC does in block A.

This was a prediction, and both genome-wide screens tested it: most of their genes are
non-essential, so the gap should shrink. **λ_OR fell from 4.235 to 1.771 (PERISCOPE HeLa) and
1.665 (A549).** See §5.1.

---

## 3. Ask 1 — functional clustering. A small yes ON FUNK, which does not transfer.

Prior, stated before the numbers: Step 16 tested three spatial representations this way and each
retrieved at the permutation floor; its best co-embedding gained +0.0021 mAP and failed Holm.

> **Read §5.2 before using any number in this section.** Everything below is Funk. The same encoder
> and the same nine priors give a *significantly negative* delta on PERISCOPE, on 7 of 9. The gain
> is contingent on cells-per-guide, not a property of the encoder, and must not be shipped as a
> default.

### 3.1 Retrieval, nine ground truths

| ground truth | CP mAP | CP + spatial | Δ | p_holm |
|---|---|---|---|---|
| CORUM filtered | 0.1432 | 0.1448 | +0.0016 | 0.050 — marginal |
| CORUM all | 0.1063 | 0.1106 | +0.0043 | **0.0000** |
| STRING ≥700 | 0.0603 | 0.0626 | +0.0023 | **0.0000** |
| STRING ≥900 | 0.0749 | 0.0781 | +0.0032 | **0.0000** |
| STRING ≥950 | 0.0869 | 0.0906 | +0.0037 | **0.0000** |
| **STRING experimental** | 0.0923 | **0.0956** | **+0.0033** | **0.0000** |
| STRING database | 0.0869 | 0.0889 | +0.0020 | **0.0000** |
| **STRING coexpression** | 0.0948 | **0.1001** | **+0.0053** | **0.0006** |
| STRING textmining | 0.0627 | 0.0639 | +0.0012 | 0.0028 |

Significant on 8 of 9. Three features of the pattern argue it is signal rather than noise:

- **The experimental channel passes.** Database and text-mining edges partly derive from the same
  literature that defines CORUM complexes, so agreement there is partly circular. Experimental
  evidence is the independent test, and it holds.
- **Gain is largest on co-expression (+0.0053), smallest on text-mining (+0.0012).** Co-expression
  reflects genes responding together to cellular state — what a neighbourhood-context measure should
  capture. Text-mining reflects what has been written about genes, which it should not.
- **STRING confidence tracks the gain monotonically**: ≥700 → ≥900 → ≥950 gives +0.0023 → +0.0032 →
  +0.0037.

AUC agrees independently (+0.002 to +0.006 on all nine), with the permutation floor at 0.488–0.503.

### 3.2 Clustering agreement — the larger effect

Agglomerative clustering vs CORUM complexes, **complete** linkage (average linkage is unstable:
CP's ARI swings 0.057 → 0.221 across K, sd 0.061, vs 0.017 for complete):

| arm | K=151 | 226 | 302 | 453 | 604 | mean |
|---|---|---|---|---|---|---|
| CP only | 0.173 | 0.196 | 0.209 | 0.220 | 0.217 | 0.2029 |
| spatial only | 0.178 | 0.194 | 0.179 | 0.180 | 0.176 | 0.1815 |
| **CP + spatial w=0.20** | **0.198** | **0.222** | **0.236** | **0.262** | **0.238** | **0.2309** |
| permuted | −0.001 | −0.001 | −0.001 | −0.001 | −0.001 | −0.0009 |

Co-embedding beats CP **at every K**, +13.8 % relative. Spatial alone does *not* beat CP — an
earlier single-K average-linkage run suggested it did, and that was noise.

### 3.3 The mechanism: better measurement of CP's axes, not new axes

Cross-fitted residualisation of each block on the CP profile, then re-retrieve:

| block | raw mAP | after removing CP | floor | R² explained by CP |
|---|---|---|---|---|
| A_bands | 0.0495 | 0.0048 | 0.0041 | 0.091 |
| B_hetero | 0.0107 | 0.0041 | 0.0041 | −0.020 |
| C_moderation | 0.0665 | 0.0073 | 0.0041 | 0.308 |
| D_selforg | 0.0199 | 0.0044 | 0.0041 | 0.401 |
| **all spatial** | **0.0709** | **0.0067** | **0.0041** | 0.193 |

CP explains only 9–40 % of the spatial *variance*, yet removing that fraction destroys essentially
all of the retrieval signal. **The encoding contains no functional axes CP does not already have.**
The co-embedding gain is the same axes measured better — blending a correlated-but-not-identical
view acts as mild denoising.

Practical guidance: co-embed at w ≈ 0.1–0.2 for a modest gain; do not expect the spatial block to
recover functional relationships CP misses.

---

## 4. PERISCOPE — dataset characterisation

Extracted 32,649,305 cells over 18 plates from the Cell Painting Gallery, two cell lines. Pixel size
calibrated to **0.3351 ± 0.0156 µm/px** from nearest-neighbour spacing among barcode-mapped cells
(corroborated two ways: within one SD of 0.325, the standard for 20× on a 6.5 µm sCMOS; and the
mapped/full-segmentation 1-NN ratio of 1.241 implies barcode completeness p̂ = 0.649, beside Funk's
measured 0.574).

**Clonality is worse there, and structured differently:** 45.9 % of contact edges same-guide against
a within-site null of 0.06 % — a 765× enrichment, vs Funk's 27.9 % at 54×. But patches are *smaller*
(mean 1.38, 71.7 % singletons, 50 % of cells in a patch of ≥2) against Funk's mean 3.3 and 84 %.
Many small tight clones rather than fewer large ones, as expected from ~83,500 guides at ~245 cells
each vs Funk's ~20,400 at ~1,500.

## 5. Transfer result — ask 2 transfers, ask 1 does NOT

Three screens, two cell lines, two imaging panels (Funk 4-channel; PERISCOPE 5-channel Cell
Painting), two pixel sizes. **Zero parameter changes** between datasets: radii are specified in
microns and converted per dataset, and only the phenotype PCA is re-fit.

### 5.1 Ask 2 (statistical robustness) — holds everywhere

Genomic-control λ against the olfactory-receptor cutting controls, target 1.0:

| dataset | genes | OR controls | λ_A | λ_B | λ_C | λ_D |
|---|---|---|---|---|---|---|
| Funk HeLa | 5,021 | 28 | 1.043 | 0.877 | 1.105 | 4.235 |
| PERISCOPE HeLa | 20,027 | 382 | 1.127 | 1.071 | 1.027 | 1.771 |
| PERISCOPE A549 | 19,809 | 382 | 1.134 | 1.035 | 1.087 | 1.665 |

Genes called at Bonferroni, with OR control calls as the yardstick:

| dataset | A | B | C | OR calls (A/B/C) |
|---|---|---|---|---|
| Funk HeLa | 199 | 66 | 266 | 0 / 0 / 0 |
| PERISCOPE HeLa | 24 | 87 | 59 | 0 / 0 / 0 |
| PERISCOPE A549 | 17 | 178 | 32 | 2 / 7 / 2 |

Funk finds more despite a quarter the genes — ~1,500 cells per guide against PERISCOPE's ~245.
**A549 is the only arm with control calls** (2/7/2); its B block in particular carries a non-trivial
FDP. Both HeLa arms are clean.

**Block D's fitness confound, predicted from Funk, confirmed twice.** The claim was that λ_D = 4.24
is real biology rather than miscalibration: a 5,072-*essential*-gene library makes the average patch
growth-defective while OR controls grow normally, and block D measures proliferation-sensitive
quantities. Both genome-wide screens, where most genes are non-essential, give **1.771 and 1.665**.

### 5.2 Ask 1 (functional clustering) — reverses sign on PERISCOPE

Same encoder, same nine priors, mAP delta of CP+spatial against CP-only:

| ground truth | Funk Δ | Funk p | PERISCOPE Δ | PERISCOPE p |
|---|---|---|---|---|
| CORUM filtered | +0.0016 | 0.050 | −0.0031 | 0.083 |
| CORUM all | +0.0043 | **✓** | **−0.0048** | **✓** |
| STRING ≥700 | +0.0023 | **✓** | **−0.0027** | **✓** |
| STRING ≥900 | +0.0032 | **✓** | **−0.0038** | **✓** |
| STRING ≥950 | +0.0037 | **✓** | **−0.0046** | **✓** |
| STRING experimental | +0.0033 | **✓** | **−0.0054** | **✓** |
| STRING database | +0.0020 | **✓** | **−0.0036** | **✓** |
| STRING coexpression | +0.0053 | **✓** | −0.0015 | ns |
| STRING textmining | +0.0012 | **✓** | **−0.0040** | **✓** |

On Funk co-embedding helps on 8 of 9. **On PERISCOPE it significantly HURTS on 7 of 9**, including
the experimental channel — the one prior independent of the literature that defines complexes.

**Why, and it is measurable rather than speculative.** PERISCOPE's CP baseline is 0.0336 against
Funk's 0.1063 on the same prior: a 3× weaker cell-autonomous signal, from ~245 cells per guide
versus ~1,500. Spatial-only sits at 2–5× the permutation floor there against Funk's 16×. When the
spatial block carries that little signal, blending it adds variance and nothing else, so the delta
flips sign. Consistent with this, the sole non-significant arm (co-expression) is also the arm with
the most spatial signal on *both* datasets.

### 5.3 What to ship

- **Ask 2 is the deliverable.** Per-gene spatial phenotype testing calibrates across three screens,
  two cell lines and two panels with no retuning, and yields control-validated calls.
- **Ask 1 must not be shipped as a default.** The co-embedding gain is real on Funk and harmful on
  PERISCOPE; it is contingent on cells-per-guide, not a property of the encoder. Any use of it needs
  the permutation floor and the CP baseline checked on the dataset at hand first.
