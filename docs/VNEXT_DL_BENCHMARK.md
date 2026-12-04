# vNext — learned readouts vs the PC readout

**Question.** The vNext spatial signature is a mean over contact edges of each recipient cell's
202-feature residual, then PC-denoised. Can a learned per-cell readout, trained only on primary
CellProfiler features (never raw images), beat that on gene-level retrieval?

**Success criterion.** Spatial-only mAP (CORUM_filtered) above the best *PC-denoised linear*
readout, with the permuted-label control at the floor. Beating the untruncated 202-feature
signature is not sufficient.

## The bar

PC truncation alone is worth +16%, so the honest benchmark is not the published number.

| readout | dim | spatial mAP |
|---|---|---|
| raw202, no truncation (published) | 202 | 0.0338 |
| spatial signature on its own top-20 PCs | 20 | 0.0372 |
| **spatial signature on its own top-40 PCs** | **40** | **0.0393** |
| spatial signature on its own top-80 PCs | 80 | 0.0384 |

## What was fixed before any arm was believed

1. **Curated labels leaked the metric.** The first design supervised on five hand-written gene
   regexes. Three (proteasome, ribosome, spliceosome) *are* CORUM complexes, i.e. the answer key
   for the metric being reported; `actin` was drawn from this screen's own hits. Replaced entirely
   with supervision derived from the screen's design — predict the 20-PC autonomous profile of the
   donor a cell is touching — which requires only cell features, perturbation identity and a
   contact graph, and so ports to any pooled screen.
2. **Unaligned cross-fitted bases.** Fold models are independently initialised, so their hidden
   layers occupy mutually unaligned spaces; averaging them per gene mixes incomparable bases. The
   shipped readout is the model's *prediction* in a fixed basis, not a hidden layer.
3. **Biased permuted control.** Rows were selected on the real labels, so only ~8% of permuted
   positives survived (12x fewer). Selection is now on the union of real and permuted positives.
4. **Biased evaluation metric.** Mean row-cosine rewards predicting the global mean profile
   direction, which is free because genes are not isotropic in profile space. It showed +0.11
   "signal" for an arm that has none. Flat Pearson is reported instead.
5. **LayerNorm in the autoencoder** stripped each cell's scale and made it reconstruct 1.66x
   *worse* than PCA. A linear autoencoder now lands at ratio 1.002 to PCA, confirming the
   optimiser was never the problem.
6. **Aggregation-aware loss operating below its own noise floor.** With 16 cells per half the
   InfoNCE term sat at ln(256)=5.545, exactly chance, contributing no gradient. Halves are now
   drawn from plate *groups* (~365 recipients each) and scored by a reliability ratio.

## Results

### Supervised per-cell readout — negative

Gene-disjoint 5-fold; every gene scored by a model that never trained on it.

| arm | flat Pearson (held-out genes) | permuted control |
|---|---|---|
| donor (per-cell regression) | +0.0348 | +0.0364 |
| agg (+ InfoNCE) | +0.0298 | +0.0364 |

Both arms land *below* their permuted null. Knowing the true donor gene adds nothing to predicting
a neighbour's state from one cell.

### Non-linear readout, hand-built — negative

Second-order terms in the fixed 20-PC basis. A mean over squares is a neighbour *variance*
response; a mean over cross-products is a *covariance* response. Both are invisible to the linear
estimator, so this is a direct test of whether they exist.

| block | dim | mAP | vs linear control |
|---|---|---|---|
| lin20 (control) | 20 | 0.0357 | — |
| squares only | 20 | 0.0109 | −69.5% |
| cross-products only | 28 | 0.0110 | −69.2% |
| absolute values only | 20 | 0.0129 | −63.9% |
| lin + squares | 40 | 0.0343 | −4.0% |
| all 88 | 88 | 0.0296 | −17.2% |

**The neighbour effect is a pure mean shift.** There is no change in the spread or shape of the
recipient distribution to detect. This bounds every per-cell non-linear encoder by the same
argument, and explains why the supervised arms fail.

### Unsupervised non-linear basis — better compression

| basis | dim | reconstruction MSE | ratio to PCA |
|---|---|---|---|
| PCA-80 | 80 | 0.00991 | 1.000 |
| linear autoencoder (sanity check) | 80 | 0.00993 | 1.002 |
| non-linear autoencoder | 80 | 0.00632 | **0.637** |

36% better reconstruction at equal dimension. Whether that converts into gene-level retrieval is
measured separately.

### Noise-whitened linear readout — this is what works

PC truncation ranks directions by total variance of the gene signature. Retrieval does not care
about variance: a direction helps only if genes differ along it by more than the estimator's own
error. Those rankings differ whenever the noise is anisotropic, and here it strongly is, because
features differ by orders of magnitude in how many effective edges support them.

Splitting the estimator by plate group (LaC024A–D vs the rest) makes both terms measurable. The
halves are independent, so with `M = (S0+S1)/2`:

    W = cov(S0 - S1) / 2        pure estimator noise
    B = cov(M) - W / 2          gene-to-gene signal, noise floor removed

and the best possible linear readout is the leading generalized eigenvectors of (B, W).

| rank | PCA (vNext PC readout) | noise-whitened | delta |
|---|---|---|---|
| 5 | 0.0193 | 0.0351 | +0.0159 |
| 10 | 0.0263 | 0.0531 | +0.0268 |
| 20 | 0.0375 | **0.0539** | +0.0164 |
| 40 | **0.0397** | 0.0531 | +0.0134 |
| 80 | 0.0383 | 0.0461 | +0.0078 |

**Best PCA 0.0397 → best whitened 0.0539, +35.8%.** On the canonical `fullfeat` signature rather
than `(S0+S1)/2`: 0.0393 → 0.0542, +37.9%.

Only **33 of 202** generalized eigenvalues are positive and the top two (5.65, 2.29) dominate, so
PCA was spending most of its budget on high-variance directions that carry no reproducible
gene-to-gene signal.

**Controls.**

| check | result |
|---|---|
| projection fitted on 2,510 genes, scored on 2,511 held-out | PCA 0.0457 → whitened 0.0602, **+31.7%** |
| whitening a gene-shuffled signature (noise structure kept, identity destroyed) | 0.0043 / 0.0049 — the S⊥ noise floor, so whitening cannot manufacture structure |
| shrinkage 0.02 / 0.05 / 0.10 / 0.20 / 0.40 / 0.70 | 0.0577 / 0.0568 / 0.0539 / 0.0507 / 0.0477 / 0.0435 — monotone, beats PCA at every value |
| OR cutting controls after whitening | magnitude 2.99 vs 4.27 for real genes |

Shrinkage was fixed at 0.10 a priori; the sweep is reported, not tuned on the metric. Rank is
chosen by best-over-ranks for *both* arms, so neither is given an advantage.

### Does the learned basis add anything on top of whitening? — no

Both representations through the identical pipeline: split-half signatures, whitening, rank swept.

| representation | dim | PCA best | whitened best | #eig>0 |
|---|---|---|---|---|
| raw202 | 202 | 0.0397 | **0.0539** | 33 |
| ae80 | 80 | 0.0402 | 0.0525 | 23 |
| raw + ae | 282 | 0.0387 | 0.0570 | 41 |

On all genes the concatenation looks like +5.6%. It does not survive gene-disjoint fitting, so that
was the whitening overfitting 282 dimensions:

| representation | PCA | whitened | vs raw202 whitened |
|---|---|---|---|
| raw202 | 0.0540 | **0.0756** | — |
| ae80 | 0.0563 | 0.0713 | −5.7% |
| raw + ae | 0.0544 | 0.0751 | −0.6% (per-split −0.0003, +0.0001, −0.0013) |

Mean of 3 random gene splits. **The autoencoder adds nothing.** The gain is the noise model, not
the network. The whitening itself is +39.9% over PCA under the same gene-disjoint protocol.

### Aggregation-aware arm (agg2) — the training metric lied

This was the only learned arm whose own objective cleared its null: split-half reliability 1.696
real vs 1.021 permuted (1.66x), with halves drawn from different plate groups so a batch signature
could not satisfy it. Put through the identical whitening pipeline, its gene signature is at the
noise floor.

| readout | dim | PCA best | whitened best | #eig>0 |
|---|---|---|---|---|
| agg2 | 20 | 0.0088 | 0.0091 | 5 |
| raw202 + agg2 | 222 | — | 0.0193 | — |
| raw202 (reference) | 202 | 0.0397 | **0.0539** | 33 |

0.0091 against an S-perp noise floor of 0.0045, i.e. −83% versus the linear readout; concatenating
it *degrades* raw202 (0.0193) by adding a near-empty block to the whitening.

The lesson is worth recording: a surrogate objective can clear its own permutation null while
producing a readout with no functional information. The reliability ratio measured whether a gene's
two half-aggregates agreed — and they did, on something reproducible across plate groups but
unrelated to gene function. Reproducibility is necessary for retrieval, not sufficient, and only
the downstream metric distinguishes them.

### Robust aggregation — a small real gain

Monotone per-cell squashes in the fixed 20-PC basis, motivated by heavy-tailed CP residuals.

| transform | mAP | vs linear |
|---|---|---|
| lin20 (control) | 0.0357 | — |
| normal scores | 0.0376 | +5.3% |
| winsorised ±2 SD | 0.0380 | +6.2% |
| tanh | **0.0381** | **+6.6%** |
| all five blocks | 0.0383 | +7.0% |

Real but an order of magnitude smaller than whitening, and far below 0.0539.

### Full dataset, per-cell and joint neighbourhood — the earlier null was partly a power limit

Re-run on **30.66M cells / 22.6M different-guide contact edges** (8.3x the subsample), on both
A100s, one row per EDGE so the gene-disjoint split is exact by construction. A second arm adds a
learned aggregate over the recipient's contact neighbourhood (K=8), with every context cell
carrying the DONOR's gene masked out -- without that mask the donor's clone-mates would reveal the
label from their own autonomous phenotype, with no neighbour effect involved.

| arm | mean r | permuted | delta | folds real>perm |
|---|---|---|---|---|
| cell (per-cell) | +0.03546 | +0.02924 | **+0.00622** | 5/5 |
| joint (neighbourhood) | +0.03595 | +0.02939 | **+0.00656** | 5/5 |

**This corrects the subsample result.** At 3.7M rows both arms scored BELOW their nulls; at 22.6M
edges both clear them in every fold. A gene-specific per-cell signal does exist -- the earlier
"below the null" was a power statement, and calling it dead was too strong.

Two qualifications. The permuted arm still reaches r = 0.029, so ~82% of the apparent prediction is
non-gene-specific and only the 0.006 delta is real. And the neighbourhood arm beats the per-cell
arm by 0.0003, i.e. the K=8 masked context is nearly inert -- consistent with the quadratic result,
since a pure mean shift on the recipient leaves nothing for configuration to add.

**It does not survive aggregation.**

| readout | dim | PCA best | whitened | gene-disjoint |
|---|---|---|---|---|
| raw202 (linear) | 202 | 0.0397 | **0.0539** | **0.0708** |
| full_cell | 20 | 0.0250 | 0.0295 (-45.2%) | 0.0368 (-48.0%) |
| full_joint | 20 | 0.0263 | 0.0321 (-40.6%) | 0.0402 (-43.2%) |

Concatenating the learned block with the linear one is worse than the linear one alone:

| | gene-disjoint mAP | vs raw202 |
|---|---|---|
| raw202 | 0.0682 | — |
| raw + cell | 0.0340 | -50.1% |
| raw + joint | 0.0357 | -47.6% |
| raw + both | 0.0343 | -49.7% |

That degradation is a property of whitening worth recording: `W^(-1/2)` amplifies directions with
small measured noise, so appending a block that is low-variance but carries no gene signal gets
that block amplified into the projection. The same thing happened with agg2 (raw+agg2 = 0.0193
against raw alone at 0.0539). A near-empty block is not free.

The reason the learned arms lose is legible: the network compresses 202 features into a 20-d
prediction that is ~82% non-gene-specific, while the linear readout keeps all 202 and lets the
noise model decide what to down-weight. More data sharpened the per-cell signal without changing
which representation carries more information about gene identity.

### Training directly on mAP — the surrogate was never the problem

Every learned arm above optimised something only *hoped* to correlate with retrieval. agg2 showed
why that is dangerous: it beat its own permutation null by 1.66x and still produced a readout at
the noise floor. So the last experiment optimises the metric itself.

A readout trained on CORUM cannot be validated on CORUM, so folds are COMPLEX-DISJOINT: the 338
complexes are split 5 ways, fold k is scored only on pairs from fold-k complexes, and any gene
appearing in a fold-k complex is removed from fold k's training pairs entirely (genes belong to
several complexes, so a gene-level split alone leaks). The unsupervised arms use no labels and are
fitted once. An inner 25% split of the training complexes provides early stopping.

| readout | mAP on held-out complexes |
|---|---|
| PCA | 0.1372 |
| **noise-whitened (label-free)** | **0.1718** (+25.2% vs PCA) |
| supervised on mAP, from scratch | 0.1283 (-25.3% vs whitened) |
| supervised on mAP, initialised AT the whitened projection, early-stopped | 0.1602 (-6.7%) |

(These values sit above the genome-wide 0.0539 because they are computed on the ~250-330 genes of
each held-out complex set; they are comparable across arms, not to the genome-wide number.)

The second supervised row is the decisive one. Gradient descent **starting from the whitened
projection**, guided by the actual evaluation metric, with early stopping, moves away from it and
cannot get back -- losing in all 5 folds. The whitened projection is at or near a local optimum for
*generalisable* retrieval, and any label-driven adjustment overfits complex-specific structure that
does not transfer to held-out complexes.

So the objective was never the bottleneck. A label-free projection that knows only the estimator's
noise beats one trained on the evaluation metric itself.

## Verdict

| approach | result |
|---|---|
| supervised per-cell, 3.7M subsample | below the permuted null |
| supervised per-cell, full 22.6M edges | clears the null (+0.0062, 5/5 folds) but -48% at gene level |
| joint neighbourhood, full data | +0.0003 over per-cell; -43% at gene level |
| aggregation-aware (agg2) | training metric 1.66x its null, retrieval at the noise floor |
| higher moments (variance, covariance) | at the noise floor |
| autoencoder (better compression) | no retrieval gain, alone or combined |
| robust aggregation | +6.6% |
| trained directly on mAP (complex-disjoint) | -6.7% even when initialised at the whitened optimum |
| **noise whitening (linear, label-free)** | **+35.8% / +39.9% gene-disjoint** |

**No learned per-cell readout beat the PC readout; a linear one did, by a wide margin.** The two
findings are the same fact seen twice. The neighbour effect is a pure mean shift at the cell level,
so a per-cell non-linearity has no higher-moment structure to exploit and the optimal estimator of
a mean is the mean. What actually limited the published estimator was never the readout's
expressiveness but the anisotropy of its own noise, which is a gene-level, linear problem.

This is a negative result for the deep-learning arm and a positive one for the estimator: the
whitened readout needs no training, no labels, and no GPU, and ports to any screen that can be
split into two independent halves.
