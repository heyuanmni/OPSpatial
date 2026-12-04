# Per-perturbation comparison: neighbour profile vs autonomous profile

Figures: `docs/figures/svg/mirror_per_gene.svg` (10 genes, 58 channel-labelled features each),
`docs/figures/svg/mirror_summary.svg` (all gated genes + module breakdown + reproducibility).

## What varies

Pooled over all genes the neighbour profile is a concordant, ~0.13-amplitude copy of the autonomous
one. That average hides reproducible gene-to-gene structure.

| module | n (gated) | median cos(S, A) |
|---|---|---|
| actin/Arp2/3 (incl. DNM2, TLN1, ITGAV) | 7 | +0.88 |
| 40S/60S ribosome | 57 | +0.85 |
| RNA Pol II | 9 | +0.83 |
| cullin-RING | — | +0.55 |
| **proteasome** | 31 | **+0.37** |
| **spliceosome/snRNP** | 21 | **+0.19** |

Individual genes span the same range at high neighbour magnitude:

| gene | \|S\| | cos (half 0 / half 1) | slope |
|---|---|---|---|
| ITGAV | 49.9 | +0.80 / +0.84 | +0.96 |
| EIF3B | 29.9 | +0.82 / +0.79 | +1.04 |
| DNM2 | 67.8 | +0.76 / +0.72 | **+1.68** |
| RBX1 | 35.6 | +0.37 / +0.31 | +0.47 |
| PSMA6 | 31.3 | +0.29 / +0.23 | +0.40 |
| **PSMD12** | **60.2** | **+0.04 / +0.17** | +0.11 |

## Reproducibility (read this before reading any single gene)

Per-gene concordance is **noise across all 5,021 genes** (split-half r = +0.05) and **reproducible
among genes with a real neighbour effect** (r = +0.47 over the 554 gated calls, r = +0.67 over the
top 100 by |S|). SE on one gene's cosine is ~0.10. So the cosine may be read gene by gene only
within the gated set.

Nothing is reliably NEGATIVE. SNRPD1, the most extreme, is -0.09 +/- 0.10 on the full 202-feature
set -- consistent with zero. This matches the earlier sign analysis, where reliably flipped genes
numbered 17/1256 against a chance rate of 1.4%.

## Why the DISCORDANT genes are the trustworthy ones

Contamination is asymmetric here, and that asymmetry is what makes this comparison useful:

- Optical bleed and barcode misassignment both inject a scaled copy of the sender's **own** profile
  into the neighbour measurement. They can therefore only **raise** cos(S, A).
- So a strong neighbour effect at cos ~ 0 is something contamination **cannot** manufacture.

PSMD12 (top-10 neighbour magnitude, cos +0.11) and the spliceosome/proteasome genes generally are
the cleanest available evidence of a genuine non-autonomous response. In the per-gene panels their
phalloidin and tubulin features sit well above the fitted line at A ~ 0 -- a neighbour response in
actin and microtubule channels that the sender's own profile does not show -- while shape features
go the other way.

Conversely the mirror-like genes (ITGAV, EIF3B, TLN1, ribosome) are where contamination and a
genuine concordant response are least separable, and where the ceiling argument
(`VNEXT_CLONE_EXCLUSION.md` sibling analysis: eps <= 0.0127-0.0203 against a median mirror of
0.133) is doing the work.

Artefacts: `/mnt/SPATIAL/vnext/mirror_per_gene.{npz,json}`.

## Control: is low concordance just a weak autonomous profile?

cos(S, A) is attenuated when A's own direction is poorly estimated, so low-|A| genes would show
low cos for purely statistical reasons. Tested and rejected.

Median cos by autonomous-magnitude decile, gated genes:

| decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| med \|A\| | 8.0 | 10.9 | 13.8 | 16.5 | 20.0 | 24.5 | 29.1 | 35.4 | 44.5 | 67.2 |
| med cos | +0.36 | +0.37 | +0.41 | +0.37 | +0.41 | +0.44 | +0.46 | +0.46 | +0.45 | +0.43 |

An 8x range in |A| moves cos by 0.07. r(cos, |A|) = +0.081 among gated genes; |A| and |S| together
explain 5.0% of the variance in cos.

The discordant genes have among the STRONGEST autonomous profiles: PSMD12 |A| at the 87th
percentile, PSMA6 at the 98th (cos +0.26). At module level proteasome has the highest median |A|
(44.7) of any module and the second-lowest cos (+0.21), versus ribosome |A| 39.7 / cos +0.48 --
the reverse of what attenuation predicts. Residualising cos on |A| and |S| leaves the module
ordering intact: actin +0.25, ribosome +0.05, RNA Pol II +0.05, proteasome -0.21, spliceosome -0.29.

Caveat, flagged not reported: among the top 100 by |S|, r(cos, |A|) = -0.411. That is a collider
artifact -- |S| ~ cos*|A| + orthogonal, so conditioning on high |S| mechanically induces a negative
|A|-cos relation. Nothing should be read into it.

## Control: the estimator's residual never removes the recipient's own autonomous effect

The per-cell residual is `partial1(prep(M, tile), band-0 degree, tile)`. It is tile-centred,
standardised and degree-partialled, but the recipient's OWN perturbation effect `A[g_i]` is never
subtracted. So for donor gene g the estimator computes

    S_current[g] = S_corrected[g] + C[g],   C[g] = mean_{i in recipients(g)} A[g_i]

`C[g]` is assumed ~0 by randomisation of guide assignment. Measured on the estimator's own graph
and aggregation (`vn_composition_term.py`):

| | median magnitude | vs \|S\| |
|---|---|---|
| \|C[g]\| | 1.81 | 0.13 |

and it points AWAY from A, so it was suppressing the reported concordance rather than creating it:

| | median cos(C, A), gated |
|---|---|
| composition term | **-0.272** |

Correcting changes nothing. Concordance +0.532 -> +0.537; module ordering intact (ribosome
+0.59 -> +0.60, actin +0.76 -> +0.77, proteasome +0.25 -> +0.23, spliceosome +0.15 -> +0.14);
PSMD12 +0.10 -> +0.09.

Retrieval is likewise unmoved (`vn_comp_map.py`):

| block | best whitened | A+S vs A | S_perp |
|---|---|---|---|
| S as reported | 0.0539 | -2.1% | 0.0049 |
| S - C corrected | 0.0542 | -2.0% | 0.0050 |
| **C alone** | **0.0045** | -6.1% | 0.0046 |

C alone sits at the gene-shuffled noise floor (0.0043): despite being systematically anti-aligned
with A, it encodes no gene-level functional information. The anti-alignment is a GLOBAL
compositional constraint of tile-centring -- the tile mean is pinned at zero, so if gene g's cells
sit high on an axis the rest of that tile sits low, and g's neighbours are drawn from the rest.
Strongest where the autonomous effect is strongest (ITGAV -0.67, TLN1 -0.64, ribosome -0.49) and
~0 where it is weak (PSMD12 +0.13, RBX1 -0.05). This is very likely the same mechanism behind the
uniform -0.26 offset in the SpatialProp RECEIVED arm.

**Status: the omission is real, quantified, and immaterial. The central negative result survives.**

## Control: should the autonomous profile be degree-partialled at all?

`fullfeat['auto']` is the mean of `partial1(prep(M, tile), band-0 degree, tile)` -- tile-centred
AND degree-partialled, i.e. the geometry-CONDITIONED phenotype. Degree-partialling is correct for
the neighbour estimator (contact degree confounds exposure) and questionable for a gene's own
phenotype, where degree is plausibly a MEDIATOR: the perturbation changes packing, packing changes
morphology. `vn_auto_total.py` recomputes the gene-level profile with the degree step omitted
(`A_total`) through an otherwise identical path.

Reproduction check: recomputed `A_cond` vs `fullfeat['auto']`, r = +1.000000.
`A_total` vs `A_cond`: r = +0.967 raw, +0.990 z-scored.

| quantity | A_cond | A_total |
|---|---|---|
| median cos, gated | +0.413 | +0.402 |
| median cos, top 100 \|S\| | +0.517 | +0.516 |
| % cos > 0 (gated) | 97.5 | 97.3 |
| split-half r of cos, gated | +0.470 | +0.460 |
| split-half r of cos, top 100 | +0.665 | +0.669 |
| per-feature concordance, SIZE | +0.476 | +0.459 |

Module ordering fully preserved (actin +0.708->+0.703, ribosome +0.481->+0.456, Pol II
+0.441->+0.443, proteasome +0.214->+0.197, spliceosome +0.112->+0.107). Per-gene unchanged
(PSMD12 +0.107->+0.111, ITGAV +0.821->+0.823).

Retrieval, with the autonomous bar itself recomputed on `A_total`:

| | A_cond | A_total |
|---|---|---|
| autonomous, best PC | 0.1649 | **0.1661** (+0.7%) |
| A + S | 0.1614 (-2.1%) | 0.1625 (-2.2%) |
| A + (S - C) | 0.1616 (-2.0%) | 0.1628 (-2.0%) |
| S_perp | 0.0049 | 0.0048 |

The total phenotype retrieves 0.7% better than the conditioned one, so the mediator concern is
directionally right -- degree-partialling does remove a little real autonomous signal -- but the
magnitude is negligible and no conclusion depends on the choice. Note the effect is far smaller at
gene level than at cell level (where partialling removes 11% median / 22% max of SIZE-feature
variance), because `partial1` acts within tile on individual cells and that variation averages out
when thousands of cells are pooled into a gene profile.

**Status: sensitivity documented, not a change. The central negative result (A+S ~= A, -2%) is
robust to both the missing own-effect removal and the geometry conditioning.**
