# DNM2 follow-up: is the neighbour effect independent of the sender's own phenotype?

Date 2026-10-09. Status: proposal, nothing run. DNM2 is chosen because it is the only residual hit that was
adequately powered to fail replication (B5 in XVAL_LOG.md), and the one with the strongest first-screen signal
(residual z 11.0; neighbour-energy rank 1 of 5,050).

## Question and rival explanations
Does DNM2 loss change the phenotype of the WT cells touching it, beyond what its own phenotype would predict?
Rivals, all of which predict "neighbour effect proportional to sender severity" (so titration alone cannot separate them):
1. Shadow: a sicker cell simply perturbs neighbours more (H3).
2. Segmentation bleed / mislabelled neighbours.
3. Shared microenvironment (clone patches, local density).
4. Real contact-mediated effect (H2a), or real secreted factor (H2b; cf. FBXW7/AKAP8, Cell Death Discov 2023).

## Design (HeLa, same line as the screens)
- **Titratable DNM2 loss.** dTAG or AID degron knock-in on DNM2 (or doxycycline CRISPRi), so severity is a dial and not a lethal knockout. Measure DNM2 per cell by immunofluorescence.
- **Sender mixture.** Degron cells carry H2B-mCherry; WT receivers carry H2B-GFP. Plate sender fractions 5, 20, 50% at fixed total density, 4 degradation doses plus vehicle. Fix and image with the same stains as the screen (DAPI, gH2AX, actin, tubulin), nuclei-only features for receivers to avoid boundary bleed.
- **Contact versus secreted.** Three arms at matched density: (a) mixed culture; (b) senders and receivers on the same dish but micropatterned apart (gap 200 um, both sides imaged); (c) receivers on conditioned medium from senders. A contact effect exists in (a) and falls with distance in (b); a secreted effect appears in (b) and (c) without distance dependence.
- **Controls.** NTC and OR-cut senders (the screen's reference), a second endocytosis hit (dynamin inhibitor Dyngo-4a, not dynasore, which has off-target effects), FBXW7 loss as a positive literature control for secreted damage, and a sender-free dish to fix the receiver baseline per field.
- **Clone control.** Seed senders as single-cell suspension at high dilution plus a pre-mixed arm so clone patches and random mixing can be compared; exclude same-label edges when scoring receivers, as in the screen analysis.

## Estimand and decision rules (pre-registered)
Receiver response R(dose, contact degree) in WT cells, referenced to the OR-cut sender arm, receivers only, scored on the screen's autonomous-axis features and on the residual axis.
- **Shadow (H3) supported** if R tracks sender severity with the same slope for every dose and does not exceed OR-cut senders at matched severity of sender nuclear area.
- **Independent contact effect** if R at matched sender severity is larger than for DNM2-unrelated senders of the same severity, in (a), and decays with distance in (b).
- **Secreted** if R is present in (c) and in (b) beyond 100 um.
- **Null** if R is within the OR-cut interval in all arms. A null here ends the DNM2 neighbour story, and the paper stands on the controls.

## Power
Needs a pilot: the first-screen DNM2 neighbour effect is a vector in a 40-PC space, not a single number. Plan: 2 plates of 20% senders at full dose, ~200 fields, to estimate the per-receiver effect size and between-well variance, then size the 4 x 3 x 3 design. Receivers per field ~300 at screen density, so the unit of replication is the well (n >= 6 wells per cell of the design), not the cell.

## Cost and time (rough)
Degron line construction and validation 6-8 weeks; imaging run 2 weeks; analysis reuses vn_cond_* code. Cheaper fallback with no cell-line work: siRNA titration of DNM2 in a H2B-labelled mixture (arm (a) only), which answers shadow versus not but not contact versus secreted.

## What would change this plan
If the pilot shows no receiver effect at full dose in arm (a), stop. If a second screen with more cells per gene (>= 5,000 per perturbation) becomes available, rerun the residual test on it first: it costs nothing.
