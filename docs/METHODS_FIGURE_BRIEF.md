# Brief: POSTER method schematic — calibrated neighbour-effect estimator

**Deliverable:** one **3-panel** horizontal strip as standalone **SVG** (or matplotlib/TikZ code
emitting one). Not a raster from a generative image model — exact notation and geometry, and it
must stay editable.

**Poster constraints, these drive every other decision**
- Read at **1.5–2 m**. Final size ~**400 x 150 mm** (one poster column, landscape strip).
- Minimum type at final size: **28 pt** panel titles, **20 pt** labels, **18 pt** annotations.
  Nothing smaller. If a label needs to be smaller to fit, cut the label.
- **Max ~10 words** of text per panel, plus one equation. No paragraphs, no legends, no citations.
- Heavy strokes (1.5–2 pt), flat fills, high contrast, colour-blind-safe. No gradients, 3-D,
  shadows, or cell clip-art.
- Each panel makes **exactly one point**, stated as its title.

**Scope: procedure only.** No dataset, cell line, counts, or results. Symbolic throughout:
`i` recipient · `j` donor · `g` gene · `R_i` residual · `S_g` gene signature.

---

## Panel a — "Neighbours share genotype"

Confluent monolayer, outlines only, ~15 cells, drawn large. A **clone** of 3–4 adjacent cells in
one colour (a perturbed cell's progeny stay neighbours). Edges between touching cells in two
styles: **kept** (solid, accent) and **discarded** (struck-through, grey) for pairs sharing a guide.

One annotation: *same-guide contacts discarded.*
Take-home: the confound is spatial, and it is removed by construction.

## Panel b — "Average over admitted contacts"

One donor `j` (gene `g`), bold arrows pointing **outward** to the cells it touches — the recipients.
Contact radius `d_c` as a light circle. One equation, large:

    S_g  =  mean of R_i  over admitted edges into g

Below it, the null as a **single small pictogram**: two clone blocks swapping position intact, with
the label *clone labels permuted within matched strata*. Do not draw individual cells shuffling.

Take-home: the estimate is an edge average; the null moves whole clones.

## Panel c — "Rank by signal-to-noise, not variance"  ← the panel that must land

Largest panel. A 2-D gene scatter with a **tilted, clearly non-circular noise ellipse** overlaid,
elongated **along** the data's long axis. Two bold arrows from the centroid:
- `PC1` along the long axis — label *variance* — drawn in the muted/grey "discarded" colour
- the whitened axis, **visibly not parallel** to PC1 — label *signal-to-noise* — in the accent colour

Small equation block beside it, three lines, no prose:

    W = cov(S0 - S1)/2
    B = cov(M) - W/2
    readout = M · W^(-1/2)·eigvec( W^(-1/2) B W^(-1/2) )

with a one-line gloss: *S0, S1 = two independent batches.*
Take-home: the high-variance direction is mostly noise.

---

## Must not get wrong
1. Cells tessellate and touch — not isolated blobs.
2. Arrows point **from** the donor **to** its neighbours; the readout is on the recipient.
3. Exclusion is by **guide**, not gene.
4. Clone blocks permute **intact**.
5. No secreted factors, diffusion gradients, ligands or receptors — this is a contact-band
   association, not a claimed transfer mechanism.
6. Panel c is **closed-form**: no training, no learned parameters, nothing resembling a network.
7. The ellipse must be tilted and non-circular, and its long axis must align with `PC1`, or the
   panel argues the opposite of its point.
