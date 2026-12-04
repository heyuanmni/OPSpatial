# Is the same-guide edge exclusion needed, or does the permutation null handle the clone?

**Answer: the exclusion is load-bearing. No permutation null substitutes for it.**

## The measurement

The clonal confound is one specific thing: how much of the CENTRE cell's own genotype `A[g_i]`
is present in its neighbourhood input `expo_i`. That is measurable directly, without training
anything -- regress `expo_i` (20-d) on `A[g_i]` (20-d) across cells and take the trace-R2.

Graph `mknn4`, all 46 wells, cells required to have >=1 neighbour under all six conditions:

| condition | edges | donor labels | leak R2 |
|---|---|---|---|
| `ex_real` | different-guide only | real | 0.0001 |
| `ex_edge` | different-guide only | edge-level shuffle within tile | 0.0001 |
| `ex_clone` | different-guide only | whole-clone (patch) permutation | 0.0001 |
| **`in_real`** | **all edges** | **real** | **0.2212** |
| `in_edge` | all edges | edge-level shuffle within tile | 0.0002 |
| `in_clone` | all edges | whole-clone (patch) permutation | 0.0001 |

Without exclusion, **22% of the neighbourhood input's variance is the centre cell's own genotype**
(43.0% of contacts are same-guide; mean degree 3.23 -> 1.82 on exclusion).

| contrast | leak difference |
|---|---|
| `in_real` vs its edge-level control | **+0.2211** |
| `in_real` vs its whole-clone control | **+0.2211** |
| `ex_real` vs either control | -0.0000 |

## Why neither null removes it

The whole-clone null was expected to cancel the leak: it permutes patch -> (guide, gene) within
tile x clone-size strata, so clone structure survives -- measured, the permuted same-guide contact
rate is 44.3% against a real 44.8%. A clone-mate therefore still shares the centre's PERMUTED
label, and the leak looked like it should appear in both arms and cancel.

It does not, and the reason is general:

- The confound is a correlation between the neighbourhood INPUT and the centre's **true** label.
- The target -- the centre's residual -- carries the **true** label's autonomous effect. The
  residual is taken against tile mean and band-0 degree, not against own genotype.
- Any label permutation replaces the input's link to the true label with a link to a random one,
  while the target keeps the true label.
- So the permuted arm loses exactly the leak's predictive power, and `R2(real) - R2(perm)`
  **retains** the leak instead of cancelling it.

> A permutation null calibrates against chance neighbourhood COMPOSITION. It cannot remove a
> correlation between the neighbourhood input and the centre cell's own true label. The clonal
> confound is an **estimand** problem, fixed in the graph, not a **calibration** problem, fixed
> in the null.

## Corollaries

- **With exclusion applied, the null choice is immaterial** -- `ex_real`, `ex_edge` and `ex_clone`
  all sit at 0.0001. The framework is not sensitive to which null is used, only to whether the
  exclusion was applied.
- **Without exclusion, no null rescues it.** Both nulls leave the full +0.2211.
- The earlier `sameclone` training run reported SENDER +0.003558 against a control that returned
  exactly 0.000000. That control carries no leak (0.0002), so the figure is uncorrected and must
  not be compared with the different-guide SENDER of +0.000189.
- Neither `ex_edge` (0.0001) nor `in_edge` (0.0002) carries leak, so the `nbr_perm` gap between
  them (+0.000511 vs 0.000000) is density/degree nuisance surviving permutation at degree 2.05 and
  washing out at 3.23 -- not a leak difference. This implies the different-guide SENDER is
  conservative. PLAUSIBLE, not yet confirmed: pending the 2x2 training run.

## Status

`vn_cloneperm_expo.py` has built the clone-permuted exposures for all 46 wells and
`vn_cloneperm.py` is ready to run the 2x2 (exclude/include) x (edge-null/clone-null) on GPU. That
run is confirmatory only -- the mechanism above is settled by direct measurement and needs no
model. Blocked on A100 capacity (`ZONE_RESOURCE_POOL_EXHAUSTED` in us-central1-b).

Artefacts: `/mnt/SPATIAL/vnext/leak_probe.npz`, `sr_cache_mknn4/cloneperm_*.npz`.
