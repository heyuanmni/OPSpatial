# Downstream DL interaction model — plan

Encoder is FROZEN (primary encoder's per-cell embedding = input). DL goes DOWNSTREAM in the
neighbour-aggregation / interaction stage only. Confounds we diagnosed become built-in invariances;
the clone-size-stratified whole-patch permutation is the calibration and the training signal.

## Model (recipient-centric)
Input per recipient cell i: residual embedding R_i (44-d, autonomous already removed).
Its cross-guide contact neighbours j carry donor-gene ids g_j at distance d_ij.
  R_hat_i = (1/deg_i) * sum_j  kernel(d_ij) * tau[g_j]          # degree-normalised => density-invariant
tau[g] = learned per-gene donor-effect embedding (the SPATIAL EMBEDDING we evaluate).
kernel = learned distance decay. Aggregation may be attention (learned) instead of mean.

## Built-in invariances (each a confound we found)
- clonality        : same-guide edges MASKED (hard) + adversarial recipient-guide head (grad reversal)
- local density    : degree normalisation (hard, exact: degree is label-invariant)
- fitness/clonesize: clone-size stratum conditioning + stratified permutation
- field-of-view    : tile-conditional centring of R
- cell size        : recipient size partialled from R
- recipient geno   : R is the cross-fitted residual (own genotype removed) + adversarial head
- screen/domain    : domain-adversarial head (for cross-screen)

## Objective
Huber(R_i - R_hat_i) + lambda_perm * permutation-contrastive(real vs clone-size-stratified permuted)
                      + lambda_adv * (recipient-guide + domain adversarial, gradient-reversed)

## Evaluation (ablation grid) — DUAL AXIS, mAP is necessary NOT sufficient
For every ablated variant emit one row:
  QUALITY : mAP of tau vs 9 CORUM/STRING priors, reported beside A, A+S, A+S_perp
            (complex-disjoint folds, tune in train folds, bootstrap at complex level, degree-matched neg)
  VALIDITY: OR cutting-control genomic lambda + control-call count; NTC; cross-lab replication z of tau
ACCEPT = best mAP AMONG variants that pass VALIDITY. A variant that raises mAP but breaks OR-lambda
         is LEAKAGE (removed an anti-leakage invariance) -> rejected, not promoted.
HEADLINE the study tests: does any variant get A+S_perp > A held-out while OR stays null and tau
         replicates? (the bar the linear model FAILED).

## Files
data.py   assemble per-well recipient-neighbour tensors (frozen encoder input)   [CPU]
eval.py   mAP vs CORUM/STRING + OR calibration + cross-lab replication            [CPU]
model.py  invariance-constrained aggregation (torch)                             [GPU]
train.py  permutation-contrastive training                                       [GPU: hmni-hemaverse]
ablation.py  the grid -> machine-readable table                                  [GPU]
