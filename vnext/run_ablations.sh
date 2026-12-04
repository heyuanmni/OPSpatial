#!/bin/bash
# vNext ablation grid.  Each arm: accumulate sufficient statistics, then run BOTH the exact
# marginal permutation and the approximate joint permutation on the same statistics.
set -u
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
L=/mnt/SPATIAL/vnext/log
run () {  # tag  clone_mode  resid_root
  local tag=$1 mode=$2 root=$3
  echo "=== $tag (clone=$mode resid=$root) ==="
  [ -f /mnt/SPATIAL/vnext/joint/suff_${mode}${tag}.npz ] || \
    $PY vn_joint.py accumulate "$mode" "$root" "$tag" tile all >> $L/abl_$tag.log 2>&1
  $PY vn_perm.py run "$mode" marginal block 100 "$tag"         >> $L/abl_$tag.log 2>&1
  $PY vn_perm.py run "$mode" joint    block 100 "$tag" 3.0 0.1 >> $L/abl_$tag.log 2>&1
  echo "--- $tag done ---"
}
run _adaptive   adaptive   /mnt/SPATIAL/vnext/resid
run _noresid    hard_clone /mnt/SPATIAL/vnext/resid_none_total
run _insample   hard_clone /mnt/SPATIAL/vnext/resid_insample_total
run _condpheno  hard_clone /mnt/SPATIAL/vnext/resid_xfit_cond
run _lineage    known_lineage /mnt/SPATIAL/vnext/resid
echo ALL_ABLATIONS_DONE
