#!/usr/bin/env bash
# vNext -- resume script. Everything below was blocked by a transient tool failure; run it in
# order. Each stage is idempotent (the sweep skips outputs that already exist).
set -u
cd /home/unix/hni/OPSpatial/vnext
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
P="--project lasagna-199723 --zone us-central1-b --internal-ip"
LOG=/mnt/SPATIAL/vnext/log

echo "=== 1. remove stale real fits on the GPU box (pre-contrast, so they lack d_self) ==="
timeout 150 gcloud compute ssh hmni-hemaverse $P --command "
ps -eo pid,args | grep '[v]n_cond_sweep' | awk '{print \$1}' | xargs -r kill; sleep 2
cd /data/cond/cond_out && /home/unix/hni/miniconda3/envs/eva/bin/python -c \"
import numpy as np,glob,os
r=0
for f in glob.glob('*.npz'):
    z=np.load(f,allow_pickle=True)
    if int(z.get('perm',0))==0 and 'd_self' not in z: os.remove(f); r+=1
print(r,'stale real fits removed')\"" 2>&1 | tail -2

echo "=== 2. ship the updated sweep (NTC pseudo-gene option) and re-run the 16 real fits ==="
timeout 200 gcloud compute scp vn_cond_sweep.py hmni-hemaverse:/data/cond/ $P 2>&1 | tail -1
timeout 120 gcloud compute ssh hmni-hemaverse $P --command \
  "cd /data/cond && head -16 jobs.txt > jobs_real.txt && \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VNROOT=/data/cond NTCPSEUDO=63 \
   nohup /home/unix/hni/miniconda3/envs/eva/bin/python -u vn_cond_sweep.py jobs_real.txt \
   > real.log 2>&1 < /dev/null & sleep 4; echo launched" 2>&1 | tail -1

echo "=== 3. wait for them, then pull back ==="
until timeout 90 gcloud compute ssh hmni-hemaverse $P --command \
      "grep -q 'SWEEP DONE' /data/cond/real.log" 2>/dev/null; do sleep 60; done
timeout 1800 gcloud compute scp "hmni-hemaverse:/data/cond/cond_out/*.npz" \
  /mnt/SPATIAL/vnext/cond_out_gpu/ $P 2>&1 | tail -1

echo "=== 4. calibration 2x2: {fold, perm} nulls x {OR, NTC pseudo-gene} controls ==="
$PY -u vn_cond_calib.py M1n 0.05 2>&1 | tee $LOG/calib_M1n.log | tail -40
$PY -u vn_cond_calib.py M2  0.05 2>&1 | tee $LOG/calib_M2.log  | tail -20

echo "=== 5. GPU may now be stopped (session instruction was to keep it up until jobs finish) ==="
echo "    gcloud compute instances stop hmni-hemaverse $P"
echo "=== RESUME COMPLETE ==="
