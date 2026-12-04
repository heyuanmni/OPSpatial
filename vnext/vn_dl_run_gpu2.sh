#!/bin/bash
# Ship cache2 to the A100 box and train the curation-free arms (ae, donor, agg, perm).
set -euo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
PY="/home/unix/hni/miniconda3/envs/eva/bin/python"
EP="${1:-25}"
ssh_run () { gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command "$1"; }
echo "== staging cache2 =="
tar cf - -C /mnt/SPATIAL/vnext dl_cache2 | gcloud compute ssh "$VM" --project "$PROJ" \
  --zone "$ZONE" --internal-ip \
  --command "rm -rf /data/opspatial_dl/dl_cache2 && tar xf - -C /data/opspatial_dl/ && ls /data/opspatial_dl/dl_cache2/*.npz | wc -l"
echo "== shipping trainer =="
gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
  /home/unix/hni/OPSpatial/vnext/vn_dl_train2.py "$VM":/data/opspatial_dl/vn_dl_train2.py
echo "== training =="
ssh_run "cd /data/opspatial_dl && rm -rf out2 && mkdir -p out2 && nohup $PY vn_dl_train2.py /data/opspatial_dl/dl_cache2 /data/opspatial_dl/out2 $EP > /data/opspatial_dl/train2.log 2>&1 & sleep 2; echo started"
