#!/bin/bash
# Ship the learned-readout cache to the A100 box, train both arms, bring the encoders back.
set -euo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
PY="/home/unix/hni/miniconda3/envs/eva/bin/python"
EP="${1:-30}"
ssh_run () { gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command "$1"; }

echo "== staging cache =="
tar cf - -C /mnt/SPATIAL/vnext dl_cache | gcloud compute ssh "$VM" --project "$PROJ" \
  --zone "$ZONE" --internal-ip \
  --command "rm -rf /data/opspatial_dl/dl_cache && tar xf - -C /data/opspatial_dl/ && ls /data/opspatial_dl/dl_cache/*.npz | wc -l"

echo "== shipping trainer =="
gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
  /home/unix/hni/OPSpatial/vnext/vn_dl_train.py "$VM":/data/opspatial_dl/vn_dl_train.py

echo "== training =="
ssh_run "cd /data/opspatial_dl && rm -rf out && mkdir -p out && nohup $PY vn_dl_train.py /data/opspatial_dl/dl_cache /data/opspatial_dl/out $EP > /data/opspatial_dl/train.log 2>&1 & sleep 2; echo started"
