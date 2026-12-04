#!/bin/bash
set -euo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
PY="/home/unix/hni/miniconda3/envs/eva/bin/python"
TR="/home/unix/hni/miniconda3/envs/eva/bin/torchrun"
EP="${1:-12}"
echo "== staging 13G full cache =="
tar cf - -C /mnt/SPATIAL/vnext full_cache | gcloud compute ssh "$VM" --project "$PROJ" \
  --zone "$ZONE" --internal-ip \
  --command "rm -rf /data/opspatial_dl/full_cache && tar xf - -C /data/opspatial_dl/ && ls /data/opspatial_dl/full_cache/*.npz | wc -l && df -h /data | tail -1"
echo "== shipping trainer =="
gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
  /home/unix/hni/OPSpatial/vnext/vn_full_train.py "$VM":/data/opspatial_dl/vn_full_train.py
echo "== launching on 2 GPUs =="
gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command \
  "cd /data/opspatial_dl && rm -rf out_full && mkdir -p out_full && nohup $TR --nproc_per_node=2 --master_port=29517 vn_full_train.py /data/opspatial_dl/full_cache /data/opspatial_dl/out_full $EP cell,joint > /data/opspatial_dl/full_train.log 2>&1 & sleep 3; echo launched"
