#!/bin/bash
set -euo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
TR="/home/unix/hni/miniconda3/envs/eva/bin/torchrun"
EP="${1:-12}"
echo "== staging context tables =="
tar cf - -C /mnt/SPATIAL/vnext/full_cache $(cd /mnt/SPATIAL/vnext/full_cache && ls ctx_*.npz) | \
  gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip \
  --command "tar xf - -C /data/opspatial_dl/full_cache/ && ls /data/opspatial_dl/full_cache/ctx_*.npz | wc -l"
echo "== shipping trainer =="
gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
  /home/unix/hni/OPSpatial/vnext/vn_hop_train.py "$VM":/data/opspatial_dl/vn_hop_train.py
echo "== launching =="
gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command \
  "cd /data/opspatial_dl && rm -rf out_hop && mkdir -p out_hop && nohup $TR --nproc_per_node=2 --master_port=29531 vn_hop_train.py /data/opspatial_dl/full_cache /data/opspatial_dl/out_hop $EP hop1,hop2 > /data/opspatial_dl/hop_train.log 2>&1 & sleep 3; echo launched"
