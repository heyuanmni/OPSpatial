#!/bin/bash
set -uo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
TR="/home/unix/hni/miniconda3/envs/eva/bin/torchrun"
EP="${1:-12}"; shift || true
for SPEC in "$@"; do
  echo "############ $SPEC ############"
  until [ "$(ls /mnt/SPATIAL/vnext/sr_cache_$SPEC/*.npz 2>/dev/null | wc -l)" -ge 46 ]; do
    ps -eo cmd | grep -q "[v]n_sr_cache.py $SPEC" || { echo "cache proc gone for $SPEC"; break; }
    sleep 60
  done
  echo "== staging sr_cache_$SPEC =="
  tar cf - -C /mnt/SPATIAL/vnext sr_cache_$SPEC | gcloud compute ssh "$VM" --project "$PROJ" \
    --zone "$ZONE" --internal-ip \
    --command "rm -rf /data/opspatial_dl/sr_cache_$SPEC && tar xf - -C /data/opspatial_dl/ && ls /data/opspatial_dl/sr_cache_$SPEC/*.npz | wc -l"
  gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
    /home/unix/hni/OPSpatial/vnext/vn_sr_train2.py "$VM":/data/opspatial_dl/vn_sr_train2.py
  echo "== training $SPEC =="
  gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command \
    "cd /data/opspatial_dl && rm -rf out_sr_$SPEC && mkdir -p out_sr_$SPEC && $TR --nproc_per_node=2 --master_port=29601 vn_sr_train2.py /data/opspatial_dl/sr_cache_$SPEC /data/opspatial_dl/out_sr_$SPEC $EP 2>&1 | grep -vE '^W0|site-packages' | tail -40"
  # free the box for the next graph
  gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip \
    --command "rm -rf /data/opspatial_dl/sr_cache_$SPEC" >/dev/null 2>&1
done
echo "ALL SR ARMS DONE"
