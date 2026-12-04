#!/bin/bash
set -uo pipefail
VM="hmni-hemaverse"; ZONE="us-central1-b"; PROJ="lasagna-199723"
TR="/home/unix/hni/miniconda3/envs/eva/bin/torchrun"
ST="${1:-6000}"; shift || true
for SPEC in "$@"; do
  echo "############ $SPEC ############"
  gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip \
    --command "ls /data/opspatial_dl/sr_cache_$SPEC/*.npz 2>/dev/null | wc -l" | tail -1 | grep -q '^46$' || {
    tar cf - -C /mnt/SPATIAL/vnext sr_cache_$SPEC | gcloud compute ssh "$VM" --project "$PROJ" \
      --zone "$ZONE" --internal-ip --command "rm -rf /data/opspatial_dl/sr_cache_$SPEC && tar xf - -C /data/opspatial_dl/ && ls /data/opspatial_dl/sr_cache_$SPEC/*.npz | wc -l"; }
  gcloud compute scp --project "$PROJ" --zone "$ZONE" --internal-ip \
    /home/unix/hni/OPSpatial/vnext/vn_spatialprop.py "$VM":/data/opspatial_dl/vn_spatialprop.py
  for i in 1 2 3; do gcloud compute ssh "$VM" --project "$PROJ" --zone "$ZONE" --internal-ip --command \
    "cd /data/opspatial_dl && pkill -9 -f torchrun; sleep 2; rm -rf out_sp_$SPEC && mkdir -p out_sp_$SPEC && $TR --nproc_per_node=2 --master_port=29613 vn_spatialprop.py /data/opspatial_dl/sr_cache_$SPEC /data/opspatial_dl/out_sp_$SPEC $ST 2>&1 | grep -vE '^W0|site-packages' | tail -20" && break || sleep 20; done
done
echo "SP DONE"
