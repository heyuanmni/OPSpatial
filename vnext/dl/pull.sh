#!/bin/bash
mkdir -p /mnt/SPATIAL/vnext/dl/gpu_out
for i in 1 2 3 4 5; do
  gcloud compute scp --recurse hmni-hemaverse:/data/hni_dl/out/tau_*.npy /mnt/SPATIAL/vnext/dl/gpu_out/ --zone=us-central1-b --project=lasagna-199723 2>/dev/null && break
  sleep 10
done
ls -la /mnt/SPATIAL/vnext/dl/gpu_out/*.npy | wc -l
