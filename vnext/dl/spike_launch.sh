#!/bin/bash
cd /data/hni_dl
pkill -9 -f gpu_train.py; sleep 3; mkdir -p spike_out; rm -f spike0.log spike1.log
PY=/home/unix/hni/miniconda3/envs/eva/bin/python
export SPIKE_GENES=/data/hni_dl/spike_genes.npy SPIKE_DELTA=0.1
CUDA_VISIBLE_DEVICES=0 SPIKE_GENES=$SPIKE_GENES SPIKE_DELTA=0.1 setsid $PY gpu_train.py /data/hni_dl /data/hni_dl/spike_out 5050 12 full,no_degree,no_tile </dev/null >spike0.log 2>&1 & disown
sleep 1
CUDA_VISIBLE_DEVICES=1 SPIKE_GENES=$SPIKE_GENES SPIKE_DELTA=0.1 setsid $PY gpu_train.py /data/hni_dl /data/hni_dl/spike_out 5050 12 no_adv,no_perm,linear </dev/null >spike1.log 2>&1 & disown
echo SPIKE_LAUNCHED
