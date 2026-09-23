#!/bin/bash
cd /data/hni_dl
pkill -9 -f gpu_train.py; sleep 3
rm -f train0.log train1.log
PY=/home/unix/hni/miniconda3/envs/eva/bin/python
CUDA_VISIBLE_DEVICES=0 setsid $PY gpu_train.py /data/hni_dl /data/hni_dl/out 5050 12 full,no_degree,no_tile </dev/null >train0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 setsid $PY gpu_train.py /data/hni_dl /data/hni_dl/out 5050 12 no_adv,no_perm,linear </dev/null >train1.log 2>&1 &
echo LAUNCHED_BOTH
