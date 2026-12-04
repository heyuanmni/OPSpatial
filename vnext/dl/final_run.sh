#!/bin/bash
cd /data/hni_dl
pkill -9 -f gpu_train.py; sleep 2
PY=/home/unix/hni/miniconda3/envs/eva/bin/python
CUDA_VISIBLE_DEVICES=0 setsid $PY gpu_train.py /data/hni_dl /data/hni_dl/final 5050 30 linear </dev/null >final.log 2>&1 &
disown; echo FINAL_LAUNCHED
