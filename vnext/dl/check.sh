#!/bin/bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "procs: $(pgrep -f gpu_train.py | wc -l)"
echo "=t0="; tail -2 /data/hni_dl/train0.log 2>/dev/null
echo "=t1="; tail -2 /data/hni_dl/train1.log 2>/dev/null
echo "done0: $(grep -c 'saved tau' /data/hni_dl/train0.log 2>/dev/null) done1: $(grep -c 'saved tau' /data/hni_dl/train1.log 2>/dev/null)"
