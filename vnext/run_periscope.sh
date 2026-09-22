#!/bin/bash
set -u
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
L=/mnt/SPATIAL/vnext/log
$PY vn_periscope.py A549 run 100 >> $L/pscope_A549.log 2>&1 ; echo "A549 done"
$PY vn_periscope.py HeLa basis    >> $L/pscope_HeLa.log 2>&1 ; echo "HeLa basis done"
$PY vn_periscope.py HeLa run 100  >> $L/pscope_HeLa.log 2>&1 ; echo "HeLa done"
echo PERISCOPE_ALL_DONE
