#!/bin/bash
set -o pipefail
DS=$1; FILE=$2; PLATE=$3
B=https://cellpainting-gallery.s3.amazonaws.com
K=cpg0021-periscope/broad/workspace/profiles/${DS}/single_cell/${FILE}
OUT=/mnt/PERISCOPE/rich/${DS}__${PLATE}.parquet
[ -f "$OUT" ] && { echo "$PLATE already done"; exit 0; }
IDX=$(cat /mnt/PERISCOPE/cutidx_rich.txt)
curl -sS --retry 5 --retry-delay 5 "$B/$K" \
  | pigz -dc \
  | cut -d, -f"$IDX" \
  | /home/unix/hni/anaconda3/envs/sentinel/bin/python /home/unix/hni/PERISCOPE/p_tocsv.py "$OUT" "$PLATE"
