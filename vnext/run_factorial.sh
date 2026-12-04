set -u
cd /home/unix/hni/OPSpatial/vnext
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
export NTHREADS=15          # two fits in parallel, 46GB each of 125GB
run(){ $PY -u vn_cond_train.py $1 $2 $3 $4 $5 6000 0 >> /mnt/SPATIAL/vnext/log/factorial.log 2>&1; }
CFG=()
for f in 0 1 2 3 4 5 6 7; do
  CFG+=("M0 exclude mean 0 $f")                       # baseline: no gene information
  CFG+=("M1 exclude mean 32 $f")                      # documented rank comparison
  for e in exclude include; do for a in mean sum; do
    CFG+=("M1 $e $a 0 $f"); CFG+=("M2 $e $a 32 $f"); CFG+=("M3 $e $a 32 $f")
  done; done
done
echo "launching ${#CFG[@]} fits, 2 at a time"
i=0
while [ $i -lt ${#CFG[@]} ]; do
  run ${CFG[$i]} & p1=$!
  j=$((i+1))
  if [ $j -lt ${#CFG[@]} ]; then run ${CFG[$j]} & p2=$!; else p2=""; fi
  wait $p1; [ -n "$p2" ] && wait $p2
  i=$((i+2))
  echo "$(date +%H:%M) done $i / ${#CFG[@]}"
done
echo "=== FACTORIAL DONE ==="
