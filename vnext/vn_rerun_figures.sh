#!/bin/bash
# Regenerate the complete vNext figure set from current artefacts, in dependency order.
set -uo pipefail
PY=/home/unix/hni/anaconda3/envs/sentinel/bin/python
VN=/mnt/SPATIAL/vnext
DOCS=/home/unix/hni/OPSpatial/docs
LOG=$VN/log/rerun_figs.log
cd /home/unix/hni/OPSpatial/vnext
: > "$LOG"
run () {  # run <label> <cmd...>
  echo "=== $1 ===" | tee -a "$LOG"
  if "${@:2}" >> "$LOG" 2>&1; then echo "    OK  $1" | tee -a "$LOG"
  else echo "    FAIL $1 (exit $?)" | tee -a "$LOG"; fi
}
# 1. spatial-only analyses: per-channel PC hits, global PC hits, autonomous vs spatial Z, PHATE
run spatial_only   $PY vn_spatial_only.py
# 2. Funk vs PERISCOPE global spatial-only PC hits + DAPI/phalloidin on replicating set
run crossscreen    $PY vn_crossscreen_pc.py
# 3. main figures 1-5
run figures1_4     $PY vn_figures.py "$DOCS/figures"
run figure4        $PY vn_fig_repl.py "$DOCS/figures"
for e in png pdf svg; do cp -f "$DOCS/figures/fig4_replication.$e" "$DOCS/figures/figure4.$e" 2>/dev/null; done
run figure5        $PY vn_fig5.py "$DOCS/figures"
# 4. 20 poster panels A-T (300 dpi PNG + PDF); payload is rebuilt from durable artefacts first
run poster_payload $PY vn_poster_payload.py
run poster         $PY vn_poster_panels.py "$DOCS/figures/poster"
# 5. the four requested SVGs
run svg            $PY vn_svg_figs.py
# 6. discordance panels
run discord        $PY vn_discord_figs.py
echo; echo "=== outputs ==="        | tee -a "$LOG"
for d in "$DOCS/figures" "$DOCS/figures/poster" "$DOCS/figures/svg"; do
  echo "$d: $(ls "$d" 2>/dev/null | wc -l) files" | tee -a "$LOG"
done
grep -c FAIL "$LOG" | xargs -I{} echo "failures: {}"
