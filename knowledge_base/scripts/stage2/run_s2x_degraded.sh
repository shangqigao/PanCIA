#!/bin/bash
# Stage 2, graph v17, the degraded-outline experiment that fixes w_y (s2x_degraded.py; reduced on 22 Dec: the edge evidence left the graph).
# 18 scoring scans x 9 outline versions x 3 values of w_y per route; routes ID and OOD in parallel (low priority); about 2-3 hours.
# Resumable: rerun the same command.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2x_degraded.sh
cd "$(dirname "$0")"
# stopping: Ctrl-C (or kill) of this script also stops the python processes it started (background jobs of a script ignore Ctrl-C by themselves)
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2x_degraded.py ../../pancia_kb/stage2/degrade.py ../../pancia_kb/stage2/fieldS.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/bwin.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/host_g.py ../../pancia_kb/stage2/interface_g.py"
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/degraded.log"
for R in ID OOD; do
  nice -n 10 python s2x_degraded.py --route $R > "$O/degraded_$R.out" 2>&1 &
done
wait
echo "=== end $(date '+%F %T')" >> "$O/degraded.log"
tail -n 40 "$O/degraded_ID.report.txt" "$O/degraded_OOD.report.txt" >> "$O/degraded.log"
