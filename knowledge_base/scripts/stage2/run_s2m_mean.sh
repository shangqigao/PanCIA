#!/bin/bash
# Stage 2, graph v18 draft (25 Dec): the mean of the tumour prior smoothed along the image structure, tested alone (s2m_mean.py): no field,
# no sampling; uniform trust in pi and the voxel-dependent trust of 26 Dec (output mean2_*). 18 scoring scans of the v8 run x 9 outline versions per route; routes ID and OOD in parallel (low priority).
# Resumable: rerun the same command.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2m_mean.sh
cd "$(dirname "$0")"
# stopping: Ctrl-C (or kill) of this script also stops the python processes it started (background jobs of a script ignore Ctrl-C by themselves)
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2m_mean.py ../../pancia_kb/stage2/imgdec.py ../../pancia_kb/stage2/degrade.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/bwin.py ../../pancia_kb/stage2/features.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py"
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/mean2.log"
for R in ID OOD; do
  nice -n 10 python s2m_mean.py --route $R > "$O/mean2_$R.out" 2>&1 &
done
wait
for R in ID OOD; do echo "--- route $R" >> "$O/mean2.log"; cat "$O/mean2_$R.report.txt" >> "$O/mean2.log"; done
echo "=== end $(date '+%F %T')" >> "$O/mean2.log"
