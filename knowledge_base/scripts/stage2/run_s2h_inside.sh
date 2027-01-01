#!/bin/bash
# Stage 2, graph v17 (23 Dec): discrimination INSIDE the accepted outline (s2h_inside.py) — a criterion for characterising the tumour that is
# not the expert-label score of the whole region. 36 scans (the v8 training and scoring scans) per route; settings BP+VT, BP, VT one after the
# other, routes ID and OOD in parallel (low priority); about 20 min per setting. Resumable: rerun the same command.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2h_inside.sh        (SETTINGS="BP+VT" for one setting)
cd "$(dirname "$0")"
# stopping: Ctrl-C (or kill) of this script also stops the python processes it started (background jobs of a script ignore Ctrl-C by themselves)
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2h_inside.py ../../pancia_kb/stage2/fieldS.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/bwin.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py"
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/inside.log"
for S in ${SETTINGS:-BP+VT BP VT}; do
  for R in ID OOD; do
    nice -n 10 python s2h_inside.py --route $R --setting $S > "$O/inside_${R}_$S.out" 2>&1 &
  done
  wait
  echo "--- setting $S done $(date '+%F %T')" >> "$O/inside.log"; tail -n 22 "$O/inside_ID_$S.report.txt" >> "$O/inside.log"
done
echo "=== end $(date '+%F %T')" >> "$O/inside.log"
