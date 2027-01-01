#!/bin/bash
# Stage 2, design v5: evidence weight w on the grid {0, 0.01, 0.03, 0.1}; for each w sigma_e by MAP on 2 training scans per site, then the
# expert-predictive score on 2 further training scans per site. Routes ID and OOD in parallel (two processes, low priority).
# Resumable: rerun the same command after an interruption.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2b_fit_v5.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2b_fit_v5.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py"
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/v5fit.log"
for R in ID OOD; do
  nice -n 10 python s2b_fit_v5.py --route $R --ws 0,0.01,0.03,0.1 --n-site 2 --n-eval 2 > "$O/v5fit_$R.out" 2>&1 &
done
wait
echo "=== end $(date '+%F %T')" >> "$O/v5fit.log"
tail -n 2 "$O/v5fit_ID.log" "$O/v5fit_OOD.log" >> "$O/v5fit.log"
