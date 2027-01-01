#!/bin/bash
# Stage 2, v8 = design v7 with the spatial prior g2 (relative thickness of the outline, adopted 21 Dec): same scans as the v7 run;
# pi as the prior of a true tumour (no recalibration), training and scoring conditional on the true accepted groups;
# smooth share s by root finding (w = 0), then the w grid scored on 2 further training
# scans per site (per-voxel expert-predictive score, volume PIT, discordant neighbour pairs). Routes ID and OOD in parallel (low priority).
# Resumable: rerun the same command after an interruption.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2s_fit_g2.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2s_fit.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/bwin.py ../../pancia_kb/stage2/fieldS.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/gibbs.py"
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/v8fit.log"
for R in ID OOD; do
  nice -n 10 python s2s_fit.py --prior g2 --route $R --ws 0,0.002,0.005,0.01 --n-site 2 --n-eval 2 > "$O/v8fit_$R.out" 2>&1 &
done
wait
echo "=== end $(date '+%F %T')" >> "$O/v8fit.log"
tail -n 2 "$O/v8fit_ID.log" "$O/v8fit_OOD.log" >> "$O/v8fit.log"
