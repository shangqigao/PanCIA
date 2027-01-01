#!/usr/bin/env bash
# Spatial prior with the relative thickness of the outline (basis g2, 20 Dec 2026; claude/stage2_pi_relative_thickness_plan_2026-12-20.md).
#   1 s2g_build.py (G_SAMPLES=g_samples2; NSH shards, default 2; resumable)  -> stage2/g_samples2/  (same samples as 6 Dec + thinL, vox)
#   2 s2g2_check_samples.py   the shared columns must equal the 6 Dec samples (stops otherwise)
#   3 s2g_fit.py --basis g2   full fit, 9 fold fits, 3 leave-one-setting-out fits -> stage2_fit_g2.json, stage2/validation_g2/{folds,settings}/
#   4 s2g2_report.py          gate against the current g fits on held-out sites   -> stage2/validation_g2/gate_report.txt
# Nothing of the current prior is overwritten (stage2_fit_g*.json, validation_g/, g_samples/ stay as they are).
# Usage: caffeinate -i bash run_s2g2_fit.sh          (re-run to resume the build with the SAME NSH; fits are redone)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export G_SAMPLES=g_samples2
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('g_samples2'))") || exit 1
LOG="$O/run.log"; NSH=${NSH:-2}
echo "=== start $(date '+%F %T') shards $NSH md5:" | tee -a "$LOG"
F="s2g_build.py s2g_fit.py s2g2_report.py s2g2_check_samples.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/interface_g.py"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
python -c "import nibabel, scipy, pandas" || { echo "=== this python lacks nibabel / scipy / pandas" | tee -a "$LOG"; exit 1; }
for i in $(seq 0 $((NSH-1))); do SHARD=$i/$NSH nice -n 10 python s2g_build.py > "$O/build_s$i.log" 2>&1 & done
wait
grep -h "error" "$O"/notes*.csv 2>/dev/null | head -5 | tee -a "$LOG"
echo "--- build done $(date '+%F %T'): $(ls "$O"/samples | wc -l) sample files" | tee -a "$LOG"
python s2g2_check_samples.py 2>&1 | tee -a "$LOG" || { echo "=== STOP: the new samples do not reproduce the 6 Dec samples" | tee -a "$LOG"; exit 1; }
python s2g_fit.py --basis g2 2>&1 | tee -a "$LOG" || { echo "=== FAILED full fit" | tee -a "$LOG"; exit 1; }
for S in breast cervix colon kidney liver lung pancreas prostate urinary_bladder; do
  nice -n 10 python s2g_fit.py --basis g2 --site $S 2>&1 | tail -3 | tee -a "$LOG"
done
for ST in BP VT BP+VT; do nice -n 10 python s2g_fit.py --basis g2 --drop-setting $ST 2>&1 | tail -2 | tee -a "$LOG"; done
nice -n 10 python s2g2_report.py 2>&1 | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
