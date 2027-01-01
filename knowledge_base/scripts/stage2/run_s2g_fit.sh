#!/usr/bin/env bash
# S6 of claude/stage2_interface_g_S6_plan_2026-12-05.md (decided 6 Dec): stage-2 spatial prior refit for interface g.
#   1 s2g_build.py  (NSH shards, default 3; resumable)      -> stage2/g_samples/          (838 training scans x 3 settings, accepted T groups)
#   2 s2g_fit.py                                            -> knowledge_base/knowledge_base/stage2/stage2_fit_g.json (+ _report.txt)
#   3 s2g_fit.py --site <s>   for the 9 sites               -> stage2/validation_g/folds/fit_<s>.json   (for S7)
#   4 s2g_fit.py --drop-setting <st> for BP, VT, BP+VT       -> stage2/validation_g/settings/fit_no_<st>.json
#   5 s2g_fit_report.py                                     -> stage2/validation_g/fit_report.txt   (review point)
# Usage: caffeinate -i bash run_s2g_fit.sh          (re-run to resume the build with the SAME NSH; fits are redone)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('g_samples'))") || exit 1
LOG="$O/run.log"; NSH=${NSH:-3}
echo "=== start $(date '+%F %T') shards $NSH md5:" | tee -a "$LOG"
F="s2g_build.py s2g_fit.py s2g_fit_report.py s2g_host_validate.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/interface_g.py ../../pancia_kb/stage2/host_g.py"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
python -c "import nibabel, scipy, pandas" || { echo "=== this python lacks nibabel / scipy / pandas" | tee -a "$LOG"; exit 1; }
for i in $(seq 0 $((NSH-1))); do SHARD=$i/$NSH nice -n 10 python s2g_build.py > "$O/build_s$i.log" 2>&1 & done
wait
grep -h "error" "$O"/notes*.csv 2>/dev/null | head -5 | tee -a "$LOG"
echo "--- build done $(date '+%F %T'): $(ls "$O"/samples | wc -l) sample files" | tee -a "$LOG"
python s2g_fit.py 2>&1 | tee -a "$LOG" || { echo "=== FAILED full fit" | tee -a "$LOG"; exit 1; }
for S in breast cervix colon kidney liver lung pancreas prostate urinary_bladder; do
  python s2g_fit.py --site $S 2>&1 | tail -3 | tee -a "$LOG"
done
for ST in BP VT BP+VT; do python s2g_fit.py --drop-setting $ST 2>&1 | tail -2 | tee -a "$LOG"; done
python s2g_fit_report.py 2>&1 | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
