#!/usr/bin/env bash
# S7 of claude/stage2_interface_g_plan_2026-12-05.md; gate pre-registered in claude/stage2_interface_g_S7_gate_2026-12-06.md.
# Needs the S6 fold fits (stage2/validation_g/folds/fit_<site>.json, run_s2g_fit.sh). N_VAL scans per site (default 20), NSH shards
# (default 3; tasks round-robin over sites, so a partial run stays balanced); resumable with the SAME NSH and N_VAL. Then the report.
# Usage: caffeinate -i bash run_s2g_validate.sh            (Mac, CPU)
#        PANCIA_GPU=1 NGPU=2 NSH=12 bash run_s2g_validate.sh   (CUDA server, env pancia_s2gpu)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('validation_g', 's7'))") || exit 1
F=$(dirname "$O")/folds; LOG="$O/run.log"; NSH=${NSH:-3}; N_VAL=${N_VAL:-20}
for S in breast cervix colon kidney liver lung pancreas prostate urinary_bladder; do
  [ -f "$F/fit_$S.json" ] || { echo "=== missing fold fit $F/fit_$S.json (run run_s2g_fit.sh first)" | tee -a "$LOG"; exit 1; }
done
echo "=== start $(date '+%F %T') shards $NSH n_val $N_VAL md5:" | tee -a "$LOG"
M="s2g_validate.py s2g_build.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/interface_g.py ../../pancia_kb/stage2/interface.py ../../pancia_kb/stage2/host_g.py"
md5 -r $M 2>/dev/null | tee -a "$LOG" || md5sum $M | tee -a "$LOG"
md5 -r "$F"/fit_*.json 2>/dev/null | tee -a "$LOG" || md5sum "$F"/fit_*.json | tee -a "$LOG"
# GPU (CUDA machines only; the Mac has none): PANCIA_GPU=1 NGPU=k puts shard i on GPU i mod k (vb.py CuPy path; same model and updates,
# results differ only by floating-point summation order). The shard logs say "VB on GPU <name>" or "VB on CPU".
echo "PANCIA_GPU=${PANCIA_GPU:-0} NGPU=${NGPU:-1}" | tee -a "$LOG"
for i in $(seq 0 $((NSH-1))); do
  if [ "${PANCIA_GPU:-0}" = 1 ]; then export CUDA_VISIBLE_DEVICES=$((i % ${NGPU:-1})); fi
  SHARD=$i/$NSH nice -n 10 python s2g_validate.py --n-val "$N_VAL" > "$O/shard$i.log" 2>&1 &
done
wait
grep -h "error" "$O"/rows*.csv 2>/dev/null | head -5 | tee -a "$LOG"
python s2g_validate.py --report 2>&1 | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
