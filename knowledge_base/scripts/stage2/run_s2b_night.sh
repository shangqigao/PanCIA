#!/usr/bin/env bash
# Stage-2 Bayesian field model, overnight run (9 Dec; claude/stage2_bayesian_field_model_plan_2026-12-08.md v2). Two processes:
#   A: MC-EM of Theta on real training scans, route ID (2 scans per site, BP+VT, windows <= 800k voxels, 150 iterations)
#   B: MC-EM recovery on simulated windows (known Theta; no patient data), then MC-EM on real training scans, route OOD
# then C: VI vs Gibbs on the three example scans with Theta-hat (ID): three initialisations (BP, VT, BP+VT outlines), R-hat, maps.
# Outputs: clinical/PanCIA_outputs/stage2/bfield/ (mcem_*.json / .log, diag/). Usage: caffeinate -i bash run_s2b_night.sh
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
LOG="$O/night.log"
echo "=== start $(date '+%F %T'); md5:" | tee -a "$LOG"
M="s2b_mcem.py s2b_diag.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/vbfield.py ../../pancia_kb/stage2/bwin.py"
md5 -r $M 2>/dev/null | tee -a "$LOG" || md5sum $M | tee -a "$LOG"
nice -n 10 python s2b_mcem.py --real --route ID --n-site 2 --iters 150 --max-vox 800000 > "$O/A_mcem_real_ID.out" 2>&1 &
( nice -n 10 python s2b_mcem.py --sim --n-sim 8 --iters 300 > "$O/B_mcem_sim.out" 2>&1 ;
  nice -n 10 python s2b_mcem.py --real --route OOD --n-site 2 --iters 150 --max-vox 800000 > "$O/B_mcem_real_OOD.out" 2>&1 ) &
wait
grep -h "Theta-hat" "$O"/*_mcem_*.out | tee -a "$LOG"
nice -n 10 python s2b_diag.py --theta-json "$O/mcem_real_ID.json" > "$O/C_diag.out" 2>&1
grep -h "pooled" "$O/C_diag.out" | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
