#!/usr/bin/env bash
# Learned delta prior P1 (claude/stage2_learned_delta_prior_plan_2026-12-06.md): per route (ID and OOD, in parallel, WORKERS processes
# each, default 3): stage a on all sites (300 steps) -> stage a leaving out each site (60 steps, started from the all-sites fit) ->
# stage c on all sites (200 steps; band from stage a) -> stage c leaving out each site (60 steps; band from that fold's stage a).
# Then the D1 report and the fit report. Each fit overwrites its json; re-running repeats the fits.
# Usage: caffeinate -i bash run_s2p_fit.sh          (Mac)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('lprior', 'fits'))") || exit 1
LOG="$O/run.log"; WK=${WORKERS:-3}
SITES="breast cervix colon kidney liver lung pancreas prostate urinary_bladder"
echo "=== start $(date '+%F %T') workers $WK per route; md5:" | tee -a "$LOG"
M="s2p_fit.py ../../pancia_kb/stage2/lprior.py"
md5 -r $M 2>/dev/null | tee -a "$LOG" || md5sum $M | tee -a "$LOG"
route() {
  R=$1; F="$O/$R"
  python s2p_fit.py --route $R --stage a --fold all --steps 300 --workers $WK || return 1
  for S in $SITES; do python s2p_fit.py --route $R --stage a --fold $S --steps 60 --workers $WK --init-from "$F/a_all.json" || return 1; done
  python s2p_fit.py --route $R --stage c --fold all --steps 200 --workers $WK || return 1
  for S in $SITES; do python s2p_fit.py --route $R --stage c --fold $S --steps 60 --workers $WK --band-from "$F/a_$S.json" --init-from "$F/c_all.json" || return 1; done
}
for R in ID OOD; do route $R > "$O/route_$R.log" 2>&1 & done
wait
grep -h "wrote" "$O"/route_*.log | tee -a "$LOG"
python s2p_fit.py --d1 > /dev/null 2>&1
python s2p_fit.py --report | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
