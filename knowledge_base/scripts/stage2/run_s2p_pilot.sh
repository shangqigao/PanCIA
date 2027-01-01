#!/usr/bin/env bash
# Pilot of the learned delta prior fit (8 Dec): 5 scans per site, stage a on all sites, 100 steps, batch 8, both routes in parallel
# (3 workers each). Writes stage2/lprior/fits/<route>/a_all_pilot.json and the report. About 30-40 min on the Mac.
# Usage: caffeinate -i bash run_s2p_pilot.sh      lighter: WORKERS=1 ROUTES=ID caffeinate -i bash run_s2p_pilot.sh
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('lprior', 'fits'))") || exit 1
md5 -r s2p_fit.py ../../pancia_kb/stage2/lprior.py 2>/dev/null || md5sum s2p_fit.py ../../pancia_kb/stage2/lprior.py
for R in ${ROUTES:-ID OOD}; do
  nice -n 15 python s2p_fit.py --route $R --stage a --fold all --n-site 5 --steps 100 --batch 8 --workers ${WORKERS:-3} --tag _pilot > "$O/pilot_$R.log" 2>&1 &
done
wait
tail -n 1 "$O"/pilot_*.log
python s2p_fit.py --report
