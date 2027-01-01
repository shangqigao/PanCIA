#!/bin/bash
# Stage-2 stage A (plan v4 §5.3): sigma_e MAP on real training windows, routes ID and OOD in parallel (two processes, low priority).
# b = 0.12, tau_t = 0.3, 2 training scans per site (BP+VT), windows capped at 40 mm. Resumable: rerun the same command after an
# interruption (each route continues from its last checkpoint). Memory guard 7.5 GB per process.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2b_fit_sigma.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r s2b_fit_sigma.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py 2>/dev/null || md5sum s2b_fit_sigma.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py; } >> "$O/sigma_fit.log"
for R in ID OOD; do
  nice -n 10 python s2b_fit_sigma.py --route $R --n-site 2 --cap-mm 40 --se0 0.5 --mem-gb 7.5 > "$O/sigma_fit_$R.out" 2>&1 &
done
wait
echo "=== end $(date '+%F %T')" >> "$O/sigma_fit.log"
tail -n 2 "$O/sigma_fit_ID.log" "$O/sigma_fit_OOD.log" >> "$O/sigma_fit.log"
