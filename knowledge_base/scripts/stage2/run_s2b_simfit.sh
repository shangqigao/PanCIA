#!/bin/bash
# Stage-2 stage A: simulated recovery of (b, sigma_e), two independent simulated data sets in parallel (no patient data).
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2b_simfit.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r s2b_simfit.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py 2>/dev/null || md5sum s2b_simfit.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py; } >> "$O/simfit.log"
nice -n 10 python s2b_simfit.py --n-win 8 --off 0 --tag A > "$O/simfit_A.out" 2>&1 &
nice -n 10 python s2b_simfit.py --n-win 8 --off 200 --tag B > "$O/simfit_B.out" 2>&1 &
wait
echo "=== end $(date '+%F %T')" >> "$O/simfit.log"
