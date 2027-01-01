#!/bin/bash
# Stage-2 stage A (plan v4 §5.2): band size and cost of the current sampler on real training windows (one scan per site, route ID,
# BP+VT; b = 0.12, tau_t = 0.3). One process, low priority. Writes only sizes and timings.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2b_realprobe.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r s2b_realprobe.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py 2>/dev/null || md5sum s2b_realprobe.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py; } >> "$O/realprobe.log"
nice -n 10 python s2b_realprobe.py --route ID --n-site 1 --max-vox 800000 2>&1 | tee -a "$O/realprobe.log"
echo "=== end $(date '+%F %T')" >> "$O/realprobe.log"
