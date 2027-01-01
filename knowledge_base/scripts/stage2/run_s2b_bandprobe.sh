#!/bin/bash
# Stage-2 stage A: cost of a posterior sweep on real training windows (one scan per site, route ID), full vs band-limited kernel.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2b_bandprobe.sh
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
{ echo "=== start $(date '+%F %T'); md5:"; md5 -r s2b_bandprobe.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py 2>/dev/null || md5sum s2b_bandprobe.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/gibbs.py ../../pancia_kb/stage2/bwin.py; } >> "$O/bandprobe.log"
nice -n 10 python s2b_bandprobe.py --route ID --n-site 1 --max-vox 800000 --pilot 20 2>&1 | tee -a "$O/bandprobe.log"
echo "=== end $(date '+%F %T')" >> "$O/bandprobe.log"
