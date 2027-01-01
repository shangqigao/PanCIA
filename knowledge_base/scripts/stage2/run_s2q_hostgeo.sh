#!/bin/bash
# Stage 2, credibility of the outline (27 Dec): geometry of every accepted group relative to its credible host set (s2q_hostgeo.py).
# No image is read. Training scans, three agent settings, two processes (low priority). Resumable: run the same command again.
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2q_hostgeo.sh
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('credibility'))") || exit 1
L="$O/hostgeo.log"; F="s2q_hostgeo.py ../../pancia_kb/stage2/interface_g.py ../../pancia_kb/stage2/host_g.py"
{ echo "=== start $(date '+%F %T')"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
for R in ${ROUTES:-ID}; do
  for P in 0 1; do nice python s2q_hostgeo.py --route $R --part $P --parts 2 > "$O/hostgeo_${R}.part$P.out" 2>&1 & done
  wait
done
echo "=== end $(date '+%F %T')" >> "$L"
