#!/bin/bash
# Stage 2 (frozen v20) on v3: preparation and read in one unattended run (user, 1 Jan 2027).
#   caffeinate -i bash run_s2_v3_all.sh
# The read starts only if the label-free sanity report ends with "GATE: PASSED" (conditions in s2_v3_read.py --sanity).
# If the gate is not passed nothing of v3's expert labels is read, and the report says why.
cd "$(dirname "$0")"
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('v3_read'))") || exit 1
bash run_s2_v3_prep.sh || { echo "preparation stopped; the read is not started"; exit 1; }
if grep -q "^GATE: PASSED" "$O/sanity.txt" 2>/dev/null; then
  echo "=== gate passed $(date '+%F %T'): the read follows" >> "$O/prep.log"
  bash run_s2_v3_read.sh
else
  echo "=== gate NOT passed $(date '+%F %T'): the read is not started (see $O/sanity.txt)" | tee -a "$O/prep.log"; exit 1
fi
