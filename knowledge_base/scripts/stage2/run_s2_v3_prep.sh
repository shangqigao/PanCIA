#!/bin/bash
# Stage 2 (frozen v20) on v3, step 1: label-free preparation and sanity report. No expert label is read.
#   caffeinate -i bash run_s2_v3_prep.sh        (resumable)
# 1 host-relative geometry of the accepted groups (v3 on both routes, the tumour-free scans on route ID)
# 2 inference with the frozen version and the final models, route ID, three outlines (v3 and the tumour-free scans)
# 3 sanity report -> PanCIA_outputs/stage2/v3_read/sanity.txt
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
V=${VERSION:-v20}; export PANCIA_S2_FROZEN=$V; unset PANCIA_CRED_MODEL PANCIA_V3_READ
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('v3_read'))") || exit 1
L="$O/prep.log"; echo "=== start $(date '+%F %T') frozen $V" >> "$L"
F="s2_infer.py s2q_hostgeo.py s2_v3_read.py ../../pancia_kb/stage2/sources.py ../../pancia_kb/stage2/infer.py ../../pancia_kb/stage2/cred.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
for X in "v3 ID" "v3 OOD" "v3tf ID"; do set -- $X
  for P in 0 1; do nice python s2q_hostgeo.py --source $1 --route $2 --part $P --parts 2 > "$O/hostgeo_$1_$2.part$P.out" 2>&1 & done; wait
  echo "--- host-relative geometry $1 $2 $(date '+%F %T')" >> "$L"
done
for SRC in v3 v3tf; do
  for S in "BP+VT" BP VT; do
    for P in 0 1; do nice python s2_infer.py --source $SRC --fit final --route ID --setting $S --samples 8 --part $P --parts 2 > "$O/infer_${SRC}_${S}.part$P.out" 2>&1 & done; wait
    echo "--- inference $SRC $S $(date '+%F %T')" >> "$L"
  done
done
python s2_v3_read.py --sanity 2>&1 | grep -v -i "warn" | tee -a "$L"
echo "=== end $(date '+%F %T')" >> "$L"
