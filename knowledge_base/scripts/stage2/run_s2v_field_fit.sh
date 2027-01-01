#!/bin/bash
# Stage 2, graph v18 (c), step 3: learn sigma_zeta and ell of the voxel tumour field (isotropic / image structure) by held-out blocks.
# Usage: caffeinate -i bash run_s2v_field_fit.sh        (resumable: run the same command again)   ROUTES="ID" BLOCK=8 ELLS=2.5,5,10,20 by default
# 27 Dec robustness check: BLOCK=16 ELLS=2.5,5,10 caffeinate -i bash run_s2v_field_fit.sh
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
L="$O/vfit.log"; echo "=== start $(date '+%F %T')" >> "$L"
F="s2v_field_fit.py ../../pancia_kb/stage2/fieldV.py ../../pancia_kb/stage2/fieldVp.py ../../pancia_kb/stage2/imgdec.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/bwin.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
for R in ${ROUTES:-ID}; do
  for P in 0 1; do nice python s2v_field_fit.py --route $R --part $P --parts 2 --block ${BLOCK:-8} --ells ${ELLS:-2.5,5,10,20} > "$O/vfit_${R}_b${BLOCK:-8}.part$P.out" 2>&1 & done
  wait
  python s2v_field_fit.py --route $R --block ${BLOCK:-8} --ells ${ELLS:-2.5,5,10,20} --report >> "$L" 2>&1
done
echo "=== end $(date '+%F %T')" >> "$L"
