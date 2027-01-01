#!/bin/bash
# Stage 2, graph v20: re-fit of the residual field of the posterior (sigma_zeta, ell) with the shifted mean pi~ and kappa (s2v_field_fit2.py).
# Usage: caffeinate -i bash run_s2v_field_fit2.sh        (resumable: run the same command again)   ROUTES="ID" SETTINGS="BP+VT BP VT" BLOCK=16 ELLS=2.5,5 SIGS=0.3,0.5,0.7,0.85,0.95 MEANS=pit by default
# (10 cells per scan and outline version: about one to one and a half hours in all). A scan that is done is not run again, so a wider grid
# (ELLS=2.5,5,10, MEANS=pit,pi) has to be chosen before the first run, or run with another BLOCK, which writes other files.
# One sigma_zeta and one ell are fitted for the three outline versions together (stage 2 is agent-agnostic); the report also shows each version alone.
# Robustness check afterwards, if wanted: BLOCK=8 caffeinate -i bash run_s2v_field_fit2.sh
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
L="$O/vfit2.log"; echo "=== start $(date '+%F %T')" >> "$L"
F="s2v_field_fit2.py ../../pancia_kb/stage2/fieldV.py ../../pancia_kb/stage2/fieldVp.py ../../pancia_kb/stage2/cred.py ../../pancia_kb/stage2/bwin.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
for R in ${ROUTES:-ID}; do
  for S in ${SETTINGS:-BP+VT BP VT}; do
    for P in 0 1; do nice python s2v_field_fit2.py --route $R --setting $S --part $P --parts 2 --block ${BLOCK:-16} --ells ${ELLS:-2.5,5} --sigs ${SIGS:-0.3,0.5,0.7,0.85,0.95} --means ${MEANS:-pit} > "$O/vfit2_${R}_${S}_b${BLOCK:-16}.part$P.out" 2>&1 & done
    wait
    echo "--- route $R setting $S $(date '+%F %T')" >> "$L"; python s2v_field_fit2.py --route $R --block ${BLOCK:-16} --report >> "$L" 2>&1
  done
done
echo "=== end $(date '+%F %T')" >> "$L"
