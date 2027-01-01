#!/bin/bash
# Stage 2, graph v20, step 2: the inference model (b) on whole windows, false accepted groups included (s2c_eval.py), on the training scans,
# each predicted by a model that did not see it (route ID: fold model without the scan; route OOD: model without the site).
# Usage: caffeinate -i bash run_s2c_eval.sh        (resumable: run the same command again)
# Defaults: ROUTES="ID OOD" SETTINGS="BP+VT BP VT" PER_SITE=0 (all training scans) FIELD=0 (no field samples: they do not change the voxel probabilities)
# e.g. one route only:  ROUTES=ID caffeinate -i bash run_s2c_eval.sh        with field samples for the volume intervals:  FIELD=24 ...
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('credibility'))") || exit 1
L="$O/eval.log"; echo "=== start $(date '+%F %T')" >> "$L"
F="s2c_eval.py s2c_cred_fit.py ../../pancia_kb/stage2/cred.py ../../pancia_kb/stage2/fieldV.py ../../pancia_kb/stage2/bwin.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
# the credibility model is fitted on this machine first (about 2 min): the pickled trees cannot be read across numpy / scikit-learn versions
python s2c_cred_fit.py --final >> "$L" 2>&1 || { echo "s2c_cred_fit.py --final failed, see $L"; exit 1; }
for R in ${ROUTES:-ID OOD}; do
  for S in ${SETTINGS:-BP+VT BP VT}; do
    for P in 0 1; do nice python s2c_eval.py --route $R --setting $S --scans training --per-site ${PER_SITE:-0} --field ${FIELD:-0} --part $P --parts 2 > "$O/eval_${R}_training_${S}.part$P.out" 2>&1 & done
    wait
    echo "--- route $R setting $S $(date '+%F %T')" >> "$L"; python s2c_eval.py --route $R --setting $S --scans training --report >> "$L" 2>&1
  done
done
echo "=== end $(date '+%F %T')" >> "$L"
