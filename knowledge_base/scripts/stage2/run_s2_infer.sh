#!/bin/bash
# Stage 2, graph v20: inference (s2_infer.py) after the regression test of its core against the evaluation code (s2_infer_check.py).
# Usage: caffeinate -i bash run_s2_infer.sh        (resumable: a scan with a report is not run again)
# Defaults: ROUTES="ID OOD" SETTINGS="BP+VT BP VT" SCANS=scoring (the 18 scoring scans) FIT=fold SAMPLES=8.   All training scans: SCANS=training
# REDO=1 runs scans that already have a report again and overwrites their files (needed after a change of the model or of the samples)
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('v20'))") || exit 1
L="$O/infer.log"; echo "=== start $(date '+%F %T')" >> "$L"
F="s2_infer.py s2_infer_check.py s2c_eval.py s2c_cred_fit.py ../../pancia_kb/stage2/infer.py ../../pancia_kb/stage2/cred.py ../../pancia_kb/stage2/fieldV.py ../../pancia_kb/stage2/bwin.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
# a frozen version (VERSION, default v20) is used when it exists; nothing is fitted then. Before the freeze the credibility model is fitted here
# (the pickled trees cannot be read across numpy / scikit-learn versions).
V=${VERSION:-v20}; FZD=$(python -c "import sys, os; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(os.path.join(paths.root('outputs'),'stage2','frozen','$V'))")
if [ -f "$FZD/manifest.json" ]; then export PANCIA_S2_FROZEN=$V; unset PANCIA_CRED_MODEL; echo "frozen version $V" >> "$L"
else python s2c_cred_fit.py --final >> "$L" 2>&1 || { echo "s2c_cred_fit.py --final failed, see $L"; exit 1; }; fi
# regression test: the inference core must reproduce the evaluation's scores on the scoring scans
python s2_infer_check.py --route ID --n 18 > "$O/infer_check.out" 2>&1; grep -v -i "warn" "$O/infer_check.out" >> "$L"
grep -q -- "->  IDENTICAL" "$O/infer_check.out" || { echo "regression test failed or did not finish, see $O/infer_check.out"; exit 1; }
for R in ${ROUTES:-ID OOD}; do
  for S in ${SETTINGS:-BP+VT BP VT}; do
    for P in 0 1; do nice python s2_infer.py --route $R --setting $S --scans ${SCANS:-scoring} --fit ${FIT:-fold} --samples ${SAMPLES:-8} ${REDO:+--redo} --part $P --parts 2 > "$O/infer_${R}_${S}.part$P.out" 2>&1 & done
    wait
    echo "--- route $R setting $S $(date '+%F %T')" >> "$L"
  done
done
echo "=== end $(date '+%F %T')" >> "$L"
