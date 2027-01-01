#!/bin/bash
# Stage 2 (frozen v20) on v3, step 2: THE READ (pre-registered; claude/stage2_v3_reading_rule_preregistration_2027-01-01.md).
# Run once, after the sanity report has been looked at:   caffeinate -i bash run_s2_v3_read.sh
# The expert labels of the 160 held-back scans are read here and nowhere else. An interrupted run can be continued; once
# v3_read/report.txt exists the script refuses to run.
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
V=${VERSION:-v20}; export PANCIA_S2_FROZEN=$V; unset PANCIA_CRED_MODEL
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('v3_read'))") || exit 1
[ -f "$O/report.txt" ] && { echo "$O/report.txt exists: v3 has been read; it is read once"; exit 1; }
[ -f "$O/sanity.txt" ] || { echo "run run_s2_v3_prep.sh first (no sanity report)"; exit 1; }
L="$O/read.log"; echo "=== start $(date '+%F %T') frozen $V" >> "$L"
F="s2c_eval.py s2_v3_read.py ../../pancia_kb/stage2/sources.py ../../pancia_kb/stage2/infer.py ../../pancia_kb/stage2/cred.py"
{ md5 -r $F 2>/dev/null || md5sum $F; } >> "$L"
export PANCIA_V3_READ=1
for R in ID OOD; do
  for S in "BP+VT" BP VT; do
    for P in 0 1; do nice python s2c_eval.py --source v3 --fit final --route $R --setting $S --part $P --parts 2 > "$O/eval_${R}_${S}.part$P.out" 2>&1 & done; wait
    echo "--- evaluation route $R $S $(date '+%F %T')" >> "$L"
  done
done
python s2_v3_read.py --report 2>&1 | grep -v -i "warn" | tee -a "$L"
echo "=== end $(date '+%F %T')" >> "$L"
