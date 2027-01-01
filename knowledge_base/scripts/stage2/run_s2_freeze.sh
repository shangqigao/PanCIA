#!/bin/bash
# Stage 2, graph v20: freeze and self-test. Run ONCE on the Mac:   caffeinate -i bash run_s2_freeze.sh
# 1 freeze (fits the credibility model a last time; refuses when the version exists)   2 regression test with the frozen version
# 3 inference on the 18 scoring scans (route ID, BP+VT) from the frozen folder, compared with the existing outputs in stage2/v20
cd "$(dirname "$0")"
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
V=${VERSION:-v20}
R=$(python -c "import sys, os; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; d=os.path.join(paths.root('outputs'),'stage2','frozen'); os.makedirs(d, exist_ok=True); print(d)") || exit 1
L="$R/freeze_$V.log"; echo "=== start $(date '+%F %T') version $V" >> "$L"
unset PANCIA_S2_FROZEN PANCIA_CRED_MODEL
python s2_freeze.py --version $V 2>&1 | grep -v -i "warn" | tee -a "$L"; [ -f "$R/$V/manifest.json" ] || { echo "not frozen, see $L"; exit 1; }
export PANCIA_S2_FROZEN=$V
python s2_infer_check.py --route ID --n 18 > "$R/${V}_check.out" 2>&1; grep -v -i "warn" "$R/${V}_check.out" | tail -n 3 >> "$L"
grep -q -- "->  IDENTICAL" "$R/${V}_check.out" || { echo "regression test with the frozen version failed, see $R/${V}_check.out"; exit 1; }
for P in 0 1; do nice python s2_infer.py --route ID --setting BP+VT --scans scoring --fit fold --samples 8 --redo --out frozen_selftest_$V --part $P --parts 2 > "$R/${V}_selftest.part$P.out" 2>&1 & done
wait
python s2_freeze.py --version $V --compare v20 frozen_selftest_$V 2>&1 | grep -v -i "warn" | tee -a "$L"
echo "=== end $(date '+%F %T')" >> "$L"
