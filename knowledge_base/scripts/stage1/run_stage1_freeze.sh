#!/usr/bin/env bash
# Phase A (claude/stage1_freeze_and_v3_plan_2026-12-01.md; approved 1 Dec 2026): freeze S0 and SA. Design set only.
#   1 s1_freeze.py               final models + ID / OOD thresholds from stored out-of-fold scores -> decision_s1/frozen/<S0|SA>/
#   2 s1_apply_frozen.py --selftest   wiring check on 5 design scans (in-sample; not an evaluation)
# Usage: caffeinate -i bash run_stage1_freeze.sh   (a few minutes)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv; unset S1_WEIGHTS
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/frozen"; mkdir -p "$O"; LOG="$O/run_freeze.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_freeze.py s1_apply_frozen.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_freeze.py
step python s1_apply_frozen.py --selftest
echo "=== done $(date '+%F %T'); frozen versions in $O" | tee -a "$LOG"
