#!/usr/bin/env bash
# Phase B1 (claude/stage1_freeze_and_v3_plan_2026-12-01.md; approved 1 Dec 2026): the ONE v3 gate evaluation. Run after
# run_stage1_v3_prep.sh and after its sanity report was reviewed.
#   1 expert lesion map for v3     s1_lesion_map.py --jobs jobs_v3_tumour.csv --od lesions_v3
#   2 gate                         s1_v3_eval.py -> decision_s1/v3_gate/report.txt (refuses to run twice)
# Usage: caffeinate -i bash run_stage1_v3_eval.sh   (about 15-30 min)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv; unset S1_WEIGHTS
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/v3_gate"; mkdir -p "$O"; LOG="$O/run_v3_eval.log"
[ -f "$O/sanity.txt" ] || { echo "run run_stage1_v3_prep.sh first"; exit 1; }
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_lesion_map.py s1_clf_quick.py s1_clf_decide.py s1_clf_decide_lesion.py s1_apply_frozen.py s1_indomain_summary.py s1_v3_eval.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
md5 -r "$L"/decision_s1/frozen/*/model.joblib "$L"/decision_s1/frozen/*/thresholds.json 2>/dev/null | tee -a "$LOG"
step python s1_lesion_map.py --jobs jobs_v3_tumour.csv --od lesions_v3
step python s1_v3_eval.py
echo "=== done $(date '+%F %T'); gate: $O/report.txt" | tee -a "$LOG"
