#!/usr/bin/env bash
# Learning curve of the stage-1 classifier (design set only; claude/stage1_learning_curve_plan_2026-12-02.md).
#   1 one-level CV, within-site AUC          s1_learning_curve.py --part auc  (S0, SA x 5-fold by scan, LOSO x 25/50/75/100% x 5 repeats)
#   2 nested decision (lesion misses etc.)  s1_learning_curve.py --part dec
#   3 summary                                s1_learning_curve.py --summary -> decision_s1/learning_curve/report.txt
# Resumable (one row per run). Usage: caffeinate -i bash run_stage1_learning_curve.sh   (about 1 h)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv; unset S1_WEIGHTS
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/learning_curve"; mkdir -p "$O"; LOG="$O/run_learning_curve.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_learning_curve.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_learning_curve.py --part auc --reps 5
step python s1_learning_curve.py --part dec --reps 5
step python s1_learning_curve.py --summary
echo "=== done $(date '+%F %T'); report: $O/report.txt" | tee -a "$LOG"
