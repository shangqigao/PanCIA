#!/usr/bin/env bash
# 2 Dec 2026 (user adopted the v4 extension; claude/stage1_v4_extension_results_2026-12-02.md):
#   1 s1_freeze.py (S1_FREEZE_TAG=2)  S0-2 / SA-2 trained once on v1 + v2 + v4; ID / OOD thresholds from the ..._design4_wa runs
#                                      -> decision_s1/frozen/<S0-2|SA-2>/ (S0 / SA are not touched; never overwritten)
#   2 s1_v3_paired.py                  v3, paired with the frozen S0 / SA gate -> decision_s1/v3_gate_ext/report.txt (runs once)
# Needs sklearn 1.5.2 (as the S0 / SA freeze). Usage: caffeinate -i bash run_stage1_freeze2.sh   (about 10 min)
set -o pipefail
cd "$(dirname "$0")"
unset S1_WEIGHTS S1_AUG S1_LESIONS S1_GROUP_PATIENT S1_FREEZE_TAG
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
python -c "import sklearn, sys; v = sklearn.__version__; print('sklearn', v); sys.exit(v != '1.5.2')" || { echo "sklearn 1.5.2 needed"; exit 1; }
O="$L/decision_s1/v3_gate_ext"; mkdir -p "$O"; LOG="$O/run_freeze2.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_freeze.py s1_apply_frozen.py s1_indomain_summary.py s1_v3_eval.py s1_v3_paired.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
if [ -f "$L/decision_s1/frozen/SA-2/model.joblib" ]; then echo "=== frozen S0-2 / SA-2 exist: freeze skipped" | tee -a "$LOG"
else step env S1_FREEZE_TAG=2 S1_GRAPH=design4_wa.csv S1_AUG=augment_d4 S1_LESIONS=lesions_d4 python s1_freeze.py; fi
step env S1_GRAPH=design_wa.csv python s1_v3_paired.py
echo "=== done $(date '+%F %T'); report: $O/report.txt" | tee -a "$LOG"
