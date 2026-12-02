#!/usr/bin/env bash
# Overnight run (user, 2 Dec 2026): learning curve + v4 extension, prepared together; v3 is NOT used anywhere here.
#   A learning curve (design set)                          s1_learning_curve.py --part auc / dec / --summary
#   B v4 draw and preparation (training extension)         s1_make_jobs_v4.py; 2g; 4g --wa; candidate features; expert lesion map
#   C extended design set v1 + v2 + v4                     s1_extend_build.py
#   D nested decisions S0 / SA x 5-fold / LOSO on it       s1_clf_decide_lesion.py (S1_GRAPH=design4_wa.csv, S1_AUG=augment_d4,
#                                                          S1_LESIONS=lesions_d4, S1_GROUP_PATIENT=1)
#   E comparison on the original 340 scans                 s1_extend_compare.py -> decision_s1/extension_v4/compare.txt
# Whether an extended version is adopted (new freeze, then v3) is decided by the user from the learning curve
# (claude/stage1_training_size_decision_2026-12-01.md); nothing here freezes or touches v3. Resumable.
# Usage: caffeinate -i bash run_stage1_overnight.sh   (about 7-9 h)
set -o pipefail
cd "$(dirname "$0")"
unset S1_WEIGHTS S1_AUG S1_LESIONS S1_GROUP_PATIENT
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/extension_v4"; mkdir -p "$O" "$L/decision_s1/learning_curve"; LOG="$O/run_overnight.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
soft() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc), continuing: $*" | tee -a "$LOG"; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_learning_curve.py s1_make_jobs_v4.py s1_anatomy_g.py s1_graph_v3.py s1_augment_candidates.py s1_lesion_map.py s1_extend_build.py s1_extend_compare.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
# A learning curve (design set only)
soft env S1_GRAPH=design_wa.csv python s1_learning_curve.py --part auc --reps 5
soft env S1_GRAPH=design_wa.csv python s1_learning_curve.py --part dec --reps 5
soft env S1_GRAPH=design_wa.csv python s1_learning_curve.py --summary
# B v4
[ -f "$L/evidence_screen/jobs_v4.csv" ] || step python s1_make_jobs_v4.py
step python s1_anatomy_g.py --jobs jobs_v4.csv --budget 1e9
step python s1_graph_v3.py --jobs jobs_v4.csv --tag v4_wa --wa
step python s1_augment_candidates.py --stage real --jobs jobs_v4.csv --design v4_wa --outdir augment_v4
step python s1_lesion_map.py --jobs jobs_v4.csv --od lesions_v4
# C extended design set
step python s1_extend_build.py
# D nested decisions on v1 + v2 + v4
E="env S1_GRAPH=design4_wa.csv S1_AUG=augment_d4 S1_LESIONS=lesions_d4 S1_GROUP_PATIENT=1"
step $E python s1_clf_decide_lesion.py --set noproto_nohost_noloc --cv scan
step $E python s1_clf_decide_lesion.py --set noloc_a --cv scan
step $E python s1_clf_decide_lesion.py --set noproto_nohost_noloc --cv site
step $E python s1_clf_decide_lesion.py --set noloc_a --cv site
# E comparison
step python s1_extend_compare.py
echo "=== done $(date '+%F %T'); learning curve: $L/decision_s1/learning_curve/report.txt; extension: $O/compare.txt" | tee -a "$LOG"
