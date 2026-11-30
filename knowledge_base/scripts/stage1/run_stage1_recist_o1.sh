#!/usr/bin/env bash
# Stage-1 design-set run: RECIST measurability (S0) and O1 bordering features (29 Nov 2026; user-approved plan
# claude/o1_bordering_plan_2026-11-29.md and claude/stage1_decision_rule_plan_2026-11-29.md). DESIGN SET ONLY; jobs_v3.csv never read.
# Step 2g, augmentation and the e2 elongation logLR are unchanged (the logLR depends only on elongation, size band, spacing, truth).
#   1 step 4g with RECIST + O1 features      s1_graph_v3.py --tag design_r
#   2 O1 selection (pre-stated criterion)     s1_o1_select.py --design design_r --old design_g3j --lrdir elong_lr_e2j
#   3 decision exploration (curves, roles)    s1_decision_design.py --design design_r --lrdir elong_lr_e2j --augdir augment_e2j --outdir design_r
#   4 FINAL decisions per group / candidate   s1_decide.py --options auto  (O0 + every O1 option that qualified in step 2)
#     -> decision_s1/decide/<option>/{candidates.csv, groups.csv, params.json, summary.txt}
# Log: decision_s1/run_recist_o1.log ; summary: decision_s1/recist_o1_summary.txt. Usage: caffeinate -i bash run_stage1_recist_o1.sh
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1"; mkdir -p "$O"; LOG="$O/run_recist_o1.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_graph_v3.py s1_graph_v3_eval.py s1_o1_select.py s1_decision_design.py s1_decide.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_graph_v3.py --jobs jobs.csv,jobs_v2.csv --tag design_r
step python s1_o1_select.py --design design_r --old design_g3j --lrdir elong_lr_e2j
step python s1_decision_design.py --design design_r --lrdir elong_lr_e2j --augdir augment_e2j --outdir design_r
step python s1_decide.py --design design_r --lrdir elong_lr_e2j --augdir augment_e2j --options auto
{ echo "Stage-1 RECIST + O1 design-set run, finished $(date '+%F %T')"
  for f in "$O/o1_select/select.txt" "$O"/decide/*/summary.txt "$O/design_r/summary.txt"; do echo; echo "########## $f"; cat "$f"; done
} > "$O/recist_o1_summary.txt" 2>&1
echo "=== done $(date '+%F %T'); summary: $O/recist_o1_summary.txt" | tee -a "$LOG"
