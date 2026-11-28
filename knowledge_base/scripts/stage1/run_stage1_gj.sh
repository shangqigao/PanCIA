#!/usr/bin/env bash
# Stage-1 design-set rerun after the G-j fix (28 Nov 2026, user option 1: the g3 node yields to every usable organ territory;
# claude/stage1_workflow.md gap G-j). Step 2g is NOT rerun (g3 files unchanged); 4g and everything downstream are rerun under new
# tags so the previous g3 results stay for comparison. DESIGN SET ONLY; jobs_v3.csv is never read.
#   1 step 4g                       s1_graph_v3.py --tag design_g3j
#   2 check vs g2 (undisputed rows identical; per-site table)   s1_g3_check.py --stage graph --old design --new design_g3j
#   3-5 candidates e2 (real, real_tf, aug)                       --outdir augment_e2j --design design_g3j
#   6 realism   7 elongation logLR   8 decision exploration      -> elong_lr_e2j/, design_e2j/
# Log: decision_s1/run_gj.log ; summary: decision_s1/gj_summary.txt. Usage: caffeinate -i bash run_stage1_gj.sh
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1"; mkdir -p "$O"; LOG="$O/run_gj.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_graph_v3.py s1_graph_v3_eval.py s1_g3_check.py s1_augment_candidates.py s1_augment_realism.py s1_fit_elong_lr.py s1_decision_design.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
J=jobs.csv,jobs_v2.csv
step python s1_graph_v3.py --jobs $J --tag design_g3j
step python s1_g3_check.py --stage graph --old design --new design_g3j
A="--outdir augment_e2j --design design_g3j"
step python s1_augment_candidates.py --stage real $A
step python s1_augment_candidates.py --stage real_tf $A
step python s1_augment_candidates.py --stage aug $A
step python s1_augment_realism.py --augdir augment_e2j
step python s1_fit_elong_lr.py --augdir augment_e2j --outdir elong_lr_e2j --design design_g3j
step python s1_decision_design.py --lrdir elong_lr_e2j --design design_g3j --augdir augment_e2j --outdir design_e2j
{ echo "Stage-1 G-j design-set rerun, finished $(date '+%F %T')"
  for f in "$L/graph_v3/g3_check_graph.txt" "$O/augment_e2j/realism.txt" "$O/elong_lr_e2j/eval.txt" "$O/design_e2j/summary.txt"; do
    echo; echo "########## $f"; cat "$f"; done
} > "$O/gj_summary.txt" 2>&1
echo "=== done $(date '+%F %T'); summary: $O/gj_summary.txt" | tee -a "$LOG"
