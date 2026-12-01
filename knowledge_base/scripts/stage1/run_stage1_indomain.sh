#!/usr/bin/env bash
# In-domain (seen cancer type) stage-1 version, design-set verdict (1 Dec 2026; claude/stage1_indomain_version_plan_2026-12-01.md).
#   1 lesion-level nested decision for SA (noloc_a), 5-fold by scan, on design_wa (S0 and SWA were run on 1 Dec)
#   2 verdict SA vs S0 (D1, D2) -> decision_s1/wa_round/indomain_summary.txt
# Usage: caffeinate -i bash run_stage1_indomain.sh   (about 10 min)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/wa_round"; mkdir -p "$O"; LOG="$O/run_indomain.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_wa_summary.py s1_indomain_summary.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_clf_decide_lesion.py --set noloc_a --cv scan
step python s1_indomain_summary.py
echo "=== done $(date '+%F %T'); verdict: $O/indomain_summary.txt" | tee -a "$LOG"
