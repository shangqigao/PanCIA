#!/usr/bin/env bash
# Imbalance diagnostic (1 Dec 2026; claude/mode_weight_diagnostic_plan_2026-12-01.md): S0 and SA, nested leave-one-site-out and
# nested 5-fold by scan, retrained with mode-equal weights (S1_WEIGHTS=mode) -> clf_decide_lesion_<set>[_cvscan]__design_wa__wmode/;
# then the comparison with the adopted weighting -> decision_s1/wa_round/mode_weight_summary.txt. Diagnostic only.
# Usage: caffeinate -i bash run_stage1_wmode.sh   (about 20 min)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/wa_round"; mkdir -p "$O"; LOG="$O/run_wmode.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_mode_weight_summary.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step env S1_WEIGHTS=mode python s1_clf_decide_lesion.py --set noproto_nohost_noloc --cv site
step env S1_WEIGHTS=mode python s1_clf_decide_lesion.py --set noproto_nohost_noloc --cv scan
step env S1_WEIGHTS=mode python s1_clf_decide_lesion.py --set noloc_a --cv site
step env S1_WEIGHTS=mode python s1_clf_decide_lesion.py --set noloc_a --cv scan
step python s1_mode_weight_summary.py
echo "=== done $(date '+%F %T'); summary: $O/mode_weight_summary.txt" | tee -a "$LOG"
