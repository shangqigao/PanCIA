#!/usr/bin/env bash
# Final stage-1 feature round, part 1 (30 Nov 2026; claude/stage1_final_feature_round_plan_2026-11-30.md). DESIGN SET ONLY.
#   1 step 4g with --wa (explanation quantities v_ratio / r_protr / r_rim, appearance relative to the host ring; W stays CT-only)
#     -> graph_v3/design_wa.csv (design_r.csv untouched; resumable: rerun the script to continue)
#   2 sanity report (read BEFORE any classifier result) -> decision_s1/wa_round/sanity.txt
# STOP after part 1: send sanity.txt for review, then run part 2. Usage: caffeinate -i bash run_stage1_wa_part1.sh
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/wa_round"; mkdir -p "$O"; LOG="$O/run_part1.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_graph_v3.py s1_clf_quick.py s1_wa_sanity.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_graph_v3.py --jobs jobs.csv,jobs_v2.csv --tag design_wa --wa
step python s1_wa_sanity.py
echo "=== part 1 done $(date '+%F %T'); review $O/sanity.txt before part 2" | tee -a "$LOG"
