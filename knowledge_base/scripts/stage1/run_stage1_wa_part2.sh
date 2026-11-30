#!/usr/bin/env bash
# Final stage-1 feature round, part 2 (30 Nov 2026; claude/stage1_final_feature_round_plan_2026-11-30.md). DESIGN SET ONLY.
# Run only after the sanity report of part 1 was reviewed. Every script reads graph_v3/design_wa.csv (S1_GRAPH) and writes to
# folders suffixed __design_wa (earlier results untouched).
#   1 nested LOSO validation + LOSO+LOMO: S0 (noproto_nohost_noloc), SW (noloc_w), SA (noloc_a), SWA (noloc_wa)
#   2 lesion-level nested decision for the four sets; 5-fold by scan (seen cancer types, descriptive) for S0 and SWA
#   3 verdict against the pre-stated rule -> decision_s1/wa_round/summary.txt
# Usage: caffeinate -i bash run_stage1_wa_part2.sh   (about 2 h)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/wa_round"; mkdir -p "$O"; LOG="$O/run_part2.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_clf_quick.py s1_clf_validate.py s1_clf_decide.py s1_clf_decide_lesion.py s1_wa_summary.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
S="noproto_nohost_noloc,noloc_w,noloc_a,noloc_wa"
step python s1_clf_validate.py --sets $S --lomo $S
for s in noproto_nohost_noloc noloc_w noloc_a noloc_wa; do step python s1_clf_decide_lesion.py --set $s; done
for s in noproto_nohost_noloc noloc_wa; do step python s1_clf_decide_lesion.py --set $s --cv scan; done
step python s1_wa_summary.py
echo "=== part 2 done $(date '+%F %T'); verdict: $O/summary.txt" | tee -a "$LOG"
