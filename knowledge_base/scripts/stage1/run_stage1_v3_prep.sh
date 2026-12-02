#!/usr/bin/env bash
# Phase B0 (claude/stage1_freeze_and_v3_plan_2026-12-01.md; approved 1 Dec 2026): prepare the held-back v3 sample. Run AFTER
# run_stage1_freeze.sh. No decision is made here; expert labels enter only the truth columns of step 4g (evaluation only).
#   1 jobs_v3_tumour.csv (the 160 tumour scans of jobs_v3.csv; the tumour-free reference is reused from the design set)
#   2 step 2g g3 on the disputed v3 scans that are still g2 (gap G-k)   s1_anatomy_g.py --jobs jobs_v3.csv --g3_contradiction
#   3 step 4g with --wa                                               s1_graph_v3.py --jobs jobs_v3_tumour.csv --tag v3_wa --wa
#   4 candidate features                                              s1_augment_candidates.py --stage real ... --outdir augment_v3
#   5 sanity (read before the gate)                                   s1_v3_eval.py --sanity -> decision_s1/v3_gate/sanity.txt
# Resumable. Usage: caffeinate -i bash run_stage1_v3_prep.sh   (about 2-3 h)
set -o pipefail
cd "$(dirname "$0")"
export S1_GRAPH=design_wa.csv; unset S1_WEIGHTS
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
[ -f "$L/decision_s1/frozen/S0/manifest.json" ] && [ -f "$L/decision_s1/frozen/SA/manifest.json" ] || { echo "run run_stage1_freeze.sh first"; exit 1; }
O="$L/decision_s1/v3_gate"; mkdir -p "$O"; LOG="$O/run_v3_prep.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_anatomy_g.py s1_graph_v3.py s1_augment_candidates.py s1_clf_quick.py s1_v3_eval.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_v3_eval.py --make_jobs
step python s1_anatomy_g.py --jobs jobs_v3.csv --g3_contradiction --budget 1e9
step python s1_graph_v3.py --jobs jobs_v3_tumour.csv --tag v3_wa --wa
step python s1_augment_candidates.py --stage real --jobs jobs_v3_tumour.csv --design v3_wa --outdir augment_v3
step python s1_v3_eval.py --sanity
echo "=== done $(date '+%F %T'); read $O/sanity.txt before the gate (run_stage1_v3_eval.sh)" | tee -a "$LOG"
