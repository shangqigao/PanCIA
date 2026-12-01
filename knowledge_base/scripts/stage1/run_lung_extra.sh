#!/usr/bin/env bash
# Lung two-dataset probe with an extra MSD lung sample (1 Dec 2026; claude/stage1_final_feature_round_results_2026-12-01.md).
# The design set holds only 4 MSD lung scans (Lung_Tumor_00) vs 36 NSCLC-Radiomics (Lung_Tumor_01). 20 more MSD lung scans outside
# v1 / v2 / v3 (evidence_screen/jobs_lungx.csv, crc32 order) are processed for this probe ONLY (never for training or thresholds).
#   1 step 2g anatomy check        s1_anatomy_g.py --jobs jobs_lungx.csv
#   2 step 4g with --wa            s1_graph_v3.py --jobs jobs_lungx.csv --tag lungx_wa --wa
#   3 candidate features (e2 etc.) s1_augment_candidates.py --stage real --jobs jobs_lungx.csv --design lungx_wa --outdir augment_lungx
#   4 probe                        S1_GRAPH=design_wa.csv s1_lung_dataset_probe.py --extra -> decision_s1/wa_round/lung_dataset_probe_extra.txt
# Resumable. Usage: caffeinate -i bash run_lung_extra.sh   (about 15-30 min)
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/decision_s1/wa_round"; mkdir -p "$O"; LOG="$O/run_lung_extra.log"
step() { echo "=== $(date '+%F %T') $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; local rc=${PIPESTATUS[0]}
         if [ $rc -ne 0 ]; then echo "=== FAILED ($rc): $*" | tee -a "$LOG"; exit $rc; fi; }
F="s1_anatomy_g.py s1_graph_v3.py s1_augment_candidates.py s1_clf_quick.py s1_lung_dataset_probe.py"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
step python s1_anatomy_g.py --jobs jobs_lungx.csv --budget 1e9
step python s1_graph_v3.py --jobs jobs_lungx.csv --tag lungx_wa --wa
step python s1_augment_candidates.py --stage real --jobs jobs_lungx.csv --design lungx_wa --outdir augment_lungx
step env S1_GRAPH=design_wa.csv python s1_lung_dataset_probe.py --extra
echo "=== done $(date '+%F %T'); result: $O/lung_dataset_probe_extra.txt" | tee -a "$LOG"
