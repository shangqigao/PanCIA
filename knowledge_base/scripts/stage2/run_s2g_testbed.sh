#!/usr/bin/env bash
# S2 of claude/stage2_interface_g_plan_2026-12-05.md (user 5 Dec: option B = real agent outlines, enlarged to all training scans of the
# five collections with expert organ labels). Serial, resumable (done*.txt); then the beta fit.
#   1 s2g_tb_build8.py 0 <budget>  -> ledger/v8/testbed_host8/host_rows.csv      (~447 scans; about 1-2 h)
#   2 s2g_host_fit.py              -> ledger/v8/testbed/fit_host8.json, fit_host8_report.txt
# Usage: caffeinate -i bash run_s2g_testbed.sh
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/v8/testbed_host8"; mkdir -p "$O"; LOG="$O/run.log"
echo "=== start $(date '+%F %T') md5:" | tee -a "$LOG"
md5 -r s2g_tb_build8.py s2g_host_fit.py 2>/dev/null | tee -a "$LOG" || md5sum s2g_tb_build8.py s2g_host_fit.py | tee -a "$LOG"
python s2g_tb_build8.py 0 1e9 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
[ $rc -ne 0 ] && { echo "=== FAILED build ($rc)" | tee -a "$LOG"; exit $rc; }
python s2g_host_fit.py 2>&1 | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
