#!/usr/bin/env bash
# S5 = H8 of claude/stage2_interface_g_plan_2026-12-05.md: host module on real 2g anatomy and the accepted groups of S0+ (838 scans,
# three settings). Three shards in parallel (SHARD=i/3; resumable through done_s*.txt; up to about 2.5 GB RAM per shard on KiTS grids), then the report.
# Usage: caffeinate -i bash run_s2g_host_validate.sh        (re-run to resume with the SAME NSH; NSH=2 if memory is short)
set -o pipefail
cd "$(dirname "$0")"
L=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.ledger_dir())") || exit 1
O="$L/v8/host_h8"; mkdir -p "$O"; LOG="$O/run.log"; NSH=${NSH:-3}
echo "=== start $(date '+%F %T') shards $NSH md5:" | tee -a "$LOG"
F="s2g_host_validate.py ../../pancia_kb/stage2/host_g.py ../../pancia_kb/stage2/interface_g.py"
md5 -r $F 2>/dev/null | tee -a "$LOG" || md5sum $F | tee -a "$LOG"
for i in $(seq 0 $((NSH-1))); do SHARD=$i/$NSH python s2g_host_validate.py > "$O/shard$i.log" 2>&1 & done
wait
grep -h "Traceback\|Error" "$O"/shard*.log | head -5 | tee -a "$LOG"
python s2g_host_validate.py --report 2>&1 | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
