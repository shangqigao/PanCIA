#!/usr/bin/env bash
# Learned delta prior, P1 data cache (claude/stage2_learned_delta_prior_plan_2026-12-06.md): both routes (ID, OOD), NSH shards each
# (default 3 per route -> 6 processes). Resumable with the SAME NSH. Writes clinical/PanCIA_outputs/stage2/lprior/cache/.
# Usage: caffeinate -i bash run_s2p_build.sh          (Mac)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
trap 'trap - INT TERM; kill 0' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('lprior', 'cache'))") || exit 1
LOG="$O/run.log"; NSH=${NSH:-3}
echo "=== start $(date '+%F %T') shards $NSH per route; md5:" | tee -a "$LOG"
M="s2p_build.py s2g_build.py s2g_validate.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/interface_g.py ../../pancia_kb/stage2/interface.py ../../pancia_kb/stage2/host_g.py"
md5 -r $M 2>/dev/null | tee -a "$LOG" || md5sum $M | tee -a "$LOG"
for R in ID OOD; do
  for i in $(seq 0 $((NSH-1))); do
    SHARD=$i/$NSH nice -n 10 python s2p_build.py --route $R > "$O/shard_${R}_$i.log" 2>&1 &
  done
done
wait
echo "errors: $(cat "$O"/log_*.txt | grep -c $'\terror') (errors are retried by re-running this script)  windows written: $(find "$O" -name '*.npz' | wc -l)" | tee -a "$LOG"
du -sh "$O" | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
