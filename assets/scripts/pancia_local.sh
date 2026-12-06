#!/bin/bash
# Segmentation on a local multi-GPU server (no Slurm). One process per shard, each pinned to one GPU and a fixed set of
# CPU cores, so the machine's CPU use is capped at  (number of shards) x CORES_PER_PROC  cores.
#
# Usage (from the repository root, inside the conda environment of the model, preferably in tmux):
#     bash assets/scripts/pancia_local.sh
# Every setting below can be overridden from the command line, e.g. two models side by side, one GPU each:
#     model=VoxTell          GPUS="0" FIRST_CORE=0  bash assets/scripts/pancia_local.sh
#     model=TotalSegmentator GPUS="1" FIRST_CORE=16 extra_args="--seg_obj organ --ts_fast --ts_threads 8" bash assets/scripts/pancia_local.sh
# DRY_RUN=1 prints the commands without starting them.

# ---------------------------------------------------------------- settings
dataset="${dataset:-CancerVerseMini}"            # CancerVerseMini | MerlinMini | ...
model="${model:-VoxTell}"                        # BiomedParse | VoxTell | TotalSegmentator (activate the matching environment)
radiology="${radiology:-/data/hdd1/PanCancer/CancerVerseMini}"
save_dir="${save_dir:-/data/hdd1/PanCancer/CancerVerseMini_Seg}"
checkpoint_dir="${checkpoint_dir:-/data/hdd1/PanCancer/checkpoints}"
extra_args="${extra_args:-}"                     # TotalSegmentator: "--seg_obj organ --ts_fast --ts_threads 8"; planned VoxTell: "--planner_dir <dir>"

GPUS="${GPUS:-0 1}"                              # GPU indices to use
N_PROC="${N_PROC:-1}"                            # processes per GPU
CORES_PER_PROC="${CORES_PER_PROC:-8}"            # CPU cores per process (hard limit through taskset)
FIRST_CORE="${FIRST_CORE:-0}"                    # first CPU core of this launch; shift it when two launches run together
START="${START:-0}"                              # first image index
END="${END:-}"                                   # stop before this index; empty = all images
DRY_RUN="${DRY_RUN:-0}"
# ----------------------------------------------------------------

set -u
export OMP_NUM_THREADS=$CORES_PER_PROC MKL_NUM_THREADS=$CORES_PER_PROC OPENBLAS_NUM_THREADS=$CORES_PER_PROC NUMEXPR_NUM_THREADS=$CORES_PER_PROC

seg_cmd=(python analysis/a02_tumor_segmentation/m_tumor_segmentation.py
         --model "$model" --radiology "$radiology" --dataset "$dataset" --save_dir "$save_dir"
         --checkpoint_dir "$checkpoint_dir" --skip_exist $extra_args)

if [ -z "$END" ]; then
    if [ -n "${N_IMAGES:-}" ]; then
        END=$N_IMAGES
    else
        END=$("${seg_cmd[@]}" --count_only 2>/dev/null | sed -n 's/^N_IMAGES=//p' | tail -n 1)
    fi
fi
case "$END" in ''|*[!0-9]*) echo "could not count the images; run '${seg_cmd[*]} --count_only' to see the error"; exit 1;; esac

gpus=($GPUS)
n_shards=$(( ${#gpus[@]} * N_PROC ))
total=$(( END - START ))
[ "$total" -gt 0 ] || { echo "nothing to do: START=$START END=$END"; exit 1; }
last_core=$(( FIRST_CORE + n_shards * CORES_PER_PROC - 1 ))
[ "$last_core" -lt "$(getconf _NPROCESSORS_ONLN)" ] || { echo "cores $FIRST_CORE-$last_core requested, the machine has $(getconf _NPROCESSORS_ONLN)"; exit 1; }

stamp=$(date +%Y%m%d_%H%M%S)
mkdir -p logs
echo "$dataset / $model: images $START-$((END - 1)) in $n_shards process(es), GPUs ${gpus[*]}, cores $FIRST_CORE-$last_core"

pids=()
trap 'echo "stopping..."; kill "${pids[@]}" 2>/dev/null; wait; exit 130' INT TERM
for (( i = 0; i < n_shards; i++ )); do
    s=$(( START + total * i / n_shards ))
    e=$(( START + total * (i + 1) / n_shards ))
    gpu=${gpus[$(( i / N_PROC ))]}
    c0=$(( FIRST_CORE + i * CORES_PER_PROC )); c1=$(( c0 + CORES_PER_PROC - 1 ))
    log="logs/local.${dataset}.${model}.${stamp}.shard_${i}.log"
    echo "  shard $i: images $s-$((e - 1)), GPU $gpu, cores $c0-$c1, log $log"
    if [ "$DRY_RUN" = "1" ]; then
        echo "    CUDA_VISIBLE_DEVICES=$gpu taskset -c $c0-$c1 ${seg_cmd[*]} --start $s --end $e"
    else
        CUDA_VISIBLE_DEVICES=$gpu taskset -c "$c0-$c1" "${seg_cmd[@]}" --start "$s" --end "$e" > "$log" 2>&1 &
        pids+=($!)
    fi
done
[ "$DRY_RUN" = "1" ] && exit 0

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ "$fail" = "0" ] && echo "all shards finished" || echo "at least one shard ended with an error; see the logs"
exit $fail
