#!/bin/bash

#SBATCH -A ECI-SL2-GPU
#SBATCH -J radiopath
#SBATCH -o log.%x.job_%j
#SBATCH --nodes=1
#SBATCH --ntasks=1
##SBATCH --cpus-per-task=32
## optional job array: several jobs (one GPU each) share one dataset; set N_JOBS in the segmentation block to the array size
##SBATCH --array=0-1
#SBATCH --time=0-36:00:00
##SBATCH --time=0-00:10:00
##SBATCH -p cclake
##SBATCH -p cclake-himem
#SBATCH -p ampere
#SBATCH --gres=gpu:1
##SBATCH --qos=intr

## activate environment
source ~/.bashrc
# conda activate PanCIA
# conda activate /home/sg2162/rds/hpc-work/miniconda3/Qwen
# conda activate /home/sg2162/rds/hpc-work/miniconda3/voxtell

# conda activate /home/sg2162/rds/hpc-work/miniconda3/nninteractive 
# export NNINTERACTIVE_MODEL_DIR=/home/sg2162/rds/hpc-work/PanCIA/checkpoints/nninteractive_models

conda activate /home/sg2162/rds/hpc-work/miniconda3/totalseg
export TOTALSEG_HOME_DIR=/home/sg2162/rds/hpc-work/PanCIA/checkpoints/TotalSegmentator

export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

export TMPDIR="/home/sg2162/rds/hpc-work/tmp"
export TORCHINDUCTOR_CACHE_DIR="/home/sg2162/rds/hpc-work/torch_cache"
export TRITON_CACHE_DIR="/home/sg2162/rds/hpc-work/triton_cache"

# Force output flushing
export PYTHONUNBUFFERED=1   # if running Python
export SLURM_EXPORT_ENV=ALL
stdbuf -oL -eL echo "Starting job at $(date)"

# python analysis/utilities/m_prepare_biomedparse_TumorSegmentation_dataset.py
# python analysis/utilities/m_compute_lesion_level_statistics.py
# python analysis/utilities/m_prepare_biomedparse_endometriosis_dataset.py
# python analysis/utilities/m_calculate_endometriosis_segmentation_metrics.py
# python analysis/utilities/m_plot_endometriosis_box.py

#----------------Pan-Cancer--------------------
# radiology exclusion and inclusion
# data_dir="/home/sg2162/rds/rds-ge-sow2-imaging-MRNJucHuBik/PanCancer"
# save_dir="/home/sg2162/rds/hpc-work/Experiments/radiomics"

# python analysis/a01_data_preprocessiong/m_inclusion_exclusion.py \
#             --data_dir $data_dir \
#             --dataset CPTAC \
#             --modality radiology \
#             --save_dir $save_dir

# dicom to nifti (save to /parent/to/dataset/dataset_NIFTI)
# series="/home/sg2162/rds/hpc-work/Experiments/radiomics/CPTAC_included_raw_series.json"

# python analysis/a01_data_preprocessiong/m_dicom2nii.py \
#             --series $series \
#             --dataset CPTAC

# pathology exclusion and inclusion
# data_dir="/home/sg2162/rds/rds-ge-sow2-imaging-MRNJucHuBik/PanCancer"
# save_dir="/home/sg2162/rds/hpc-work/Experiments/pathomics"

# python analysis/a01_data_preprocessiong/m_inclusion_exclusion.py \
#             --data_dir $data_dir \
#             --dataset TCGA \
#             --modality pathology \
#             --save_dir $save_dir

# subject exclusion and inclusion
# included_nifti="/home/sg2162/rds/hpc-work/Experiments/radiomics/CPTAC_included_nifti.json"
# included_wsi="/home/sg2162/rds/hpc-work/Experiments/pathomics/CPTAC_included_wsi.json"
# meta_data="/home/sg2162/rds/hpc-work/Experiments/clinical/CPTAC_pathology_has_radiology.csv"
# save_dir="/home/sg2162/rds/hpc-work/Experiments/clinical"

# python analysis/a01_data_preprocessiong/m_sortout_subjects.py \
#             --included_nifti $included_nifti \
#             --included_wsi $included_wsi \
#             --meta_data $meta_data \
#             --dataset CPTAC \
#             --save_dir $save_dir

# pan-cancer segmentation
# radiology="/home/sg2162/rds/hpc-work/Experiments/clinical/TCGA_included_subjects.json"
# save_dir="/home/sg2162/rds/rds-ge-sow2-imaging-MRNJucHuBik/PanCancer/TCGA_Seg"
# srun python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
#             --model BiomedParse \
#             --radiology $radiology \
#             --dataset TCGA \
#             --save_dir $save_dir \
#             --start 3200 \
#             # --end 3200


# if no planner_dir, VoxTell would segment tumor as default
# python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
#             --model VoxTell \
#             --radiology $radiology \
#             --planner_dir "${save_dir}/Planner" \
#             --dataset TCGA \
#             --save_dir $save_dir \
#             --start 3600 \
#             # --end 3600

# python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
#             --seg_obj organ \
#             --model TotalSegmentator \
#             --ts_fast \
#             --ts_threads 8 \
#             --radiology $radiology \
#             --dataset TCGA \
#             --save_dir $save_dir

# R2Seg anatomy segmentation
# radiology="/home/sg2162/rds/rds-ge-sow2-imaging-MRNJucHuBik/PanCancer/R2Seg"
# save_dir="/home/sg2162/rds/rds-ge-sow2-imaging-MRNJucHuBik/PanCancer/R2Seg_Seg"

# ---------------- segmentation: several processes on one GPU, optionally several jobs (4 Dec 2026) ----------------
# To change dataset or model, edit only this block. Each process runs a different range of images (--start / --end);
# an image is processed exactly as in a single-process run, so the outputs are the same.
dataset="CancerVerseMini"                 # MAMAMIA | TCGA | CPTAC | R2Seg | ODELIA | CancerVerseMini | MerlinMini
model="TotalSegmentator"              # BiomedParse | VoxTell | TotalSegmentator  (activate the matching conda environment above)
radiology="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini"
save_dir="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini_Seg"
# extra_args=""                    # e.g. "--seg_obj organ --ts_fast --ts_threads 8"  or  "--planner_dir ${save_dir}/Planner"
extra_args="--seg_obj organ --ts_fast --ts_threads 8" # TotalSegmentator
# extra_args="--planner_dir ${save_dir}/Planner" # Planned VoxTell
N_PROC=1                         # processes on this GPU (BiomedParse ~8 GB each; VoxTell and TotalSegmentator need more: start with 1-2)
N_JOBS=1                         # number of jobs sharing the dataset = size of #SBATCH --array (1 without an array)
USE_SRUN=0                       # 1 = start each process with "srun --overlap" (only if plain python fails with an MPI error)
USE_MPS=1                        # 1 = NVIDIA MPS, so the processes compute on the GPU at the same time instead of taking turns
                                 #     (without it 4 BiomedParse processes were no faster than 1: 4 Dec 2026)

# radiology="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini"
# save_dir="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini_Seg"

seg_cmd=(python analysis/a02_tumor_segmentation/m_tumor_segmentation.py
         --model "$model" --radiology "$radiology" --dataset "$dataset" --save_dir "$save_dir" --skip_exist $extra_args)

# number of images of this dataset (no model is loaded)
TOTAL=$("${seg_cmd[@]}" --count_only | sed -n 's/^N_IMAGES=//p' | tail -1)
if ! [[ "$TOTAL" =~ ^[0-9]+$ ]] || [ "$TOTAL" -eq 0 ]; then
    echo "could not count the images of $dataset: run the command with --count_only to see the error"; exit 1
fi

# range of this job: START / END when given (sbatch --export=ALL,START=0,END=1000 ...), else its share of the array
J=${SLURM_ARRAY_TASK_ID:-0}
if [ "$J" -ge "$N_JOBS" ]; then echo "array index $J but N_JOBS=$N_JOBS: set N_JOBS to the array size"; exit 1; fi
JOB_START=${START:-$(( J * TOTAL / N_JOBS ))}
JOB_END=${END:-$(( (J + 1) * TOTAL / N_JOBS ))}
[ "$JOB_END" -gt "$TOTAL" ] && JOB_END=$TOTAL
LEN=$(( JOB_END - JOB_START ))
[ "$LEN" -lt "$N_PROC" ] && N_PROC=$(( LEN > 0 ? LEN : 1 ))
CPUS=${SLURM_CPUS_PER_TASK:-$N_PROC}
export OMP_NUM_THREADS=$(( CPUS / N_PROC > 0 ? CPUS / N_PROC : 1 ))
export MKL_NUM_THREADS=$OMP_NUM_THREADS
launch=()
[ "$USE_SRUN" = 1 ] && launch=(srun --overlap --ntasks=1 --cpus-per-task=$OMP_NUM_THREADS)
echo "$dataset / $model: $TOTAL images; job $J of $N_JOBS runs $JOB_START to $JOB_END with $N_PROC processes ($OMP_NUM_THREADS CPU threads each)"

# NVIDIA MPS (optional). The pipe folder must be on the node's local disk, not on rds.
if [ "$USE_MPS" = 1 ] && [ "$N_PROC" -gt 1 ]; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_${USER}_${SLURM_JOB_ID:-local}
    export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_${USER}_${SLURM_JOB_ID:-local}
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if command -v nvidia-cuda-mps-control > /dev/null && nvidia-cuda-mps-control -d && sleep 2 \
       && pgrep -u "$USER" -f nvidia-cuda-mps-control > /dev/null; then
        echo "MPS started (nvidia-smi should list the processes as type M+C)"
        trap 'echo quit | nvidia-cuda-mps-control > /dev/null 2>&1' EXIT
    else
        echo "MPS could not be started on this node: running without it (the processes will take turns on the GPU)"
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
fi

pids=()
for i in $(seq 0 $(( N_PROC - 1 ))); do
    s=$(( JOB_START + i * LEN / N_PROC ))
    e=$(( JOB_START + (i + 1) * LEN / N_PROC ))
    shard_log="log.${SLURM_JOB_NAME:-seg}.job_${SLURM_JOB_ID:-local}.shard_${i}"
    echo "  shard $i: images $s to $e -> $shard_log"
    "${launch[@]}" "${seg_cmd[@]}" --start $s --end $e > "$shard_log" 2>&1 &
    pids+=($!)
done
failed=0
for i in "${!pids[@]}"; do
    wait "${pids[$i]}" || { echo "shard $i failed (see its log)"; failed=1; }
done
echo "segmentation finished at $(date); failed=$failed (resubmit to continue: finished images are skipped)"

# python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
#             --model VoxTell \
#             --radiology $radiology \
#             --dataset CancerVerseMini \
#             --save_dir $save_dir \
#             --start 0 \
#             # --end 2000 \
#             # --skip_exist

# python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
#             --seg_obj organ \
#             --model TotalSegmentator \
#             --ts_fast \
#             --ts_threads 8 \
#             --radiology $radiology \
#             --dataset ODELIA \
#             --save_dir $save_dir \
#             # --start 0 \
#             # --end 2000 \

# nnInterative
# python knowledge_base/scripts/interactives3_run_interactive.py \
#             --prompts "${save_dir}/nnInterative/prompts" \
#             --r2seg-root $radiology \
#             --out "${save_dir}/nnInterative/masks"

# extract radiomic features (add srun for BiomedParse)
# radiomics_config="/home/sg2162/rds/hpc-work/PanCIA/configs/feature_extraction/radiomics_extraction.yaml"
# python analysis/a03_feature_extraction/m_radiomics_extraction.py --config_files $radiomics_config

# extract pathomic features
# pathomics_config="/home/sg2162/rds/hpc-work/PanCIA/configs/feature_extraction/pathomics_extraction.yaml"
# python analysis/a03_feature_extraction/m_pathomics_extraction.py --config_files $pathomics_config

# multi-task learning
# multitask_config="/home/sg2162/rds/hpc-work/PanCIA/configs/outcome_prediction/multitask_learning.yaml"
# python analysis/a05_outcome_prediction/m_multitask_learning.py --config_files $multitask_config

# survival analysis
# survival_config="/home/sg2162/rds/hpc-work/PanCIA/configs/outcome_prediction/survival_analysis.yaml"
# python analysis/a05_outcome_prediction/m_survival_analysis.py --config_files $survival_config

# phenotype prediction
# phenotype_config="/home/sg2162/rds/hpc-work/PanCIA/configs/outcome_prediction/phenotype_prediction.yaml"
# python analysis/a05_outcome_prediction/m_phenotype_prediction.py --config_files $phenotype_config

# signature prediction
# signature_config="/home/sg2162/rds/hpc-work/PanCIA/configs/outcome_prediction/signature_prediction.yaml"
# python analysis/a05_outcome_prediction/m_signature_prediction.py --config_files $signature_config