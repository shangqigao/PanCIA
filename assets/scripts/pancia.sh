#!/bin/bash

#SBATCH -A ECI-SL2-GPU
#SBATCH -J radiopath
#SBATCH -o log.%x.job_%j
#SBATCH --nodes=1
##SBATCH --cpus-per-task=32
##SBATCH --time=0-36:00:00
#SBATCH --time=0-00:10:00
##SBATCH -p cclake
##SBATCH -p cclake-himem
#SBATCH -p ampere
#SBATCH --gres=gpu:1
#SBATCH --qos=intr

## activate environment
source ~/.bashrc
conda activate PanCIA
# conda activate /home/sg2162/rds/hpc-work/miniconda3/Qwen
# conda activate /home/sg2162/rds/hpc-work/miniconda3/voxtell

# conda activate /home/sg2162/rds/hpc-work/miniconda3/nninteractive 
# export NNINTERACTIVE_MODEL_DIR=/home/sg2162/rds/hpc-work/PanCIA/checkpoints/nninteractive_models

# conda activate /home/sg2162/rds/hpc-work/miniconda3/totalseg
# export TOTALSEG_HOME_DIR=/home/sg2162/rds/hpc-work/PanCIA/checkpoints/TotalSegmentator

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

radiology="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/ODELIA"
save_dir="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/ODELIA_Seg_test"

# radiology="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini"
# save_dir="/home/sg2162/rds/rds-eci-act-storage-UhGfSWGGehw/PanCancer/CancerVerseMini_Seg"

srun python analysis/a02_tumor_segmentation/m_tumor_segmentation.py \
            --model BiomedParse \
            --radiology $radiology \
            --dataset ODELIA \
            --save_dir $save_dir \
            # --start 3300 \
            # --end 3300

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

# Endometrioma segmentation
# radiology="/home/sg2162/rds/hpc-work/EndoMRI_All"
# save_dir="/home/sg2162/rds/hpc-work/EndoMRI_All/segmentations_r3"
# srun python analysis/a02_tumor_segmentation/m_endometrioma_segmentation.py \
#             --radiology $radiology \
#             --dataset EndoMRI_All \
#             --save_dir $save_dir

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