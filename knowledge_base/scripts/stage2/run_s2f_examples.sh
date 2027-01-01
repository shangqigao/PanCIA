#!/usr/bin/env bash
# F1 visual check of the label-field model (claude/stage2_field_model_plan_2026-12-06.md) on the three groups already shown with the
# Potts model (cervix MR, kidney CT, liver CT). Fixed mid-grid hyperparameters (NOT fitted; F3 fits them). Held-out fold fits with nu
# refitted without v3 (folds_nov3). Writes stage2/validation_g/examples/<...>__field.{png,npz,json}, next to the Potts versions.
# Usage: caffeinate -i bash run_s2f_examples.sh      (Mac)
# 6 Dec v2: nu fixed at the cell prior, h in a second phase on the support {p >= 0.01}, CG 10 it, F every 5 it (field.py)
set -o pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
export S2F_FIELD='{"sigma_g":2.0,"a_g":2.0,"b_g":0.667,"sigma_h":3.0,"a_h":2.0,"b_h":2.0}'
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('validation_g', 'examples'))") || exit 1
LOG="$O/field_run.log"; echo "=== start $(date '+%F %T') $S2F_FIELD" | tee -a "$LOG"
M="s2g_example.py ../../pancia_kb/stage2/field.py ../../pancia_kb/stage2/run.py ../../pancia_kb/stage2/vb.py"
md5 -r $M 2>/dev/null | tee -a "$LOG" || md5sum $M | tee -a "$LOG"
python s2g_example.py Cervix_Tumor_00 CCTH-A08_MR3_SAG_T2 BP+VT 0 > "$O/field_cervix.log" 2>&1 &
python s2g_example.py Kidney_Tumor_00 case_00197 BP+VT 3 > "$O/field_kidney.log" 2>&1 &
python s2g_example.py Liver_Tumor_00 FLARE23_0994 BP+VT 14 > "$O/field_liver.log" 2>&1 &
wait
tail -n 2 "$O"/field_*.log | tee -a "$LOG"
echo "=== done $(date '+%F %T')" | tee -a "$LOG"
