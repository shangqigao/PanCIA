#!/bin/bash
# Stage 2, graph v17 (24 Dec): weight of the image evidence as a function of the distance to the accepted outline, inside the field model and
# without the field (s2w_weight.py). 18 scoring scans of the v8 run per route, 13 configurations; routes ID and OOD in parallel (low priority);
# about 1.5 h. Resumable: rerun the same command.
# REF=expert: diagnostic run with the tumour appearance fitted on the expert tumour (an upper bound, not a model); output weight_<route>_expertref.*
# FEAT=I+g2: features = intensity + gradient magnitude at 2 mm instead of the four current ones; output suffix _Ig2
# Usage: cd PanCIA/knowledge_base/scripts/stage2 && caffeinate -i bash run_s2w_weight.sh        (REF=expert caffeinate -i bash run_s2w_weight.sh)
cd "$(dirname "$0")"
# stopping: Ctrl-C (or kill) of this script also stops the python processes it started (background jobs of a script ignore Ctrl-C by themselves)
trap 'kill $(jobs -p) 2>/dev/null; exit 130' INT TERM
O=$(python -c "import sys; sys.path.insert(0,'../..'); from pancia_kb.stage2 import paths; print(paths.out_dir('bfield'))") || exit 1
F="s2w_weight.py s2h_inside.py ../../pancia_kb/stage2/features.py ../../pancia_kb/stage2/fieldS.py ../../pancia_kb/stage2/fieldA.py ../../pancia_kb/stage2/region.py ../../pancia_kb/stage2/bwin.py ../../pancia_kb/stage2/prior.py ../../pancia_kb/stage2/thick.py ../../pancia_kb/stage2/run.py"
REF=${REF:-outline}; FEAT=${FEAT:-base4}; SUF=""; [ "$REF" = expert ] && SUF="_expertref"; [ "$FEAT" = "I+g2" ] && SUF="${SUF}_Ig2"
{ echo "=== start $(date '+%F %T'), tumour reference $REF, features $FEAT; md5:"; md5 -r $F 2>/dev/null || md5sum $F; } >> "$O/weight.log"
for R in ID OOD; do
  nice -n 10 python s2w_weight.py --route $R --tumour-ref $REF --features $FEAT > "$O/weight_$R$SUF.out" 2>&1 &
done
wait
for R in ID OOD; do echo "--- route $R, tumour reference $REF, features $FEAT" >> "$O/weight.log"; cat "$O/weight_$R$SUF.report.txt" >> "$O/weight.log"; done
echo "=== end $(date '+%F %T')" >> "$O/weight.log"
