#!/bin/bash
# Run the 5 mm and window variants, then 21_robustness.R.
# Input:
#   output/ (01-07)
# Output: output/*_s5*.tsv, output/robustness_*.tsv, output/robustness_run.log
# Run:    bash 23_robustness_run.sh


PARCEL_SCRIPT=02_extract_parcels.py
P5=output/parcel_ts_s5
LOG=output/robustness_run.log
[ -f "$PARCEL_SCRIPT" ] || { echo "ERROR: $PARCEL_SCRIPT not found; edit PARCEL_SCRIPT at the top"; exit 1; }
exec > >(tee -a "$LOG") 2>&1
echo "==== start $(date)"
set -e
bash 22_smoothing_5mm.sh
for ds in sherlock filmfest; do
    AFNI_OUT=output/afni_preproc_s5 PARCEL_OUT=$P5 python3 "$PARCEL_SCRIPT" $ds
done
R=output
skip() { [ -f "$R/$1" ] && echo "  $1 exists, skipping"; }
skip mechanisms_sherlock_s5.tsv     || python3 07_event_measures.py sherlock --parcel-dir $P5 --tag _s5
skip mechanisms_sherlock_s5_win.tsv || python3 07_event_measures.py sherlock --parcel-dir $P5 --tag _s5 --window 10
skip mechanisms_filmfest_s5.tsv     || python3 07_event_measures.py filmfest --parcel-dir $P5 --tag _s5
skip mechanisms_filmfest_s5_win.tsv || python3 07_event_measures.py filmfest --parcel-dir $P5 --tag _s5 --window 6
echo "==== Louvain on windows, 5 mm ($(date))"
skip integration_sherlock_thr015_s5_win.tsv || \
    OMP_NUM_THREADS=1 python3 04_network_integration.py sherlock --window 10 --jobs 16 --parcel-dir $P5 --tag _s5
skip integration_filmfest_thr015_s5_win.tsv || \
    OMP_NUM_THREADS=1 python3 04_network_integration.py filmfest --window 6 --jobs 15 --parcel-dir $P5 --tag _s5
echo "==== models ($(date))"
Rscript 21_robustness.R
echo "==== all done $(date)"
