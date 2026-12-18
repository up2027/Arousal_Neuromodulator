#!/usr/bin/env bash
# Download the datasets with bodily arousal measures.
# Input:
#   NNDb-Teens (OpenNeuro ds008714; pupil, pulse)
#   Emo-FilM (OpenNeuro ds004892; skin conductance, heart rate)
#   Emo-FilM annotations (OpenNeuro ds004872)
# Output: data/openneuro/ds008714_nndbteens, ds004892_emofilm, ds004872_emofilm_annot
# Run:    bash 33_download_bodily_arousal_data.sh [test|all]


set -u
ROOT=data/openneuro
MODE="${1:-all}"
S3="s3://openneuro.org"
A="aws s3 sync --no-sign-request --only-show-errors"
mkdir -p "$ROOT"; cd "$ROOT"

TEENS=ds008714_nndbteens; EMO=ds004892_emofilm; ANN=ds004872_emofilm_annot
if [ "$MODE" = test ]; then TS="sub-04"; ES="sub-S01"; else TS="sub-*"; ES="sub-S*"; fi

echo "=== NNDb-Teens metadata + eye tracking + pulse"
$A "$S3/ds008714" "$TEENS" --exclude "*" \
   --include "*.json" --include "*.tsv" --include "README*" --include "CHANGES" \
   --include "sourcedata/*.txt" --include "sourcedata/*.csv" \
   --include "sourcedata/$TS/*eyelinkraw.asc.gz" --include "sourcedata/$TS/*physioPULS.tsv" \
   --include "derivatives/physio/logs/*" --include "derivatives/group_analysis/*" \
   --exclude "derivatives/freesurfer/*" --exclude "sub-*/ses-*/func/*bold.json"
echo "=== NNDb-Teens AFNI all_runs + regressors (about 2.7 GB per subject)"
$A "$S3/ds008714/derivatives" "$TEENS/derivatives" --exclude "*" \
   --include "$TS/backtothefuture/proc.*" \
   --include "$TS/backtothefuture/*.results.*/all_runs.*+tlrc.*" \
   --include "$TS/backtothefuture/*.results.*/mask_epi_anat.*" \
   --include "$TS/backtothefuture/*.results.*/X.xmat.1D" \
   --include "$TS/backtothefuture/*.results.*/dfile_rall.1D" \
   --include "$TS/backtothefuture/*.results.*/motion_*_enorm.1D" \
   --include "$TS/backtothefuture/*.results.*/censor_*" \
   --include "$TS/backtothefuture/*.results.*/outcount_rall.1D" \
   --include "$TS/backtothefuture/*.results.*/out.ss_review.*"
echo "$TEENS done: $(du -sh "$TEENS" | cut -f1)" | tee -a download_log.txt

echo "=== Emo-FilM metadata, physiology, events"
$A "$S3/ds004892" "$EMO" --exclude "*" \
   --include "*.tsv" --include "*.json" --include "README*" --include "CHANGES" \
   --include "code/*.txt" --include "code/*.xlsx" \
   --include "$ES/ses-*/func/*_physio.tsv.gz" \
   --include "derivatives/physioqc/*.csv" \
   --exclude "derivatives/mriqc/*" --exclude "derivatives/preprocessing/*"
echo "=== Emo-FilM preprocessed MNI data (films only, ~0.3-0.8 GB per film)"
$A "$S3/ds004892/derivatives/preprocessing" "$EMO/derivatives/preprocessing" --exclude "*" \
   --include "$ES/ses-*/func/*space-MNI_desc-ppres_bold.nii.gz" \
   --include "$ES/ses-*/func/*space-MNI_desc-ppres_bold.json" \
   --exclude "*task-Rest*"
echo "$EMO done: $(du -sh "$EMO" | cut -f1)" | tee -a download_log.txt

echo "=== Emo-FilM annotations (consensus + raters)"
$A "$S3/ds004872" "$ANN"
echo "$ANN done: $(du -sh "$ANN" | cut -f1)" | tee -a download_log.txt

echo "=== check"
echo "NNDb all_runs    : $(ls $TEENS/derivatives/sub-*/backtothefuture/*.results.*/all_runs.*+tlrc.BRIK* 2>/dev/null | wc -l)"
echo "NNDb pupil files : $(ls $TEENS/sourcedata/sub-*/ses-001/func/*eyelinkraw.asc.gz 2>/dev/null | wc -l)"
echo "Emo MNI films    : $(ls $EMO/derivatives/preprocessing/sub-S*/ses-*/func/*space-MNI_desc-ppres_bold.nii.gz 2>/dev/null | wc -l)"
echo "Emo physio files : $(ls $EMO/sub-S*/ses-*/func/*_physio.tsv.gz 2>/dev/null | grep -v Rest | wc -l)"
echo "Emo annotations  : $(ls $ANN/derivatives/Annot_*_stim.tsv.gz 2>/dev/null | wc -l)"
echo "download finished"
