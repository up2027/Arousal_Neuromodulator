#!/bin/bash
# Preprocess the propofol dataset with AFNI, same pipeline as 01_preprocess_fmri.sh.
# Input:  data/openneuro/ds003171_propofol (OpenNeuro ds003171)
# Output: output/afni_preproc/propofol/<sub>/
# Run:    bash 59_preprocess_propofol.sh propofol [sub-XX ...]

ROOT=data/openneuro
OUTROOT=output/afni_preproc
INCLUDE_RECALL=1
BLUR_FWHM=0
NONLINEAR=0
NTHREADS=8
MIN_FREE_GB=40

DS=${1:-}
if [ -z "$DS" ]; then
    echo "Usage: bash 59_preprocess_propofol.sh propofol [sub-XX ...]"
    exit 1
fi
shift

case "$DS" in
    sherlock) BIDS=$ROOT/ds001132_sherlock; REMOVE=0 ;;
    propofol) BIDS=$ROOT/ds003171_propofol; REMOVE=0 ;;
    filmfest) BIDS=$ROOT/ds004042_filmfest; REMOVE=2 ;;
    *) echo "Unknown dataset '$DS' (use sherlock, filmfest or propofol)"; exit 1 ;;
esac

if [ $# -gt 0 ]; then
    SUBJECTS=("$@")
else
    SUBJECTS=($(cd "$BIDS" && ls -d sub-* | sort))
fi

OUT=$OUTROOT/$DS
WORK=$OUTROOT/work_$DS
LOGS=$OUT/logs
mkdir -p "$OUT" "$WORK" "$LOGS"

export OMP_NUM_THREADS=$NTHREADS
export AFNI_NIFTI_TYPE_WARN=NO

for prog in afni_proc.py tcsh 3dTcat 3dinfo 3dAFNItoNIFTI; do
    if ! command -v $prog >/dev/null 2>&1; then
        echo "ERROR: '$prog' not found. (tcsh missing? -> sudo apt install tcsh)"
        exit 1
    fi
done
if ! @FindAfniDsetPath MNI152_2009_template.nii.gz >/dev/null 2>&1; then
    echo "ERROR: AFNI template MNI152_2009_template.nii.gz not found."
    exit 1
fi

BLOCKS="tcat align tlrc volreg mask scale regress"
BLUROPT=""
if [ "$BLUR_FWHM" != "0" ]; then
    BLOCKS="tcat align tlrc volreg mask blur scale regress"
    BLUROPT="-blur_size $BLUR_FWHM"
fi
NLOPT=""
[ "$NONLINEAR" = "1" ] && NLOPT="-tlrc_NL_warp"

echo "Dataset: $DS   Subjects: ${SUBJECTS[*]}"
echo "Output : $OUT"
echo "Logs   : $LOGS"
echo

for s in "${SUBJECTS[@]}"; do

    if [ -f "$OUT/$s/DONE" ]; then
        echo "[$s] already done, skipping"
        continue
    fi

    free_gb=$(df -BG --output=avail "$OUTROOT" | tail -1 | tr -dc '0-9')
    if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
        echo "STOP: only ${free_gb} GB free (< $MIN_FREE_GB). Free space and re-run."
        exit 1
    fi

    if [ "$DS" = "propofol" ]; then
        TASKS=(task-audioawake_run-01 task-audiolight_run-01 task-audiodeep_run-01 task-audiorecovery_run-01)
    elif [ "$DS" = "sherlock" ]; then
        TASKS=(task-sherlockPart1 task-sherlockPart2)
        [ "$INCLUDE_RECALL" = "1" ] && TASKS+=(task-freerecall)
    else
        TASKS=(task-movie_run-01 task-movie_run-02)
        [ "$INCLUDE_RECALL" = "1" ] && TASKS+=(task-recall_run-01 task-recall_run-02)
    fi

    anat=$BIDS/$s/anat/${s}_T1w.nii.gz
    [ "$DS" = "propofol" ] && anat=$BIDS/$s/anat/${s}_acq-MPRAGE_run-01_T1w.nii.gz
    dsets=(); labels=()
    for t in "${TASKS[@]}"; do
        f=$BIDS/$s/func/${s}_${t}_bold.nii.gz
        if [ -e "$f" ]; then dsets+=("$f"); labels+=("$t"); fi
    done
    if [ ! -e "$anat" ] || [ ${#dsets[@]} -lt 2 ]; then
        echo "[$s] ERROR: T1 or movie runs missing (broken datalad link?). Skipping."
        continue
    fi

    LOG=$LOGS/${s}.log
    echo "[$s] $(date '+%F %T') start: ${labels[*]}   (log: $LOG)"

    rm -rf "$WORK/$s.results" "$WORK/proc.$s"
    cd "$WORK" || exit 1

    afni_proc.py                                                     \
        -subj_id               $s                                    \
        -script                $WORK/proc.$s                         \
        -out_dir               $WORK/$s.results                      \
        -dsets                 "${dsets[@]}"                         \
        -copy_anat             "$anat"                               \
        -anat_has_skull        yes                                   \
        -blocks                $BLOCKS                               \
        -tcat_remove_first_trs $REMOVE                               \
        -align_unifize_epi     local                                 \
        -align_opts_aea        -cost lpc+ZZ -giant_move -check_flip  \
        -tlrc_base             MNI152_2009_template.nii.gz           \
        $NLOPT                                                       \
        -volreg_align_to       MIN_OUTLIER                           \
        -volreg_align_e2a                                            \
        -volreg_tlrc_warp                                            \
        -volreg_warp_dxyz      3                                     \
        -mask_epi_anat         yes                                   \
        -mask_segment_anat     yes                                   \
        -mask_segment_erode    yes                                   \
        $BLUROPT                                                     \
        -regress_motion_per_run                                      \
        -regress_apply_mot_types demean deriv                        \
        -regress_ROI           WMe CSFe                              \
        -regress_ROI_per_run   WMe CSFe                              \
        -regress_bandpass      0.01 99                               \
        -regress_polort        2                                     \
        -html_review_style     basic                                 \
        -execute  > "$LOG" 2>&1

    R=$WORK/$s.results
    errts=$(ls $R/errts.${s}*+tlrc.HEAD 2>/dev/null | head -1)
    if [ -z "$errts" ]; then
        echo "[$s] FAILED - no errts. See the end of $LOG"
        tail -5 "$LOG"
        continue
    fi

    D=$OUT/$s
    mkdir -p "$D"
    errts=${errts%.HEAD}
    printf "task\tn_TR\tfirst_TR_removed\n" > "$D/${s}_runs.tsv"
    start=0
    for i in "${!dsets[@]}"; do
        nt=$(3dinfo -nt "${dsets[$i]}")
        nt=$((nt - REMOVE))
        end=$((start + nt - 1))
        t=${labels[$i]}
        3dTcat -overwrite -prefix "$D/${s}_${t}_errts_MNI3mm.nii.gz" \
               "${errts}[$start..$end]" >> "$LOG" 2>&1
        sed -n "$((start+1)),$((end+1))p" $R/dfile_rall.1D > "$D/${s}_${t}_motion.1D"
        printf "%s\t%s\t%s\n" "$t" "$nt" "$REMOVE" >> "$D/${s}_runs.tsv"
        start=$((end + 1))
    done

    3dAFNItoNIFTI -overwrite -prefix "$D/${s}_mask_MNI3mm.nii.gz" $R/full_mask.${s}+tlrc >> "$LOG" 2>&1
    3dAFNItoNIFTI -overwrite -prefix "$D/${s}_anat_final_MNI.nii.gz" $R/anat_final.${s}+tlrc >> "$LOG" 2>&1
    cp $R/out.ss_review.${s}.txt "$D/" 2>/dev/null
    cp $R/X.xmat.1D "$D/${s}_X.xmat.1D" 2>/dev/null
    [ -d $R/QC_${s} ] && cp -r $R/QC_${s} "$D/"
    cp "$WORK/proc.$s" "$D/"

    rm -rf "$R" "$WORK/proc.$s"
    touch "$D/DONE"
    echo "[$s] $(date '+%F %T') done. Disk used: $(du -sh "$D" | cut -f1)"
done

echo "All requested subjects finished for $DS."
