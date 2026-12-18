#!/bin/bash
# Smooth the preprocessed data with a 5 mm kernel (AFNI 3dBlurInMask).
# Input:
#   output/afni_preproc/ (01)
# Output: output/afni_preproc_s5/
# Run:    bash 22_smoothing_5mm.sh [sherlock filmfest]



SRC=output/afni_preproc
DST=output/afni_preproc_s5
PDST=output/parcel_ts_s5
FWHM=5
export OMP_NUM_THREADS=16

DSETS=("$@")
[ ${#DSETS[@]} -eq 0 ] && DSETS=(sherlock filmfest)

command -v 3dBlurInMask >/dev/null || { echo "ERROR: 3dBlurInMask (AFNI) not found"; exit 1; }
mkdir -p "$PDST"
[ -e "$PDST/atlas" ] || ln -s ../parcel_ts/atlas "$PDST/atlas"

for DS in "${DSETS[@]}"; do
    for SD in "$SRC/$DS"/sub-*/; do
        s=$(basename "$SD")
        [ -f "$SD/DONE" ] || { echo "$s: not finished in afni_preproc, skipping"; continue; }
        OD="$DST/$DS/$s"
        [ -f "$OD/DONE" ] && { echo "$DS $s: already done"; continue; }
        mkdir -p "$OD"
        cp "$SD/${s}_runs.tsv" "$SD/${s}_mask_MNI3mm.nii.gz" "$OD/"
        cp "$SD"/${s}_*_motion.1D "$OD/"
        ok=1
        for f in "$SD"/${s}_*_errts_MNI3mm.nii.gz; do
            out="$OD/$(basename "$f")"
            [ -f "$out" ] && continue
            echo "$DS $s: $(basename "$f")"
            3dBlurInMask -input "$f" -mask "$SD/${s}_mask_MNI3mm.nii.gz" -FWHM $FWHM -preserve \
                         -prefix "$out" >/dev/null 2>"$OD/blur.log" || { echo "  FAILED, see $OD/blur.log"; ok=0; }
        done
        [ $ok -eq 1 ] && touch "$OD/DONE"
    done
done
echo "Smoothing finished. Next: 02_extract_parcels.py with AFNI_OUT=$DST PARCEL_OUT=$PDST."
