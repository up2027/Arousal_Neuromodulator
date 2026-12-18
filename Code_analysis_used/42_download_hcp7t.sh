#!/bin/bash
# Download the HCP 7T movie data (fMRI, eye tracking, physiology).
# Input:
#   Human Connectome Project S1200 7T (s3://hcp-openaccess; free HCP account and AWS keys required)
# Output: data/hcp7t/
# Run:    bash 42_download_hcp7t.sh list|test|all


OUT=${HCP_OUT:-$PWD/data/hcp7t}
B=s3://hcp-openaccess/HCP_1200
RUNS="MOVIE1_7T_AP MOVIE2_7T_PA MOVIE3_7T_PA MOVIE4_7T_AP"
mkdir -p "$OUT"; cd "$OUT" || exit 1

get_sub () {
  s=$1
  for r in $RUNS; do
    aws s3 sync --only-show-errors "$B/$s/MNINonLinear/Results/tfMRI_$r/" "$OUT/$s/Results/tfMRI_$r/" \
      --exclude "*" --include "tfMRI_${r}_Atlas_MSMAll_hp2000_clean.dtseries.nii" \
      --include "Movement_Regressors.txt" --include "Movement_RelativeRMS.txt" --include "EVs/*"
    u=$(echo "$r" | sed 's/_7T_/_/')
    aws s3 sync --only-show-errors "$B/$s/unprocessed/7T/tfMRI_$u/LINKED_DATA/" "$OUT/$s/LINKED_DATA/tfMRI_$u/"
  done
  n=$(ls "$OUT/$s"/Results/*/*dtseries.nii 2>/dev/null | wc -l)
  e=$(ls "$OUT/$s"/LINKED_DATA/*/EYETRACKER/*.asc 2>/dev/null | wc -l)
  echo "$(date -u +%H:%M) $s runs $n/4 eyetrack $e/4" | tee -a "$OUT/download_log.txt"
}

case "$1" in
  list)
    aws s3 ls "$B/" | awk '/PRE/ {gsub("/","",$2); print $2}' | grep -E '^[0-9]{6}$' > all_subjects.txt
    echo "$(wc -l < all_subjects.txt) HCP_1200 subjects; checking which have 7T movie runs ..."
    cat all_subjects.txt | xargs -P 16 -I{} sh -c \
      'aws s3 ls '"$B"'/{}/MNINonLinear/Results/tfMRI_MOVIE1_7T_AP/ >/dev/null 2>&1 && echo {}' | sort > subjects_7t.txt
    echo "7T movie viewers: $(wc -l < subjects_7t.txt) (expected about 184) -> $OUT/subjects_7t.txt"
    df -h "$OUT" | tail -1 ;;
  test)
    s=$(head -1 subjects_7t.txt); [ -z "$s" ] && { echo "run 'list' first"; exit 1; }
    get_sub "$s"; du -sh "$OUT/$s"; find "$OUT/$s" -type f | sed "s|$OUT/||" | sort ;;
  all)
    for s in $(cat subjects_7t.txt); do get_sub "$s"; done
    echo "DONE: $(grep -c 'runs 4/4' download_log.txt) viewer-lines with 4 runs"; du -sh "$OUT" ;;
  *) echo "usage: bash 42_download_hcp7t.sh list|test|all" ;;
esac
