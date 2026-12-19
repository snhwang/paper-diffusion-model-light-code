#!/usr/bin/env bash
# Generate standard FSL tbss_fill display maps for the model-light TBSS figures.
# Mirrors make_tbss_fills.sh (jensen-gap / info-theory): for each corrp map we
# (a) restrict it to the relevant skeleton, then (b) run the standard tbss_fill
# to thicken surviving clusters for display. Output is written next to each corrp
# map with "corrp" -> "fill". Reported percentages remain on the undilated
# skeleton in the Python figure scripts; these maps affect display only.
#
# Two figure sets:
#   Primary F34 panels  -- agesex corrp, masked to the FULL mean-FA skeleton
#                          (model-light keeps the primary TBSS on the full skeleton)
#   Beyond-tensor figure -- gamma_rig / hsh_rig, masked to the SCREENED skeleton
#
# Run under WSL:  bash make_modellight_fills.sh
set -u
export FSLDIR=$HOME/fsl
source "$FSLDIR/etc/fslconf/fsl.sh" 2>/dev/null
FM="$FSLDIR/bin/fslmaths"
TF="$FSLDIR/bin/tbss_fill"
FSTATS="$FSLDIR/share/fsl/bin/fslstats"
THR=0.95
D="${DIFFUSION_DIR:-$(cd "$(dirname "$0")/../../../diffusion" && pwd)}"   # the diffusion data folder, a sibling of the code repo

PRIMARY_METRICS=(FA R_aniso H_SH CDCI H_W H_scale gamma_scale1 PR_pos_avg)

fill_one() {  # $1 corrp-prefix (no _tstatN.nii.gz), $2 mask, $3 mean_FA
  local pfx="$1" msk="$2" meanfa="$3" ts corrp fill tmp n
  for ts in 1 2; do
    corrp="${pfx}_tstat${ts}.nii.gz"
    fill="${pfx/corrp/fill}_tstat${ts}.nii.gz"
    if [ ! -f "$corrp" ]; then echo "SKIP (missing) $corrp"; continue; fi
    tmp="${corrp%.nii.gz}_masked_tmp"
    "$FM" "$corrp" -mas "$msk" "$tmp"
    "$TF" "$tmp" "$THR" "$meanfa" "$fill"
    rm -f "${tmp}.nii.gz"
    n=$("$FSTATS" "$fill" -V | awk '{print $1}')
    echo "OK  $(basename "$fill")  filled_voxels=$n"
  done
}

for b in 1500 3000; do
  dd="$D/tbss_age_b${b}_n1379"
  meanfa="$dd/stats/mean_FA.nii.gz"
  full="$dd/stats/mean_FA_skeleton_mask.nii.gz"
  screened="$dd/skeleton_screened_mask.nii.gz"
  echo "=== b=$b : primary F34 panels (full skeleton) ==="
  for m in "${PRIMARY_METRICS[@]}"; do
    fill_one "$dd/stats/${m}_agesex_tfce_corrp" "$full" "$meanfa"
  done
  echo "=== b=$b : beyond-tensor (screened skeleton) ==="
  for pfx in gamma_rig hsh_rig; do
    fill_one "$dd/${pfx}_tfce_corrp" "$screened" "$meanfa"
  done
done
echo "done."
