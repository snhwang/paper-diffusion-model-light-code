#!/usr/bin/env bash
# Beyond-tensor voxelwise TBSS for the model-light descriptors.
#
# For each descriptor: residualize the skeletonised 4D on the voxelwise diffusion
# tensor [1,FA,MD,AD,RD] (make_resid_tensor.py), then run randomise on the residual
# under the same age design as the primary TBSS. Any age effect that survives is one
# the tensor scalars cannot account for.
#
# Inference runs on the USABLE skeleton (skeleton_good_mask.nii.gz, the subset finite
# in every subject: 68,452 at b=1500, 63,781 at b=3000). Reporting/display is then
# restricted to the SCREENED skeleton (usable minus the tracts that fail the
# coverage/age screen); see screened_skeleton_extents.py and build_beyondtensor_tbss.py.
#
# Design: design10.mat (10 EVs: demeaned age, age^2, sex, age*sex, site/motion nuisance)
#         design10_age.con (contrast 1 = +age, 2 = -age)
# These are the same design files used by the primary randomise (build_design_full.py).
#
# Usage:  dgx_randomise_beyondtensor.sh <bval>
# Needs FSL (randomise) and, per shell, tbss_age_b<bval>_n1379/ containing
#   stats/all_{FA,MD,AD,RD,<descriptor>}_skeletonised.nii.gz, skeleton_good_mask.nii.gz,
#   design10.mat, design10_age.con.
set -euo pipefail

BVAL="${1:?usage: dgx_randomise_beyondtensor.sh <bval>}"
D="$HOME/tbss_age_b${BVAL}_n1379"
PY="${PYTHON:-python}"
HERE="$(cd "$(dirname "$0")" && pwd)"

# (descriptor  ->  randomise output prefix). gamma_avg = tensor-orthogonal needlet
# flagship (per-voxel R^2 ~ 0.04); H_SH = SH information axis (largely tensor-explained).
declare -A PFX=( [gamma_avg]=gamma_rig [H_SH]=hsh_rig )

cd "$D"
for M in "${!PFX[@]}"; do
  echo "[$(date +%H:%M:%S)] residualize $M on the tensor"
  "$PY" "$HERE/make_resid_tensor.py" "$D" "$M"
done
for M in "${!PFX[@]}"; do
  P="${PFX[$M]}"
  echo "[$(date +%H:%M:%S)] randomise $M -> $P (5,000 perms, TFCE, FWE)"
  randomise -i "resid_${M}_tensor.nii.gz" -o "$P" -m skeleton_good_mask.nii.gz \
    -d design10.mat -t design10_age.con -n 5000 -T --seed=1
done
echo "beyond-tensor randomise done (b=$BVAL). Pull {gamma_rig,hsh_rig}_tfce_corrp_tstat{1,2} for the figure."
