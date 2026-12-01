#!/usr/bin/env bash
# Beyond-tensor test for the rotation-invariant descriptors, on a Spark.
# For each invariant metric: residualize the skeletonised metric on the voxelwise
# diffusion tensor [1,FA,MD,AD,RD] (make_resid_tensor.py), then randomise the
# residual under the age design on the usable ("good") skeleton, so any surviving
# age effect is one the tensor scalars cannot account for. Reuses the SAME
# skeleton_good_mask.nii.gz and design as the published beyond-tensor runs.
#
# Usage (run ON the Spark, or via ssh): bash invariant_beyondtensor.sh <b1500|b3000>
# NB: no `set -u` -- sourcing FSL's fslconf/fsl.sh references unset vars and would exit.
BV="${1:?usage: $0 <b1500|b3000>}"
case "$BV" in
  b1500) D=$HOME/tbss_age_b1500_n1379; DESIGN=design10.mat; CON=design10_age.con;;
  b3000) D=$HOME/tbss_age_b3000_n1379; DESIGN=design_full/design.mat; CON=design_full/design.con;;
  *) echo "unknown $BV"; exit 1;;
esac
source ~/fsl/etc/fslconf/fsl.sh 2>/dev/null
export FSLDIR=$HOME/fsl PATH=$HOME/fsl/share/fsl/bin:$HOME/fsl/bin:$PATH
PY=~/diffusion-venv/bin/python
cd "$D"
METRICS=(gamma_inv H_SH_bp H_aniso_bp CDCI_bp PR_aniso_bp)

for M in "${METRICS[@]}"; do
  [ -s stats/all_${M}_skeletonised.nii.gz ] || { echo "[$M] no skeletonised, skip"; continue; }
  [ -s resid_${M}_tensor.nii.gz ] || { echo "[$(date +%H:%M:%S)] residualize $M"; $PY ~/make_resid_tensor.py "$D" "$M"; }
done

for M in "${METRICS[@]}"; do
  [ -s resid_${M}_tensor.nii.gz ] || continue
  [ -s ${M}_bt_tfce_corrp_tstat1.nii.gz ] && { echo "[$M] beyond-tensor done, skip"; continue; }
  while [ "$(ps -C randomise --no-headers 2>/dev/null | wc -l)" -ge 2 ]; do sleep 30; done
  echo "[$(date +%H:%M:%S)] randomise (beyond-tensor) $M"
  nohup randomise -i resid_${M}_tensor.nii.gz -o ${M}_bt -m skeleton_good_mask.nii.gz \
    -d $DESIGN -t $CON -n 5000 -T --seed=1 > ~/bt_${BV}_${M}.log 2>&1 &
  sleep 3
done
echo "beyond-tensor $BV randomise jobs launched $(date +%H:%M:%S)"
