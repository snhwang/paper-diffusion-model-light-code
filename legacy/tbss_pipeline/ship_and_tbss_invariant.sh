#!/usr/bin/env bash
# Ship locally-computed native invariant descriptor maps to a Spark and run the TBSS
# skeleton projection + randomise for each, reusing the EXISTING per-subject FA warps
# and skeleton (identical pipeline to the published non-FA metrics).
#
# Two presets (the b1500/b3000 data + warps are split across the two Sparks):
#   b1500 -> dgx1:~/tbss_age_b1500_n1379   maps in HCP/invariant_maps
#   b3000 -> dgx2:~/tbss_age_b3000_n1379   maps in HCP/invariant_maps_b3000
#
# Local maps: <mapdir>/<SID>_<metric>.nii.gz (native FA space). On the Spark they
# become <metric>/<SID>_FA.nii.gz so tbss_non_FA merges them in the SAME order as
# the FA 4D, matching the design matrix. randomise uses the FULL 10-EV design
# (age + sex + site + motion + outliers) to match the paper's requested adjustment.
#
# Usage: bash ship_and_tbss_invariant.sh <b1500|b3000> [ship|project|randomise|all]
set -u
BV="${1:?usage: $0 <b1500|b3000> [stage]}"
STAGE="${2:-all}"
case "$BV" in
  b1500) HOST=dgx1; TBSS=tbss_age_b1500_n1379; LOCAL=HCP/invariant_maps;
         DESIGN=design10.mat; CON=design10_age.con;;
  b3000) HOST=dgx2; TBSS=tbss_age_b3000_n1379; LOCAL=HCP/invariant_maps_b3000;
         DESIGN=design_full/design.mat; CON=design_full/design.con;;
  *) echo "unknown preset $BV"; exit 1;;
esac
METRICS=(gamma_inv H_SH_bp H_aniso_bp CDCI_bp PR_aniso_bp)
echo "[$BV] host=$HOST tbss=$TBSS local=$LOCAL design=$DESIGN"

# canonical subject list = FA origdata basenames (defines membership + merge order)
mapfile -t SUBS < <(ssh "$HOST" "cd ~/$TBSS && ls FA/*_FA_FA.nii.gz | sed 's#FA/##; s#_FA_FA.nii.gz##'")
echo "canonical cohort: ${#SUBS[@]} subjects"

if [[ "$STAGE" == "ship" || "$STAGE" == "all" ]]; then
  for m in "${METRICS[@]}"; do
    miss=0; for s in "${SUBS[@]}"; do [[ -s "$LOCAL/${s}_${m}.nii.gz" ]] || miss=$((miss+1)); done
    echo "[$m] missing local maps: $miss / ${#SUBS[@]}"
    [[ $miss -gt 0 ]] && { echo "  !! not shipping $m until all maps present"; continue; }
    # stream a single tar over ssh, renaming <SID>_<m>.nii.gz -> <SID>_FA.nii.gz in flight
    ( cd "$LOCAL" && tar czf - --transform="s/_${m}\\.nii\\.gz\$/_FA.nii.gz/" *_${m}.nii.gz ) \
      | ssh "$HOST" "mkdir -p ~/$TBSS/$m && tar xzf - -C ~/$TBSS/$m"
    n=$(ssh "$HOST" "ls ~/$TBSS/$m/*_FA.nii.gz 2>/dev/null | wc -l")
    echo "  shipped $m ($n files on $HOST)"
  done
fi

if [[ "$STAGE" == "project" || "$STAGE" == "all" ]]; then
  ssh "$HOST" "cd ~/$TBSS && FSLDIR=\$HOME/fsl; . \$FSLDIR/etc/fslconf/fsl.sh; PATH=\$FSLDIR/share/fsl/bin:\$FSLDIR/bin:\$PATH; export FSLDIR PATH
    for m in ${METRICS[*]}; do
      [ -s stats/all_\${m}_skeletonised.nii.gz ] && { echo \"[\$m] skeletonised present, skip\"; continue; }
      [ -d \$m ] || { echo \"[\$m] no input dir, skip\"; continue; }
      echo \"[\$m] tbss_non_FA \$(date +%H:%M:%S)\"; rm -f stats/all_\$m.nii.gz
      tbss_non_FA \$m > ~/nonfa_\${BV}_\$m.log 2>&1 && echo \"  OK\" || echo \"  FAIL (see ~/nonfa_${BV}_\$m.log)\"
    done" 2>&1 | tail -30
fi

if [[ "$STAGE" == "randomise" || "$STAGE" == "all" ]]; then
  for m in "${METRICS[@]}"; do
    ssh "$HOST" "cd ~/$TBSS && FSLDIR=\$HOME/fsl; . \$FSLDIR/etc/fslconf/fsl.sh; PATH=\$FSLDIR/share/fsl/bin:\$FSLDIR/bin:\$PATH; export FSLDIR PATH
      [ -s stats/all_${m}_skeletonised.nii.gz ] || { echo '[${m}] no skeletonised input, skip'; exit 0; }
      # throttle: hold at <=2 concurrent randomise (each ~25GB on the 1379-subj skeleton; >2 OOMs a 121GB Spark)
      while [ \$(ps -C randomise --no-headers 2>/dev/null | wc -l) -ge 2 ]; do sleep 30; done
      nohup randomise -i stats/all_${m}_skeletonised -o stats/${m}_age -m stats/mean_FA_skeleton_mask -d ${DESIGN} -t ${CON} -n 5000 --T2 > ~/rand_${BV}_${m}.log 2>&1 &
      echo '[${m}] randomise launched PID '\$!"
    sleep 2
  done
fi
