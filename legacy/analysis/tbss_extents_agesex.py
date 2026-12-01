"""
Recompute the model-light TBSS voxelwise extents from the SEX-ADJUSTED maps.

For each metric, count the fraction of skeleton voxels that are TFCE-significant
(1-p_corr > 0.95, i.e. FWE p < 0.05) for the sex-adjusted +age (tstat1) and
-age (tstat2) contrasts of the full model
    metric ~ age + age^2 + sex + age*sex.

Reports overall %, plus a corona-radiata (CR, JHU labels 23-28) vs. rest split,
matching the numbers quoted in paper-diffusion-model-light revised8.tex.
"""
from pathlib import Path
import numpy as np
import nibabel as nib

P_THRESH = 0.95
BASE = Path(__file__).resolve().parent
CR_LABELS = [23, 24, 25, 26, 27, 28]   # JHU ICBM corona radiata (ant/sup/post x R/L)
JHU = BASE / "atlases" / "JHU-ICBM-labels-1mm.nii.gz"

# metrics referenced in the TBSS text (F34 panel + the ones quoted in prose)
METRICS = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI",
           "gamma_avg", "gamma_scale0", "gamma_scale1", "gamma_scale2",
           "PR_pos_avg", "H_W", "H_scale"]


def pct(arr, region):
    n = region.sum()
    return 100.0 * int(((arr > P_THRESH) & region).sum()) / n if n else float("nan")


for bval in [1500, 3000]:
    stats = BASE / f"tbss_age_b{bval}_n1379" / "stats"
    mask_path = stats / "mean_FA_skeleton_mask.nii.gz"
    if not mask_path.exists():
        print(f"\nb={bval}: no skeleton mask, skipping")
        continue
    skel = nib.load(str(mask_path)).get_fdata() > 0
    jhu = nib.load(str(JHU)).get_fdata()
    if jhu.shape != skel.shape:
        print(f"b={bval}: JHU {jhu.shape} != skel {skel.shape}, skipping CR split")
        cr = np.zeros_like(skel)
    else:
        cr = skel & np.isin(jhu, CR_LABELS)
    rest = skel & ~cr
    print(f"\n=== b={bval}  skeleton={int(skel.sum()):,}  "
          f"CR={int(cr.sum()):,}  rest={int(rest.sum()):,} ===")
    print(f"{'metric':<13} | {'all+':>6} {'all-':>6} | "
          f"{'CR+':>6} {'CR-':>6} | {'rest+':>6} {'rest-':>6}")
    for m in METRICS:
        p1 = stats / f"{m}_agesex_tfce_corrp_tstat1.nii.gz"
        p2 = stats / f"{m}_agesex_tfce_corrp_tstat2.nii.gz"
        if not (p1.exists() and p2.exists()):
            print(f"{m:<13} | missing")
            continue
        a1 = nib.load(str(p1)).get_fdata()
        a2 = nib.load(str(p2)).get_fdata()
        print(f"{m:<13} | {pct(a1,skel):6.1f} {pct(a2,skel):6.1f} | "
              f"{pct(a1,cr):6.1f} {pct(a2,cr):6.1f} | "
              f"{pct(a1,rest):6.1f} {pct(a2,rest):6.1f}")
