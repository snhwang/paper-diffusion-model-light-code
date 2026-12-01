"""Recompute the model-light TBSS extents on the SCREENED skeleton.

Rationale (matches paper-jensen-gap): TBSS skeleton coverage is age-dependent in
the deep/thin tracts (genu, fornix, internal capsule, cerebral peduncle), and
randomise treats an absent voxel as 0, so dropout can masquerade as an age
effect. The pre-specified tract screen (per-participant coverage >=99.5%,
|r(coverage, age)| < 0.10, >=200 skeleton voxels) excludes those labels. We
reuse the identical EXCLUDE list from build_screened_mask.py because all metrics
share one TBSS registration and one skeleton.

Reports, for every metric and both shells, the percentage of the skeleton with a
TFCE-FWE p<0.05 positive / negative age contrast, on the full skeleton (what the
paper currently reports) and on the screened skeleton (the revised analysis).

Writes HCP/tbss_screened_extents_modellight.csv
"""
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd

BASE = Path(__file__).resolve().parent
JHU = BASE / "atlases" / "JHU-ICBM-labels-1mm.nii.gz"
P_THRESH = 0.95  # FSL stores 1 - p_corr

# identical to build_screened_mask.py (jensen-gap tract screen)
EXCLUDE = {1: "MCP", 2: "PCT", 3: "Genu CC", 6: "Fornix", 7: "CST R", 8: "CST L",
           9: "ML R", 10: "ML L", 15: "CP R", 16: "CP L", 17: "ALIC R", 18: "ALIC L",
           19: "PLIC R", 20: "PLIC L", 37: "Cing(hipp) R", 38: "Cing(hipp) L",
           39: "Fx/ST R", 40: "Fx/ST L"}

METRICS = ["FA", "MD", "AD", "RD", "R_aniso", "H_SH", "H_aniso", "CDCI",
           "H_W", "H_scale", "gamma_avg", "gamma_scale0", "gamma_scale1",
           "gamma_scale2", "PR_pos_avg"]


def main():
    lab = np.asarray(nib.load(str(JHU)).dataobj).astype(int)
    rows = []
    for bval in (1500, 3000):
        stats = BASE / f"tbss_age_b{bval}" / "stats"
        skel = np.asarray(nib.load(str(stats / "mean_FA_skeleton_mask.nii.gz")).dataobj) > 0
        screened = skel & ~np.isin(lab, list(EXCLUDE))
        n_full, n_scr = int(skel.sum()), int(screened.sum())
        print(f"\nb={bval}: skeleton {n_full:,} -> screened {n_scr:,} "
              f"({100*n_scr/n_full:.1f}% retained)")
        print(f"{'metric':<14}{'full +':>8}{'full -':>8}{'scr +':>8}{'scr -':>8}")
        for m in METRICS:
            f1 = stats / f"{m}_age_tfce_corrp_tstat1.nii.gz"
            f2 = stats / f"{m}_age_tfce_corrp_tstat2.nii.gz"
            if not (f1.exists() and f2.exists()):
                continue
            pos = np.asarray(nib.load(str(f1)).dataobj) > P_THRESH
            neg = np.asarray(nib.load(str(f2)).dataobj) > P_THRESH
            r = dict(bval=bval, metric=m, n_skel=n_full, n_screened=n_scr,
                     pos_full=100 * (pos & skel).sum() / n_full,
                     neg_full=100 * (neg & skel).sum() / n_full,
                     pos_scr=100 * (pos & screened).sum() / n_scr,
                     neg_scr=100 * (neg & screened).sum() / n_scr)
            rows.append(r)
            print(f"{m:<14}{r['pos_full']:>7.1f}%{r['neg_full']:>7.1f}%"
                  f"{r['pos_scr']:>7.1f}%{r['neg_scr']:>7.1f}%")
    out = BASE / "HCP" / "tbss_screened_extents_modellight.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
