"""Skeleton-restricted ROI analysis: reconcile the region-level ROI and the
skeleton-level TBSS.

The full ROI averages a descriptor over the whole JHU label (coherent core plus
lower-FA periphery); TBSS samples only the high-FA skeleton core. To make the two
directly comparable, we average each subject's SKELETONISED descriptor (the same
projected data TBSS tests) within the JHU corona-radiata / SCR skeleton mask, giving
a per-subject skeleton-restricted ROI value, and correlate it with age under the
same sex+site+motion+outlier adjustment as the full-ROI analysis.

Inputs (fetched from the Spark): /c/tmp/skelroi/<metric>_<roi>skel.txt (one value per
subject, in the TBSS 4D volume order) and subj_order.txt (that order, as Subject_IDs).

Usage: python skelroi_analysis.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import robustness_motion_site as R

SK = Path(os.environ.get("SKELROI_DIR", "skelroi"))
BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"


def main():
    order = [l.strip() for l in open(SK / "subj_order.txt") if l.strip()]
    # covariates + age from the canonical cohort CSV + shared covariate loaders
    coh = pd.read_csv(BASE / "cr_metrics_long_b1500_n1379.csv")
    coh = coh[coh.ROI == "CR_all"].drop_duplicates("Subject_ID").copy()
    coh["Age"] = pd.to_numeric(coh["Age"].astype(str).str.replace("90 or older", "90", regex=False), errors="coerce")
    coh["sexn"] = (coh.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    site = R.load_site()[["Subject_ID", "site"]]
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]
    cov = coh[["Subject_ID", "Age", "sexn"]].merge(site, on="Subject_ID", how="left") \
        .merge(mot, on="Subject_ID", how="left").merge(out, on="Subject_ID", how="left")
    F = ["sexn", "site", "avg_rel_motion", "outlier_frac"]

    print(f"skeleton-restricted ROI (n order={len(order)}); partial r vs age | sex+site+motion+outliers\n")
    print(f"{'metric':<10}{'ROI':<6}{'skel-restricted r':>18}")
    for roi_tag, roi in [("cr", "CR_all"), ("scr", "SCR")]:
        for m in ["gamma_inv", "H_SH_bp", "R_aniso"]:
            f = SK / f"{m}_{roi_tag}skel.txt"
            if not f.exists():
                continue
            vals = np.loadtxt(f)
            d = pd.DataFrame({"Subject_ID": order, "val": vals}).merge(cov, on="Subject_ID", how="left").dropna(subset=["Age", "val"])
            r, p, n = R.partial_r(d.rename(columns={"val": m}), m, F)
            print(f"{m:<10}{roi:<6}{r:>+12.3f}  p={p:.1e}  n={n}")
        print()


if __name__ == "__main__":
    main()
