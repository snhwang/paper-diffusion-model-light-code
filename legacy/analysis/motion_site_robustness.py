"""
Motion + site robustness check for the model-light (SH/needlet) age associations.

For each metric x ROI, compare the headline sex-adjusted age partial correlation
    r_sex  = r(metric, age | sex)
against the fully-adjusted
    r_full = r(metric, age | sex, head-motion, imaging-site, eddy-outlier %)
using residualize-both-then-Pearson (site as a 4-level categorical, WashU/UMinn/
MGH/UCLA). Head motion = mean eddy_restricted_movement_rms (rel. first volume).

Prints the pre-specified primaries and the largest |Δr| across the grid, per
shell. Data: HCP/cr_metrics_long_b{bval}_n1379.csv, HCP/motion_rms_n1379.csv,
HCP/AABC2_subjects_*.csv.
"""
import glob
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MODELLIGHT_DATA", BASE.parent))   # HCP/ lives under here
METRICS = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI", "H_W", "H_scale",
           "gamma_avg", "gamma_scale0", "gamma_scale1", "gamma_scale2", "PR_pos_avg"]
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
PRIMARIES = [("R_aniso", "CR_all"), ("H_SH", "CR_all"),
             ("gamma_avg", "CR_all"), ("gamma_avg", "SCR")]

# --- motion + site table (per subject) ---
mot = pd.read_csv(DATA / "HCP" / "motion_rms_n1379.csv")
mot = mot[mot.status == "ok"].copy()
mot["id_event"] = mot.subject_id + "_" + mot.visit
aabc = pd.read_csv(sorted(glob.glob(str(DATA / "HCP" / "AABC2_subjects_*.csv")))[-1], low_memory=False)
mot = mot.merge(aabc[["id_event", "site"]], on="id_event", how="left")
covar = mot[["subject_id", "motion_rms", "pct_outliers", "site"]].dropna()
print(f"motion+site available for {len(covar)} subjects; sites={dict(covar.site.value_counts())}")


def resid(df, y, rhs):
    return smf.ols(f"{y} ~ {rhs}", data=df).fit().resid.to_numpy()


for bval in [1500, 3000]:
    cm = pd.read_csv(DATA / "HCP" / f"cr_metrics_long_b{bval}_n1379.csv")
    cm["sex_n"] = (cm["Sex"].astype(str).str.upper().str[0] == "M").astype(float)
    cm["age"] = pd.to_numeric(cm["Age"].astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
    cm = cm.merge(covar, left_on="Subject_ID", right_on="subject_id", how="inner")
    print(f"\n===== b={bval}  (n merged = {cm.Subject_ID.nunique()}) =====")
    print(f"{'metric':<13}{'ROI':<9}{'r_sex':>8}{'r_full':>8}{'dr':>8}")
    dmax = (0.0, "")
    for m in METRICS:
        col = f"{m}_mean"
        if col not in cm.columns:
            continue
        for roi in ROIS:
            sub = cm[cm.ROI == roi][["Subject_ID", "age", "sex_n", "motion_rms",
                                     "pct_outliers", "site", col]].dropna()
            sub = sub.drop_duplicates("Subject_ID")
            if len(sub) < 40:
                continue
            full = "sex_n + motion_rms + pct_outliers + C(site)"
            rs = stats.pearsonr(resid(sub, "age", "sex_n"), resid(sub, col, "sex_n"))[0]
            rf = stats.pearsonr(resid(sub, "age", full), resid(sub, col, full))[0]
            dr = rf - rs
            if abs(dr) > abs(dmax[0]):
                dmax = (dr, f"{m} x {roi}")
            if (m, roi) in PRIMARIES:
                print(f"{m:<13}{roi:<9}{rs:>+8.3f}{rf:>+8.3f}{dr:>+8.3f}   <- primary")
    print(f"  largest |dr| across all {len(METRICS)}x{len(ROIS)} cells: {dmax[0]:+.3f}  ({dmax[1]})")
