"""Incremental-R^2 model (handoff 3c, refined): does the model-light ORGANIZATION block add
out-of-sample age-prediction accuracy beyond the tensor and the spread?

Per ROI and shell, predict age with:
  base = covariates (sex, site, motion, outlier) + MD + MD^2 + one spread descriptor (H~_1)
  org  = base + organization block: gamma_inv_scale1, gamma_inv_scale2 (position at fine scales)
         + H_scale, H_W (needlet scale distribution).
The block deliberately EXCLUDES H_SH_bp and R_aniso (which are spread) and gamma_inv_scale0
(tensor-fixed). Metric: 10-fold x 5-repeat cross-validated R^2 for age (out-of-sample), reported
as base cvR^2, org cvR^2, and Delta = org - base, with a full-sample nested-F p.

Runs on existing ROI CSVs (no FSL). Writes HCP/incremental_r2_b{shell}.csv.
Usage: python incremental_r2.py   (does both shells)
"""
import os
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, RepeatedKFold
import robustness_motion_site as R

BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Body", "Splenium", "Genu"]
SPREAD = "H_renyi_d_a1_mean"
ORG = ["gamma_inv_scale1", "gamma_inv_scale2", "H_scale_mean", "H_W_mean"]


def load(shell):
    ic = pd.read_csv(BASE / f"invariant_cohort_b{shell}.csv")
    ic["Subject_ID"] = ic.Subject_ID.astype(str)
    ic["age"] = pd.to_numeric(ic["age"], errors="coerce")
    ic["sex_n"] = ic["sexn"].astype(float)
    site = R.load_site()[["Subject_ID", "site"]]; site["Subject_ID"] = site.Subject_ID.astype(str)
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]; mot["Subject_ID"] = mot.Subject_ID.astype(str)
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]; out["Subject_ID"] = out.Subject_ID.astype(str)
    cm = pd.read_csv(BASE / f"cr_metrics_long_b{shell}_n1379.csv")[["Subject_ID", "ROI", "MD_mean", "H_scale_mean", "H_W_mean"]]; cm["Subject_ID"] = cm.Subject_ID.astype(str)
    hs = pd.read_csv(BASE / f"cr_metrics_renyi_d_b{shell}_n1379.csv")[["Subject_ID", "ROI", SPREAD]]; hs["Subject_ID"] = hs.Subject_ID.astype(str)
    return (ic.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID").merge(out, "left", "Subject_ID")
              .merge(cm, "left", ["Subject_ID", "ROI"]).merge(hs, "left", ["Subject_ID", "ROI"]))


def design(s):
    site_d = pd.get_dummies(s["site"], drop_first=True).to_numpy(float)
    mdc = (s.MD_mean - s.MD_mean.mean()).to_numpy()
    base = np.column_stack([s.sex_n, s.avg_rel_motion, s.outlier_frac, mdc, mdc ** 2, s[SPREAD]])
    base = np.column_stack([base, site_d]) if site_d.size else base
    org = np.column_stack([base] + [s[c].to_numpy() for c in ORG])
    return base, org


def cvr2(X, y):
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    return cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()


def nested_F(Xb, Xo, y):
    def rss(X):
        Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(Xc, y, rcond=None); return ((y - Xc @ b) ** 2).sum()
    n = len(y); pb, po = Xb.shape[1], Xo.shape[1]
    rb, ro = rss(Xb), rss(Xo)
    F = ((rb - ro) / (po - pb)) / (ro / (n - po - 1))
    return F, stats.f.sf(F, po - pb, n - po - 1)


def run(shell):
    D = load(shell); rows = []
    print(f"\n{'='*70}\nb={shell}: out-of-sample cvR^2 for age  (10-fold x 5 repeats)")
    print(f"{'ROI':<9}{'base':>8}{'+org':>8}{'Delta':>9}{'nestedF_p':>12}{'n':>7}")
    print("-" * 55)
    for roi in ROIS:
        s = D[D.ROI == roi].dropna(subset=["age", "sex_n", "site", "avg_rel_motion", "outlier_frac",
                                           "MD_mean", SPREAD] + ORG).drop_duplicates("Subject_ID")
        if len(s) < 100:
            continue
        y = s["age"].to_numpy(); Xb, Xo = design(s)
        rb, ro = cvr2(Xb, y), cvr2(Xo, y)
        F, p = nested_F(Xb, Xo, y)
        rows.append(dict(bval=shell, ROI=roi, cvR2_base=rb, cvR2_org=ro, dcvR2=ro - rb, nestedF_p=p, n=len(s)))
        print(f"{roi:<9}{rb:>8.3f}{ro:>8.3f}{ro-rb:>+9.3f}{p:>12.1e}{len(s):>7}")
    pd.DataFrame(rows).to_csv(BASE / f"incremental_r2_b{shell}.csv", index=False)
    print(f"wrote HCP/incremental_r2_b{shell}.csv")


if __name__ == "__main__":
    for sh in (1500, 3000):
        run(sh)
