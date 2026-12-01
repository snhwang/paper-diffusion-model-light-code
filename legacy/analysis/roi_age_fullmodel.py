"""
ROI age analysis, jensen-gap metric set: compare the current unadjusted
Pearson(metric, age) against the full sex-adjusted model
    metric ~ age + age^2 + sex + age*sex.

Per metric x ROI reports:
  n
  r_unadj : Pearson r(metric, age)            [current method, NO sex]
  r_adj   : partial r(metric, age | sex)      [linear, sex-adjusted]
  d_r     : r_adj - r_unadj                   [how much sex adjustment moves it]
  p_age2  : quadratic (acceleration) term p   [from full model]
  p_sex   : sex main-effect p
  p_axs   : age x sex interaction p           [dimorphism]
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from pathlib import Path

import os
import sys
BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MODELLIGHT_DATA", BASE.parent))   # HCP/ lives under here
BVAL = sys.argv[1] if len(sys.argv) > 1 else "1500"
CSV = DATA / "HCP" / f"cr_metrics_long_b{BVAL}_n1379.csv"
METRICS = ["FA_mean", "MD_mean", "AD_mean", "RD_mean",                     # tensor
           "J_dir_mean", "ADC_geo_mean", "ADC_lin_mean",                   # jensen-gap
           "H_ang_norm_mean", "PR_ang_mean", "PR_ang_norm_mean",           # info-theory
           "R_aniso_mean", "H_SH_mean", "H_aniso_mean", "CDCI_mean",       # model-light SH
           "H_W_mean", "H_scale_mean", "gamma_avg_mean",
           "gamma_scale0_mean", "gamma_scale1_mean", "gamma_scale2_mean",
           "PR_pos_avg_mean"]                                              # model-light needlet
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]

df = pd.read_csv(CSV)
df["sex_n"] = (df["Sex"].astype(str).str.upper().str[0] == "M").astype(float)
df["age"] = pd.to_numeric(
    df["Age"].astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return y - Xc @ beta


rows = []
for m in METRICS:
    if m not in df.columns:
        print(f"  (skip {m}: not in b{BVAL} cr_metrics)")
        continue
    for roi in ROIS:
        sub = df[df["ROI"] == roi][["Subject_ID", "age", "sex_n", m]].dropna()
        sub = sub.drop_duplicates("Subject_ID")
        n = len(sub)
        if n < 20:
            continue
        age = sub["age"].to_numpy(float)
        sex = sub["sex_n"].to_numpy(float)
        y = sub[m].to_numpy(float)

        r_un, p_un = stats.pearsonr(age, y)
        ry = resid(y, sex.reshape(-1, 1))
        ra = resid(age, sex.reshape(-1, 1))
        r_adj, p_adj = stats.pearsonr(ra, ry)

        d = pd.DataFrame({"y": y, "age_c": age - age.mean(), "sex_n": sex})
        d["age2"] = d["age_c"] ** 2
        fit = smf.ols("y ~ age_c + age2 + sex_n + age_c:sex_n", data=d).fit()
        p = fit.pvalues
        rows.append(dict(
            metric=m.replace("_mean", ""), roi=roi, n=n,
            r_unadj=round(r_un, 3), r_adj=round(r_adj, 3), d_r=round(r_adj - r_un, 3),
            p_unadj=p_un, p_adj=p_adj,
            p_age2=p.get("age2", np.nan), p_sex=p.get("sex_n", np.nan),
            p_axs=p.get("age_c:sex_n", np.nan),
        ))

out = pd.DataFrame(rows)
fmt = out.copy()
for c in ("p_age2", "p_sex", "p_axs"):
    fmt[c] = out[c].map(lambda v: f"{v:.1e}")
print(fmt.to_string(index=False))
out.to_csv(DATA / "HCP" / f"roi_age_fullmodel_b{BVAL}.csv", index=False)
print(f"\nsaved HCP/roi_age_fullmodel_b{BVAL}.csv")

# headline summary: where does sex adjustment move |r| by >=0.02?
big = out[(out.d_r.abs() >= 0.02)]
print(f"\n|d_r| >= 0.02 in {len(big)}/{len(out)} metric x ROI cells (sex adjustment barely moves the age r elsewhere)")
print(f"age^2 significant (p<0.05) in {(out.p_age2 < 0.05).sum()}/{len(out)} cells")
print(f"age x sex significant (p<0.05) in {(out.p_axs < 0.05).sum()}/{len(out)} cells")
