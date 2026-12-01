"""Analyze the b1500 l=2-vs-l>=4 SH band-power split (bandpower_ge4_b1500.csv).
For each descriptor and ROI: sex-only partial r(desc,age), the identity-consistent partial r
conditioning on covariates + MD + MD^2 + H~_1 (one spread descriptor), and the raw correlation
with the spread H~_1. Answers whether the l>=4 fraction carries independent age signal or is,
like the full H_SH, largely spread. Writes HCP/identity_ge4_b1500.csv.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import sys
import robustness_motion_site as R

BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Body", "Splenium", "Genu"]
DESC = ["E2_frac", "Ege4_frac", "H_SH_bp", "H_SH_ge4", "R_aniso"]
SHELL = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SPREAD = "H_renyi_d_a1_mean"


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(Xc, y, rcond=None); return y - Xc @ b


def load():
    d = pd.read_csv(BASE / f"bandpower_ge4_b{SHELL}.csv")
    d["Subject_ID"] = d.Subject_ID.astype(str)
    d["age"] = pd.to_numeric(d.Age.astype(str).str.replace("90 or older", "90", regex=False).str.split().str[0], errors="coerce")
    d["sex_n"] = (d.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    site = R.load_site()[["Subject_ID", "site"]]; site["Subject_ID"] = site.Subject_ID.astype(str)
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]; mot["Subject_ID"] = mot.Subject_ID.astype(str)
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]; out["Subject_ID"] = out.Subject_ID.astype(str)
    md = pd.read_csv(BASE / f"cr_metrics_long_b{SHELL}_n1379.csv")[["Subject_ID", "ROI", "MD_mean"]]; md["Subject_ID"] = md.Subject_ID.astype(str)
    hs = pd.read_csv(BASE / f"cr_metrics_renyi_d_b{SHELL}_n1379.csv")[["Subject_ID", "ROI", SPREAD]]; hs["Subject_ID"] = hs.Subject_ID.astype(str)
    return (d.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID").merge(out, "left", "Subject_ID")
             .merge(md, "left", ["Subject_ID", "ROI"]).merge(hs, "left", ["Subject_ID", "ROI"]))


def cond(s):
    site_d = pd.get_dummies(s["site"], drop_first=True).to_numpy(float)
    mdc = (s.MD_mean - s.MD_mean.mean()).to_numpy()
    base = np.column_stack([s.sex_n, s.avg_rel_motion, s.outlier_frac, mdc, mdc ** 2, s[SPREAD]])
    return np.column_stack([base, site_d]) if site_d.size else base


def main():
    D = load(); rows = []
    print(f"{'descriptor':<12}{'ROI':<9}{'r|sex':>9}{'r|identity':>12}{'p':>10}{'r_vs_spread':>13}{'n':>7}")
    print("-" * 72)
    for m in DESC:
        for roi in ROIS:
            s = D[D.ROI == roi].dropna(subset=[m, "age", "sex_n", "site", "avg_rel_motion", "outlier_frac", "MD_mean", SPREAD]).drop_duplicates("Subject_ID")
            if len(s) < 50:
                continue
            y, age = s[m].to_numpy(), s["age"].to_numpy()
            r_sex = stats.pearsonr(resid(y, s[["sex_n"]].to_numpy()), resid(age, s[["sex_n"]].to_numpy()))[0]
            X = cond(s); r_id, p_id = stats.pearsonr(resid(y, X), resid(age, X))
            r_sp = stats.pearsonr(y, s[SPREAD].to_numpy())[0]
            rows.append(dict(descriptor=m, ROI=roi, r_sex=r_sex, r_identity=r_id, p_identity=p_id, r_vs_spread=r_sp, n=len(s)))
            print(f"{m:<12}{roi:<9}{r_sex:>+9.3f}{r_id:>+12.3f}{p_id:>10.1e}{r_sp:>+13.3f}{len(s):>7}")
        print()
    pd.DataFrame(rows).to_csv(BASE / f"identity_ge4_b{SHELL}.csv", index=False)
    print(f"wrote HCP/identity_ge4_b{SHELL}.csv")


if __name__ == "__main__":
    main()
