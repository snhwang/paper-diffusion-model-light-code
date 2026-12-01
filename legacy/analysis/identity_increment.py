"""Identity-consistent beyond-tensor / beyond-spread ROI analysis (cheap tier of the
IDENTITY_HANDOFF plan, no FSL).

The anisotropy/entropy identity (Hwang, Maffie, Kanekar, in prep) shows that FA, GFA,
R_aniso, CV_D, PR_ang and the directional entropies are one "spread" axis. So the old
conditioning set {FA, MD, AD, RD, R_aniso} in incremental_value.py holds the spread twice
and no genuine independent reference. Here we:

  (1) 3b: partial r(descriptor, age) conditioned on the identity-consistent set
      covariates (sex, site, motion, outlier) + MD + MD^2 + ONE spread descriptor (H~_1,
      the normalized Shannon entropy of the directional diffusivities). No MD x spread
      interaction is reported as a finding (per the handoff: with MD^2 in the base it is
      spurious).
  (2) gamma scale-split (3e/3a-needlet): show gamma_inv_scale0 tracks the spread (the
      l<=2 band is fixed by the tensor) while gamma_inv_scale1/2 are independent of it.

Descriptors use the rotation-invariant forms (gamma_inv, H_SH_bp), not the cubature ones.
Reads existing cohort CSVs only. Writes HCP/identity_increment_b{shell}.csv.
Usage: python identity_increment.py
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import robustness_motion_site as R

BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Body", "Splenium", "Genu"]
ORG = ["gamma_inv", "gamma_inv_scale0", "gamma_inv_scale1", "gamma_inv_scale2", "H_SH_bp"]
SPREAD = "H_renyi_d_a1_mean"   # H~_1, the single spread descriptor in the conditioning set


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return y - Xc @ b


def load(shell):
    D = pd.read_csv(BASE / f"invariant_cohort_b{shell}.csv")
    D["age"] = pd.to_numeric(D["age"], errors="coerce")
    D["sex_n"] = D["sexn"].astype(float)
    site = R.load_site()[["Subject_ID", "site"]]
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(
        columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]
    md = pd.read_csv(BASE / f"cr_metrics_long_b{shell}_n1379.csv")[["Subject_ID", "ROI", "MD_mean"]]
    hs = pd.read_csv(BASE / f"cr_metrics_renyi_d_b{shell}_n1379.csv")[["Subject_ID", "ROI", SPREAD]]
    D = (D.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID")
          .merge(out, "left", "Subject_ID")
          .merge(md, "left", ["Subject_ID", "ROI"]).merge(hs, "left", ["Subject_ID", "ROI"]))
    return D


def cond_matrix(s):
    """covariates + MD + MD^2 + H~_1 (centered MD)."""
    site_d = pd.get_dummies(s["site"], drop_first=True).to_numpy(dtype=float)
    mdc = (s["MD_mean"] - s["MD_mean"].mean()).to_numpy()
    base = np.column_stack([s["sex_n"].to_numpy(), s["avg_rel_motion"].to_numpy(),
                            s["outlier_frac"].to_numpy(), mdc, mdc ** 2,
                            s[SPREAD].to_numpy()])
    return np.column_stack([base, site_d]) if site_d.size else base


def run(shell):
    D = load(shell)
    rows = []
    print(f"\n{'='*82}\nb={shell}: partial r(descriptor, age)   [sex only]  vs  [+ MD + MD^2 + H~_1 + covariates]")
    print(f"{'descriptor':<18}{'ROI':<9}{'r|sex':>9}{'r|identity':>12}{'p':>10}{'r_vs_Hspread':>14}{'n':>7}")
    print("-" * 82)
    for m in ORG:
        for roi in ROIS:
            s = D[D.ROI == roi].dropna(subset=[m, "age", "sex_n", "site", "avg_rel_motion",
                                               "outlier_frac", "MD_mean", SPREAD]).drop_duplicates("Subject_ID")
            if len(s) < 50:
                continue
            y, age = s[m].to_numpy(), s["age"].to_numpy()
            r_sex = stats.pearsonr(resid(y, s[["sex_n"]].to_numpy()),
                                   resid(age, s[["sex_n"]].to_numpy()))[0]
            X = cond_matrix(s)
            r_id, p_id = stats.pearsonr(resid(y, X), resid(age, X))
            r_spread = stats.pearsonr(y, s[SPREAD].to_numpy())[0]   # how much D tracks the spread
            rows.append(dict(bval=shell, ROI=roi, descriptor=m, r_sex=r_sex, r_identity=r_id,
                             p_identity=p_id, r_vs_Hspread=r_spread, n=len(s)))
            print(f"{m:<18}{roi:<9}{r_sex:>+9.3f}{r_id:>+12.3f}{p_id:>10.1e}{r_spread:>+14.3f}{len(s):>7}")
        print()
    df = pd.DataFrame(rows)
    df.to_csv(BASE / f"identity_increment_b{shell}.csv", index=False)
    print(f"wrote HCP/identity_increment_b{shell}.csv")
    return df


if __name__ == "__main__":
    for sh in (1500, 3000):
        run(sh)
