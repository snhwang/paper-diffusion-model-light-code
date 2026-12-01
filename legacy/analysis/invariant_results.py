"""Invariant-descriptor results for the model-light paper rebuild.

Reads HCP/invariant_cohort_b1500.csv (full-cohort recompute, original + invariant
descriptors, FNIRT-registered JHU ROIs) and reports the age partial correlations
for the ROTATION-INVARIANT descriptors (the set the paper now reports), across
ROIs, under the SAME covariate adjustment used throughout the suite:

    sex + scanner site + head motion (avg_rel_motion) + eddy outlier fraction.

Both the sex-only and the fully-adjusted partial r are printed so the robustness
shift is visible; the paper reports the fully-adjusted numbers. Also emits the
registration-reproducibility table.

Covariate sources (shared with robustness_motion_site.py / analyze_cdci_d.py):
  HCP/motion_rms_n1379.csv, HCP/eddy_outliers_n1379.csv, AABC demographics (site).

Writes HCP/invariant_results_summary.csv.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import robustness_motion_site as R  # partial_r, load_site, extract_motion

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"

# invariant descriptor set actually reported (band-power SH + integral needlet + R_aniso)
INV = {"R_aniso": "R_aniso", "H_SH": "H_SH_bp", "H_aniso": "H_aniso_bp",
       "CDCI_SH": "CDCI_bp", "PR_aniso": "PR_aniso_bp", "gamma": "gamma_inv"}
ROIS = ["CR_all", "SCR", "ACR", "PCR", "Genu", "Body", "Splenium"]
FULL = ["sexn", "site", "avg_rel_motion", "outlier_frac"]   # sex + site + motion + outliers


def load_covariates(D):
    """Merge site, motion, and outlier fraction onto the cohort (keyed by Subject_ID)."""
    site = R.load_site()[["Subject_ID", "site"]]
    mot = R.extract_motion([], HCP / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    out = pd.read_csv(HCP / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})
    out = out[["Subject_ID", "outlier_frac"]]
    D = D.merge(site, on="Subject_ID", how="left").merge(mot, on="Subject_ID", how="left") \
         .merge(out, on="Subject_ID", how="left")
    return D


def main():
    D = pd.read_csv(HCP / "invariant_cohort_b1500.csv").rename(columns={"age": "Age"})
    D = load_covariates(D)
    have = D.dropna(subset=["site", "avg_rel_motion", "outlier_frac"])
    print(f"Full cohort: n={D.Subject_ID.nunique()}, "
          f"with all covariates={have.Subject_ID.nunique()}, mean reg_q={D.reg_q.mean():.3f}\n")

    print("ROTATION-INVARIANT descriptors, age partial r  (sex-only -> full sex+site+motion+outliers):")
    rows = []
    for roi in ROIS:
        s = D[D.ROI == roi]
        cells = []
        for label, col in INV.items():
            r0, _, _ = R.partial_r(s, col, ["sexn"])
            r1, p1, n1 = R.partial_r(s, col, FULL)
            rows.append({"ROI": roi, "descriptor": label, "col": col,
                         "r_sexonly": r0, "r": r1, "p": p1, "n": n1})
            cells.append(f"{label}={r0:+.3f}/{r1:+.3f}")
        print(f"  {roi:<9} " + "  ".join(cells))
    df = pd.DataFrame(rows)

    print("\nPRIMARIES (fully adjusted; a-priori set R_aniso, H_SH, gamma in CR_all + gamma in SCR):")
    prim = [("R_aniso (CR_all)", "CR_all", "R_aniso"), ("H_SH (CR_all)", "CR_all", "H_SH_bp"),
            ("gamma (CR_all)", "CR_all", "gamma_inv"), ("gamma (SCR)", "SCR", "gamma_inv")]
    for name, roi, col in prim:
        r, p, n = R.partial_r(D[D.ROI == roi], col, FULL)
        print(f"  {name:<18} r={r:+.3f}  p={p:.2e}  n={n}  "
              f"{'PASS' if p < 0.0125 else 'fail'} (Bonferroni 0.05/4)")

    _, q, _, _ = multipletests(df.p.values, method="fdr_bh")
    df["q_bh"] = q
    df.to_csv(HCP / "invariant_results_summary.csv", index=False)
    print(f"\nExploratory grid: {int((q < 0.05).sum())}/{len(df)} descriptor x ROI cells survive BH-FDR q<0.05")

    rc = HCP / "reproducibility_check.csv"
    if rc.exists():
        m = pd.read_csv(rc)
        print(f"\nRegistration reproducibility (two independent registrations, n={len(m)}):")
        for name in ["R_aniso", "H_SH", "gamma_avg", "gamma_inv"]:
            cc = np.corrcoef(m[f"{name}_A"], m[f"{name}_B"])[0, 1]
            print(f"  corr(A,B) {name:<11} = {cc:+.3f}")
    print(f"\nwrote {HCP / 'invariant_results_summary.csv'}")


if __name__ == "__main__":
    main()
