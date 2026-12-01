"""Beyond-tensor ROI analysis (skeleton-restricted, CSV-reproducible part).

This reproduces the region-of-interest side of the manuscript's beyond-tensor
test: for each descriptor and region, the sex-adjusted age partial correlation
before and after additionally conditioning on the established rotation-invariant
and tensor features {FA, MD, AD, RD, R_aniso (= GFA^2, the anisotropic power)}.
A descriptor that keeps a substantial partial correlation after that adjustment
carries age information the tensor and the anisotropic power do not.

Regions are the JHU labels intersected with the TBSS white-matter skeleton (the
tract core), read from cr_metrics_long_b{bval}_skel.csv. The skeleton core is the
reliable subset: registration error and motion sensitivity are largest at the
tract periphery and both grow with age, which is why the whole-label native-space
ROI understates the needlet signal (see the manuscript's reliability rationale).

The full voxelwise / whole-tract version of the beyond-tensor test, which also
reports the per-voxel tensor R^2 and the residual spatial coherence that
distinguish the tensor-orthogonal needlet descriptors from tensor-derived ADCs
(manuscript Table, "Age effects beyond the tensor"), operates on registered image
volumes and lives in ../tbss_pipeline/roi_beyondtensor.py. It cannot be
reproduced from these ROI-mean CSVs; its reference output is shipped in
reference_outputs/beyondtensor_roi_wholetract.csv.

Data root: MODELLIGHT_DATA (default: current directory).
    HCP/cr_metrics_long_b{1500,3000}_skel.csv
90+ coded as 90 (N = 1,379). Partial r = residualize-both-then-Pearson.

Usage:
    MODELLIGHT_DATA=/path/to/analysis_tree  python analysis/beyondtensor_roi.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"

ESTAB = ["sexn", "FA_mean", "MD_mean", "AD_mean", "RD_mean", "R_aniso_mean"]
NEW = ["H_SH", "CDCI", "H_W", "H_scale", "gamma_avg", "gamma_scale0",
       "gamma_scale1", "gamma_scale2", "PR_pos_avg"]
# regions classified by the pre-specified coverage screen used voxelwise:
#   pass = fully passed (coverage >=99.5%, |r(cov,age)|<0.10, >=200 voxels)
#   retained = not excluded but not fully passing; excluded = failed the screen
SCREEN = {"SCR": "pass", "PCR": "pass", "Body": "pass", "slf": "pass",
          "ptr": "pass", "ss": "pass", "CR_all": "retained", "ACR": "retained",
          "Splenium": "retained", "Genu": "excluded"}
ROIS = list(SCREEN)


def clean_age(s):
    return pd.to_numeric(s.astype(str).str.split().str[0].str.rstrip("+"),
                         errors="coerce")


def sexn(s):
    return (s.astype(str).str.upper().str[0] == "M").astype(float)


def resid(y, X):
    Xc = np.column_stack([np.ones(len(X)), X])
    b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    return y - Xc @ b


def load(bval):
    df = pd.read_csv(HCP / f"cr_metrics_long_b{bval}_skel.csv")
    df["age"] = clean_age(df["Age"])
    df["sexn"] = sexn(df["Sex"])
    return df


def main():
    all_rows = []
    for bval in (1500, 3000):
        df = load(bval)
        print(f"\n{'='*70}\nb={bval}  (JHU label INTERSECT TBSS skeleton, the tract core)")
        print(f"{'descriptor':<13}{'ROI':<9}{'screen':<9}{'r|sex':>8}{'r|estab':>9}{'p|estab':>10}{'n':>7}")
        print("-" * 65)
        for roi in ROIS:
            s0 = df[df.ROI == roi]
            for m in NEW:
                col = f"{m}_mean"
                if col not in s0.columns:
                    continue
                s = s0[["Subject_ID", col, "age"] + ESTAB].dropna().drop_duplicates("Subject_ID")
                if len(s) < 50:
                    continue
                y, age = s[col].to_numpy(), s["age"].to_numpy()
                r_sex = stats.pearsonr(resid(y, s[["sexn"]].to_numpy()),
                                       resid(age, s[["sexn"]].to_numpy()))[0]
                r_e, p_e = stats.pearsonr(resid(y, s[ESTAB].to_numpy()),
                                          resid(age, s[ESTAB].to_numpy()))
                surv = abs(r_e) >= 0.15 and p_e < 1e-3
                all_rows.append(dict(bval=bval, ROI=roi, screen=SCREEN[roi],
                                     descriptor=m, r_sex=r_sex, r_estab=r_e,
                                     p_estab=p_e, n=len(s), survives=surv))
                print(f"{m:<13}{roi:<9}{SCREEN[roi]:<9}{r_sex:>+8.3f}{r_e:>+9.3f}"
                      f"{p_e:>10.1e}{len(s):>7}{'  <-- survives' if surv else ''}")
            print()

    d = pd.DataFrame(all_rows)
    print("Survival count (|r|estab| >= 0.15 and p < 1e-3), screen-passing tracts:")
    print(d[d.screen == "pass"].groupby("bval").survives.agg(["sum", "count"]))
    print("\nr|sex   = sex-adjusted age partial r (the primary statistic)")
    print("r|estab = age partial r after conditioning on sex + FA + MD + AD + RD + R_aniso(=GFA^2)")
    print("A descriptor that keeps a substantial r|estab carries age information the")
    print("tensor and the anisotropic-power invariants together do not.")


if __name__ == "__main__":
    main()
