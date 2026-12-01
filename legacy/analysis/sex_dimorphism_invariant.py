"""Age x sex interaction (dimorphism) on the invariant descriptors, both shells.
For each metric x ROI: fit metric ~ age*sex + site + motion + outlier and test the
age:sex term; BH-FDR across the grid. For significant cells, report sex-stratified
Pearson r(metric, age) within men and women. Writes HCP/sex_dimorphism_inv_b{shell}.csv.
Usage: python sex_dimorphism_invariant.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import robustness_motion_site as R

import os
BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
METRICS = [("FA", "FA"), ("R_aniso", "R_aniso"), ("H_SH", "H_SH_bp"), ("H_aniso", "H_aniso_bp"),
           ("CDCI", "CDCI_bp"), ("PR_aniso", "PR_aniso_bp"), ("gamma_avg", "gamma_inv"),
           ("gamma_0", "gamma_inv_scale0"), ("gamma_1", "gamma_inv_scale1"), ("gamma_2", "gamma_inv_scale2")]
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]


def load(shell):
    D = pd.read_csv(BASE / f"invariant_cohort_b{shell}.csv").rename(columns={"age": "Age"})
    site = R.load_site()[["Subject_ID", "site"]]
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]
    return D.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID").merge(out, "left", "Subject_ID")


def run(shell):
    D = load(shell)
    rows = []
    for lab, col in METRICS:
        for roi in ROIS:
            s = D[D.ROI == roi].dropna(subset=[col, "Age", "sexn", "site", "avg_rel_motion", "outlier_frac"]).copy()
            s["m"] = s[col]
            try:
                fit = smf.ols("m ~ Age*C(sexn) + C(site) + avg_rel_motion + outlier_frac", data=s).fit()
                pint = [fit.pvalues[k] for k in fit.pvalues.index if "Age:" in k][0]
            except Exception:
                pint = np.nan
            m = s[s.sexn == 1]; f = s[s.sexn == 0]
            rM = stats.pearsonr(m.Age, m.m)[0]; rF = stats.pearsonr(f.Age, f.m)[0]
            rows.append(dict(metric=lab, ROI=roi, p_int=pint, rM=round(rM, 2), rF=round(rF, 2),
                             nM=len(m), nF=len(f)))
    df = pd.DataFrame(rows)
    df["q"] = multipletests(df.p_int.fillna(1).values, method="fdr_bh")[1]
    df.to_csv(BASE / f"sex_dimorphism_inv_b{shell}.csv", index=False)
    sig = df[df.q < 0.05].sort_values("q")
    print(f"b={shell}: {len(sig)}/{len(df)} cells dimorphic (q<0.05); nM={df.nM.iloc[0]} nF={df.nF.iloc[0]}")
    for _, r in sig.iterrows():
        print(f"  {r.metric:<10} {r.ROI:<8} rM={r.rM:+.2f} rF={r.rF:+.2f} q={r.q:.1e}")
    return sig


if __name__ == "__main__":
    for sh in (1500, 3000):
        run(sh); print()
