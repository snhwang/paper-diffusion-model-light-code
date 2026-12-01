"""Beyond-RISH increment: does the needlet coherence carry age information the SH
power spectrum (RISH) does not?

R_aniso and H_SH are functions of the per-degree band powers E_ell = sum_m|c_lm|^2,
which are exactly the rotationally invariant SH (RISH) features -- second-order
invariants. The integral-form needlet coherence gamma_inv uses int|beta|^4, a
fourth-order invariant sensitive to on-sphere localization that the RISH power
spectrum discards. This script quantifies the empirical increment: the age partial
correlation of gamma_inv controlling for {R_aniso, H_SH} (plus the full
sex+site+motion+outlier covariates), per ROI, alongside corr(gamma, R_aniso).

Reads HCP/invariant_cohort_b{shell}.csv + covariate files. Writes
HCP/beyond_rish_b{shell}.csv. Usage: python beyond_rish.py [1500|3000]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import robustness_motion_site as R

import os
BASE = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
SHELL = sys.argv[1] if len(sys.argv) > 1 else "1500"
ROIS = ["CR_all", "SCR", "PCR", "ACR", "Genu", "Body", "Splenium"]


def load():
    D = pd.read_csv(BASE / f"invariant_cohort_b{SHELL}.csv").rename(columns={"age": "Age"})
    site = R.load_site()[["Subject_ID", "site"]]
    mot = R.extract_motion([], BASE / "motion_rms_n1379.csv")[["Subject_ID", "avg_rel_motion"]]
    out = pd.read_csv(BASE / "eddy_outliers_n1379.csv").rename(columns={"subject_id": "Subject_ID"})[["Subject_ID", "outlier_frac"]]
    return D.merge(site, "left", "Subject_ID").merge(mot, "left", "Subject_ID").merge(out, "left", "Subject_ID")


def design(s, extra):
    parts = [np.ones(len(s)), s.sexn.values, s.avg_rel_motion.values, s.outlier_frac.values]
    for lv in pd.get_dummies(s.site, drop_first=True).values.T:
        parts.append(lv.astype(float))
    for c in extra:
        parts.append(s[c].values)
    return np.column_stack(parts)


def partial(s, y, extra):
    X = design(s, extra)
    ry = s[y].values - X @ np.linalg.lstsq(X, s[y].values, rcond=None)[0]
    ra = s.Age.values - X @ np.linalg.lstsq(X, s.Age.values, rcond=None)[0]
    r, _ = stats.pearsonr(ra, ry)
    dof = len(s) - 2 - X.shape[1]
    t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    return r, 2 * stats.t.sf(abs(t), dof)


def main():
    D = load()
    rows = []
    print(f"b={SHELL}  gamma_inv age partial r: full vs full+R_aniso+H_SH (beyond RISH)\n")
    print(f"{'ROI':<9}{'corr(g,R_aniso)':>16}{'r|full':>9}{'r|+RISH':>10}{'p_beyond':>11}")
    for roi in ROIS:
        s = D[D.ROI == roi].dropna(subset=["gamma_inv", "R_aniso", "H_SH_bp", "Age", "avg_rel_motion", "outlier_frac", "site"])
        c = float(np.corrcoef(s.gamma_inv, s.R_aniso)[0, 1])
        r0, _ = partial(s, "gamma_inv", [])
        r1, p1 = partial(s, "gamma_inv", ["R_aniso", "H_SH_bp"])
        print(f"{roi:<9}{c:>+16.2f}{r0:>+9.3f}{r1:>+10.3f}{p1:>11.1e}")
        rows.append(dict(ROI=roi, corr_gamma_Raniso=round(c, 3), age_r_full=round(r0, 3),
                         age_r_beyond_RISH=round(r1, 3), p_beyond_RISH=p1, n=len(s)))
    pd.DataFrame(rows).to_csv(BASE / f"beyond_rish_b{SHELL}.csv", index=False)
    print(f"\nwrote {BASE / f'beyond_rish_b{SHELL}.csv'}")


if __name__ == "__main__":
    main()
