"""Attrition check for the longitudinal model: do the participants who returned differ at the first visit?

The first-visit cohort (v1_regions_b*.csv, the paper's analysis set) is split into returners, the participants
with two or more standard acquisitions who enter longitudinal.py, and the others (no follow-up scan, or a
follow-up without a second standard acquisition). At the first visit the two groups are compared on age, sex,
site, study era, motion, outlier fraction and b0 tSNR, and on gamma_avg (with FA and MD beside it) in CR_all and
SCR at both shells. The descriptor difference is the coefficient of a returner indicator on the z-scored
descriptor, adjusted for
  A. age, age^2 and sex,
  B. the paper's covariates (A plus motion, outlier fraction and site),
  C. B plus the study era of the first visit (AABC-era first visits had less time to return).
It is also expressed in years of cross-sectional aging (the returner coefficient over the age slope per year at
the mean age). A returner x age interaction in model B tests whether the cross-sectional age slope differs
between the groups.

Inputs:  HCP/v1_regions_b1500.csv, HCP/v1_regions_b3000.csv, HCP/followup_cohort.csv, and the inputs of
         longitudinal_checks.py
Outputs: HCP/longitudinal_attrition.csv (aggregate), printed summary
Usage:   MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<zips> python attrition.py
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import longitudinal_checks as LC  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
DESC = {"gamma_avg": "gamma_inv", "FA": "FA", "MD": "MD"}
ADJ = {"A: age, sex": ["age_z", "I(age_z ** 2)", "sexn"],
       "B: + motion, outliers, site": ["age_z", "I(age_z ** 2)", "sexn", "motion_z", "outlier_z", "C(site)"],
       "C: + era of first visit": ["age_z", "I(age_z ** 2)", "sexn", "motion_z", "outlier_z", "C(site)", "aabc_v1"]}


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def era_v1():
    a = pd.read_csv(sorted(HCP.glob("AABC2_subjects_*.csv"))[-1], low_memory=False, usecols=["id_event", "study"]).dropna()
    a = a[a.id_event.str.endswith("_V1")]
    return dict(zip(a.id_event.str.rsplit("_", n=1).str[0], (a.study == "AABC").astype(float)))


def main():
    R = LC.table()
    fu = set(pd.read_csv(HCP / "followup_cohort.csv", usecols=["Subject_ID"]).Subject_ID.astype(str))
    era = era_v1()
    rows = []
    for shell in (1500, 3000):
        D = pd.read_csv(HCP / f"v1_regions_b{shell}.csv")
        D["Subject_ID"] = D.Subject_ID.astype(str)
        L = R[(R.shell == shell) & (R.ROI == "CR_all")]
        nv = L.groupby("Subject_ID").visit.nunique()
        ret = set(nv[nv >= 2].index)
        first = L.sort_values("days_from_V1").groupby("Subject_ID").visit.first()
        ids = set(D.Subject_ID)
        rows.append(dict(shell=shell, section="counts", var="cohort", n_ret=len(ret & ids), n_oth=len(ids - ret),
                         n_no_followup=len(ids - fu), n_followup_not_standard=len((ids & fu) - ret),
                         n_ret_outside_cohort=len(ret - ids), n_ret_first_not_V1=int((first[list(ret)] != "V1").sum())))
        D["ret"] = D.Subject_ID.isin(ret).astype(float)
        D["aabc_v1"] = D.Subject_ID.map(era)
        b = D[D.ROI == "CR_all"].copy()
        g1, g0 = b[b.ret == 1], b[b.ret == 0]
        # demographics and acquisition at the first visit
        for var, col in (("age", "age"), ("motion", "motion_rel"), ("outlier fraction", "outlier_frac"), ("b0 tSNR", "tsnr_b0")):
            row = dict(shell=shell, section="first visit", var=var, mean_ret=g1[col].mean(), mean_oth=g0[col].mean(),
                       d=cohen_d(g1[col], g0[col]), p=stats.ttest_ind(g1[col], g0[col], equal_var=False).pvalue)
            if col != "age":
                w = b.assign(y=z(b[col]), age_z=z(b.age))
                m = smf.ols("y ~ ret + age_z + I(age_z ** 2) + sexn", w).fit()
                row.update(beta_sd_A=m.params["ret"], p_A=m.pvalues["ret"])
            rows.append(row)
        for var, col in (("men", "sexn"), ("AABC-era first visit", "aabc_v1")):
            tab = pd.crosstab(b.ret, b[col])
            rows.append(dict(shell=shell, section="first visit", var=var, mean_ret=g1[col].mean(), mean_oth=g0[col].mean(),
                             p=stats.chi2_contingency(tab)[1]))
        tab = pd.crosstab(b.site, b.ret)
        chi2, p = stats.chi2_contingency(tab)[:2]
        rows.append(dict(shell=shell, section="first visit", var="site", d=np.sqrt(chi2 / tab.values.sum()), p=p,
                         note="d is Cramer's V; return fraction " + ", ".join(f"{s} {f:.2f}" for s, f in (tab[1.0] / tab.sum(1)).items())))
        # descriptors at the first visit
        for roi in ("CR_all", "SCR"):
            s = D[D.ROI == roi].copy()
            s["age_z"], s["motion_z"], s["outlier_z"] = z(s.age), z(s.motion_rel), z(s.outlier_frac)
            for name, col in DESC.items():
                s["y"] = z(s[col])
                sd, mu = s[col].std(ddof=0), s[col].mean()
                d = cohen_d(s.loc[s.ret == 1, col], s.loc[s.ret == 0, col])
                for label, rhs in ADJ.items():
                    m = smf.ols("y ~ ret + " + " + ".join(rhs), s).fit()
                    lo, hi = m.conf_int().loc["ret"]
                    per_year = m.params["age_z"] / s.age.std(ddof=0)            # SD per year at the mean age
                    rows.append(dict(shell=shell, section="descriptor", ROI=roi, var=name, adjustment=label, d=d,
                                     beta_sd=m.params["ret"], ci_lo=lo, ci_hi=hi, p=m.pvalues["ret"],
                                     pct_of_mean=100 * m.params["ret"] * sd / mu, years_equiv=m.params["ret"] / per_year))
                m = smf.ols("y ~ ret * age_z + " + " + ".join(ADJ["B: + motion, outliers, site"][1:]), s).fit()
                rows.append(dict(shell=shell, section="age slope", ROI=roi, var=name, adjustment="B: + motion, outliers, site",
                                 slope_oth=m.params["age_z"], slope_ret=m.params["age_z"] + m.params["ret:age_z"],
                                 beta_sd=m.params["ret:age_z"], p=m.pvalues["ret:age_z"]))
    out = pd.DataFrame(rows)
    out.to_csv(HCP / "longitudinal_attrition.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 120)
    for sec, cols in (("counts", ["shell", "n_ret", "n_oth", "n_no_followup", "n_followup_not_standard",
                                  "n_ret_outside_cohort", "n_ret_first_not_V1"]),
                      ("first visit", ["shell", "var", "mean_ret", "mean_oth", "d", "p", "beta_sd_A", "p_A", "note"]),
                      ("descriptor", ["shell", "ROI", "var", "adjustment", "d", "beta_sd", "ci_lo", "ci_hi", "p",
                                      "pct_of_mean", "years_equiv"]),
                      ("age slope", ["shell", "ROI", "var", "slope_oth", "slope_ret", "beta_sd", "p"])):
        print(f"\n== {sec}")
        print(out[out.section == sec][cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
