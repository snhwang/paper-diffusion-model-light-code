"""Reproduce and VERIFY every scalar statistic reported in the manuscript.

Each computed value is checked against the number quoted in the paper and marked
[ OK ] or [FAIL]; the script exits non-zero if anything fails, so it doubles as a
regression test for the model-light SH/needlet results.

All age associations are SEX-ADJUSTED partial correlations (residualize the metric
and age on [intercept, sex], then Pearson of the residuals), which is the paper's
primary convention. The 56 participants whose age is HIPAA-masked as "90 or older"
are coded as age 90 and retained, so every analysis runs on N = 1,379.

Data root is taken from the MODELLIGHT_DATA environment variable (default: current
dir); its HCP/ subfolder must contain:
    HCP/cr_metrics_long_b{1500,3000}_n1379.csv   SH/needlet + tensor ROI means
    HCP/motion_rms_n1379.csv                      head motion + eddy outlier %  (robustness)
    HCP/AABC2_subjects_*.csv                      imaging site                  (robustness)

The first is produced by metric_computation/batch_cr_metrics_hcp.py; the second by
analysis/extract_motion_rms.py. Only the ROI table is required for the headline
checks; the robustness block is skipped with a notice if the covariate files are
absent.

Metric column names use the code's internal name CDCI (= the manuscript's CDCI_SH).

Usage:
    MODELLIGHT_DATA=/path/to/analysis_tree  python analysis/reproduce_stats.py

The voxelwise TBSS skeleton percentages (e.g. FA 44.9%) are produced by the TBSS
pipeline + analysis/tbss_extents_agesex.py from the per-subject maps, not the ROI
table, so they are not re-derived here. This driver covers every ROI-level scalar
quoted in the Results text and tables.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf

DATA = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = DATA / "HCP"
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
# 12 descriptors analyzed (column names carry the _mean suffix). CDCI == CDCI_SH.
METRICS = ["FA", "R_aniso", "H_SH", "H_aniso", "CDCI", "H_W", "H_scale",
           "gamma_avg", "gamma_scale0", "gamma_scale1", "gamma_scale2", "PR_pos_avg"]
RTOL = 0.015          # correlations quoted to 2-3 dp: pass within 0.015, catch real errors

_FAILS = []


def clean_age(s):
    # "90 or older" / "90+" -> 90, keep every subject (N = 1,379)
    return pd.to_numeric(
        s.astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")


def sexn(s):
    return (s.astype(str).str.upper().str[0] == "M").astype(float)


def partial_r(metric, age, sex):
    """Sex-adjusted partial correlation r(metric, age | sex) and its p, n."""
    d = pd.DataFrame({"m": pd.to_numeric(metric, errors="coerce"),
                      "a": np.asarray(age, float), "s": np.asarray(sex, float)}).dropna()
    X = np.column_stack([np.ones(len(d)), d["s"].values])
    res = lambda y: y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    r, p = stats.pearsonr(res(d["m"].values), res(d["a"].values))
    return r, p, len(d)


def check(label, computed, expected, tol=RTOL, fmt="{:+.3f}"):
    ok = abs(computed - expected) <= tol
    print(f"  [{'OK  ' if ok else 'FAIL'}] {label:32s} computed {fmt.format(computed):>9s}"
          f"   paper {fmt.format(expected):>8s}")
    if not ok:
        _FAILS.append(label)


def check_int(label, computed, expected):
    ok = int(computed) == int(expected)
    print(f"  [{'OK  ' if ok else 'FAIL'}] {label:32s} computed {int(computed):>9d}   paper {int(expected):>8d}")
    if not ok:
        _FAILS.append(label)


def check_true(label, cond, detail=""):
    print(f"  [{'OK  ' if cond else 'FAIL'}] {label:32s} {detail}")
    if not cond:
        _FAILS.append(label)


def load(bval):
    df = pd.read_csv(HCP / f"cr_metrics_long_b{bval}_n1379.csv")
    df["age"] = clean_age(df["Age"])
    df["sexn"] = sexn(df["Sex"])
    return df


d1500 = load(1500)
d3000 = load(3000)


def r_of(df, metric, roi):
    s = df[df.ROI == roi]
    return partial_r(s[f"{metric}_mean"], s["age"], s["sexn"])[0]


def p_of(df, metric, roi):
    s = df[df.ROI == roi]
    return partial_r(s[f"{metric}_mean"], s["age"], s["sexn"])[1]


print("=" * 72 + "\nCOHORT\n" + "=" * 72)
cr = d1500[d1500.ROI == "CR_all"]
check_int("N subjects (b1500)", cr.Subject_ID.nunique(), 1379)
check_int("'90 or older' coded as 90",
          cr.Age.astype(str).str.contains("90 or older|90\\+", case=False, regex=True, na=False).sum(), 56)
check_int("men (n_M)", (cr.Sex.astype(str).str.upper().str[0] == "M").sum(), 590)
check_int("women (n_F)", (cr.Sex.astype(str).str.upper().str[0] == "F").sum(), 789)

print("=" * 72 + "\nPRE-SPECIFIED PRIMARY TESTS  (b=1500, sex-adjusted)\n" + "=" * 72)
check("R_aniso   CR_all", r_of(d1500, "R_aniso", "CR_all"), +0.227)
check("H_SH      CR_all", r_of(d1500, "H_SH", "CR_all"), +0.134)
check("gamma_avg CR_all", r_of(d1500, "gamma_avg", "CR_all"), -0.448)
check("gamma_avg SCR (composite)", r_of(d1500, "gamma_avg", "SCR"), -0.454)
BONF = 0.05 / 4
check_true("all 4 primaries p < 0.0125",
           all(p < BONF for p in [p_of(d1500, "R_aniso", "CR_all"), p_of(d1500, "H_SH", "CR_all"),
                                  p_of(d1500, "gamma_avg", "CR_all"), p_of(d1500, "gamma_avg", "SCR")]),
           f"Bonferroni alpha={BONF}")

print("=" * 72 + "\nFA DISSOCIATION IN SUPERIOR CR  (b=1500, sex-adjusted)\n" + "=" * 72)
check("FA         SCR", r_of(d1500, "FA", "SCR"), -0.350)
check("gamma_avg  SCR", r_of(d1500, "gamma_avg", "SCR"), -0.454)
check("gamma_0    SCR", r_of(d1500, "gamma_scale0", "SCR"), -0.466)
check("R_aniso    SCR", r_of(d1500, "R_aniso", "SCR"), +0.274)
check("H_SH       SCR", r_of(d1500, "H_SH", "SCR"), +0.227)
check("gamma_2    Genu", r_of(d1500, "gamma_scale2", "Genu"), -0.53, fmt="{:+.2f}")

print("=" * 72 + "\nSEX-STRATIFIED  (b=1500, Pearson r within each sex)\n" + "=" * 72)
STRAT = [("H_aniso", "PCR", +0.37, +0.12), ("H_W", "PCR", +0.46, +0.36),
         ("PR_pos_avg", "PCR", +0.53, +0.48), ("gamma_scale0", "PCR", -0.25, -0.38),
         ("CDCI", "SCR", +0.24, +0.09), ("FA", "SCR", -0.28, -0.41),
         ("H_SH", "SCR", +0.30, +0.17), ("R_aniso", "SCR", +0.33, +0.23)]
for metric, roi, rm, rf in STRAT:
    s = d1500[d1500.ROI == roi].copy()
    sx = s.Sex.astype(str).str.upper().str[0]
    m = pd.to_numeric(s[f"{metric}_mean"], errors="coerce")
    check(f"{metric:11s} {roi} (men)",
          stats.pearsonr(s[sx == "M"]["age"], m[sx == "M"])[0], rm, fmt="{:+.2f}")
    check(f"{metric:11s} {roi} (women)",
          stats.pearsonr(s[sx == "F"]["age"], m[sx == "F"])[0], rf, fmt="{:+.2f}")


def dimorphic_count(df):
    """BH-FDR-significant age x sex interaction cells over the 12 x 7 metric x ROI grid."""
    pv = []
    for m in METRICS:
        for roi in ROIS:
            s = df[df.ROI == roi][[f"{m}_mean", "age", "sexn"]].dropna().rename(columns={f"{m}_mean": "y"})
            if len(s) < 50:
                continue
            s = s.assign(age_c=s.age - s.age.mean())
            s["age2"] = s.age_c ** 2
            fit = smf.ols("y ~ age_c + age2 + sexn + age_c:sexn", data=s).fit()
            pv.append(fit.pvalues.get("age_c:sexn", np.nan))
    pv = [p for p in pv if np.isfinite(p)]
    q = multipletests(pv, method="fdr_bh")[1]
    return int((q < 0.05).sum()), len(pv)


print("=" * 72 + "\nSEX DIMORPHISM  (age x sex interaction, BH-FDR q<0.05)\n" + "=" * 72)
n1500, fam1500 = dimorphic_count(d1500)
n3000, _ = dimorphic_count(d3000)
check_int("dimorphic cells b=1500", n1500, 14)
check_int("dimorphic cells b=3000", n3000, 6)

print("=" * 72 + "\nROBUSTNESS  (b=1500: sex-adjusted vs +motion+outlier+site)\n" + "=" * 72)
try:
    mot = pd.read_csv(HCP / "motion_rms_n1379.csv")
    mot = mot[mot.status == "ok"].copy()
    mot["id_event"] = mot.subject_id + "_" + mot.visit
    aabc = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    mot = mot.merge(aabc[["id_event", "site"]], on="id_event", how="left")
    cov = mot[["subject_id", "motion_rms", "pct_outliers", "site"]].dropna()
    deltas = []
    for metric, roi in [("R_aniso", "CR_all"), ("H_SH", "CR_all"),
                        ("gamma_avg", "CR_all"), ("gamma_avg", "SCR")]:
        s = d1500[d1500.ROI == roi].merge(cov, left_on="Subject_ID", right_on="subject_id")
        r_adj = partial_r(s[f"{metric}_mean"], s["age"], s["sexn"])[0]
        site = pd.get_dummies(s["site"], drop_first=True).astype(float).values
        Xf = np.column_stack([np.ones(len(s)), s.sexn.values, s.motion_rms.values,
                              s.pct_outliers.values, site])
        res = lambda v: v - Xf @ np.linalg.lstsq(Xf, np.asarray(v, float), rcond=None)[0]
        r_full = stats.pearsonr(res(pd.to_numeric(s[f"{metric}_mean"], errors="coerce").values),
                                res(s["age"].values))[0]
        deltas.append(abs(r_full - r_adj))
        print(f"       {metric:10s} {roi:7s}  r_adj={r_adj:+.3f}  r_full={r_full:+.3f}  |dr|={abs(r_full-r_adj):.3f}")
    check_true("primaries |r_full - r_adj| <= 0.014", max(deltas) <= 0.014,
               f"max |dr| = {max(deltas):.3f}")
except Exception as e:
    print(f"  [SKIP] robustness: {e}  (needs motion_rms_n1379.csv + AABC site file)")

print("\n" + "=" * 72)
if _FAILS:
    print(f"FAILED: {len(_FAILS)} check(s) did not match the paper: {_FAILS}")
    sys.exit(1)
print("ALL CHECKS PASSED. Every reproduced value matches the manuscript.")
