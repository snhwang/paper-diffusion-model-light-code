"""Independent check of the tensor-adjusted and RISH-adjusted p-values in v1_condition.csv (16 Nov 2026).

v1_analysis.py computes p_cond, p_cond_cubic and p_beyondrish from a partial r with n - 2 - k degrees of freedom
(fixed 15 Nov 2026, PLAN_rerun_partial_df_v1.md in the paper repo). This script rebuilds every design with its own
code and fits age as one term of an ordinary least-squares model (statsmodels OLS), whose residual degrees of
freedom come from the rank of the design. The age t-test of that model and the partial-correlation test are the
same test, so the p-values must agree. The partial r is recovered as t / sqrt(t^2 + df) and must agree too.

Designs (every continuous column z-scored, products formed from z-scores):
  covariates  sex, motion, outlier fraction, site dummies (first site dropped)
  cond        covariates + FA, AD, RD, their squares and pairwise products
  cubic       cond + the cubes of FA, AD, RD
  rish        covariates + R_aniso + H_SH
Reads HCP/v1_regions_b{1500,3000}.csv (participant level, local only) and reference_outputs/v1_condition.csv.
Writes reference_outputs/check_partial_p_ols.csv (aggregate, no participant IDs).
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): file names and the gamma construction come
from paper_setting.py. MODELLIGHT_COHORT=v2 (default) reads and writes the v2_ files (standard needlets,
B = 2.5). MODELLIGHT_COHORT=v1 is the earlier record, unchanged.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python check_partial_p_ols.py
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

BASE = Path(__file__).resolve().parent
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
REF = BASE / "reference_outputs" / PS.name("v1_condition.csv")
OUT = BASE / "reference_outputs" / PS.name("check_partial_p_ols.csv")
TOL = 1e-6   # relative
# R_aniso and H_SH adjusted for R_aniso and H_SH: the outcome is in its own design, the residual is rounding
# error, and v1_condition.csv's r and p for these rows mean nothing. They are not quoted anywhere, so skip them.
SELF_RISH = {"R_aniso", "H_SH_bp"}


def z(v):
    v = pd.Series(v, dtype=float)
    return (v - v.mean()) / v.std(ddof=1)


def design(s, kind):
    X = pd.DataFrame({"sex": s.sexn.astype(float), "motion": z(s.motion_rel), "outliers": z(s.outlier_frac)})
    X = X.join(pd.get_dummies(s.site, prefix="site", drop_first=True).astype(float))
    if kind in ("cond", "cubic"):
        t = {m: z(s[m]) for m in ("FA", "AD", "RD")}
        for m, v in t.items():
            X[m] = v
        for m, v in t.items():
            X[m + "^2"] = z(v * v)
        for a, b in (("FA", "AD"), ("FA", "RD"), ("AD", "RD")):
            X[a + "*" + b] = z(t[a] * t[b])
        if kind == "cubic":
            for m, v in t.items():
                X[m + "^3"] = z(v ** 3)
    elif kind == "rish":
        X["R_aniso"] = z(s.R_aniso)
        X["H_SH"] = z(s.H_SH_bp)
    return X


def age_test(s, col, kind):
    X = design(s, kind)
    X.insert(0, "age", s.age.astype(float))
    X = sm.add_constant(X)
    f = sm.OLS(s[col].astype(float), X).fit()
    t, df = f.tvalues["age"], f.df_resid
    return t / np.sqrt(t * t + df), f.pvalues["age"], int(df), int(f.nobs)


def main():
    ref = pd.read_csv(REF)
    D = {sh: pd.read_csv(HCP / PS.name(f"v1_regions_b{sh}.csv")) for sh in (1500, 3000)}
    rows = []
    for g in ref.itertuples():
        s = D[g.shell]
        s = s[s.ROI == g.ROI].reset_index(drop=True)
        for kind, rcol, pcol in (("cond", "r_cond", "p_cond"), ("cubic", "r_cond_cubic", "p_cond_cubic"),
                                 ("rish", "r_beyondrish", "p_beyondrish")):
            if kind == "rish" and g.col in SELF_RISH:
                continue
            r, p, df, n = age_test(s, g.col, kind)
            rows.append(dict(shell=g.shell, ROI=g.ROI, col=g.col, design=kind, n=n, df_resid=df,
                             r_ols=r, r_ref=getattr(g, rcol), p_ols=p, p_ref=getattr(g, pcol)))
    out = pd.DataFrame(rows)
    out["rel_dp"] = (out.p_ols - out.p_ref).abs() / out.p_ref
    out["abs_dr"] = (out.r_ols - out.r_ref).abs()
    out.to_csv(OUT, index=False)
    print(f"{len(out)} tests; n {out.n.min()}-{out.n.max()}; residual df by design:")
    print(out.groupby(["shell", "design"]).df_resid.agg(["min", "max"]).to_string())
    print(f"max relative p difference {out.rel_dp.max():.2e}; max |r difference| {out.abs_dr.max():.2e}")
    ok = (out.rel_dp < TOL).all() and (out.abs_dr < TOL).all()
    print("ALL MATCH" if ok else "MISMATCH")
    if not ok:
        print(out[(out.rel_dp >= TOL) | (out.abs_dr >= TOL)].round(6).to_string(index=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
