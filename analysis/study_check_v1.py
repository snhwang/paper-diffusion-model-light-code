"""Do the primary tests depend on which study a first visit came from (PLAN_study_check_v1, paper repo, sha256 019f0e88).

The 1,370 first visits come from two studies, HCP-Aging (1,178) and AABC (192). At b = 1500 s/mm^2 this recomputes six
age partial correlations with the paper's own functions (v1_analysis.partial, covmat and tensor_block).
  primary   R_aniso, H_SH and NK in CR, and NK in SCR, adjusted for sex, site, motion and outlier burden
  tensor    NK in CR and in SCR, with the quadratic tensor model added
Each is computed three ways.
  paper     as in the paper. Must match v2k_grid.csv or v2k_condition.csv (r within 1e-9), or exit 3
  study     with an indicator for the study (AABC = 1) added to the covariates
  hcpa      on the HCP-Aging first visits alone
Every r has a 95% Fisher interval. The study term is also given in SD of the metric (OLS, 95% t interval).
Reading rule, fixed in the plan. A test holds if its sign is unchanged and p is below its limit in both added versions
(0.0125 for the primary tests, 0.05 for the tensor-adjusted ones).

Inputs, participant level and local only: HCP/v2k_regions_b1500.csv and the AABC release table (its study column). Output is
aggregate: study_check_v1.csv and study_check_v1_groups.csv in STUDY_OUT. No participant ID is printed or written.
Usage: MODELLIGHT_DATA=<dir holding HCP/> MODELLIGHT_COHORT=v2 MODELLIGHT_MEASURE=K STUDY_OUT=<dir> python study_check_v1.py
Exit 0 done, 3 a check failed.
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import v1_analysis as A

PS = A.PS
N_STUDY = {"HCA": 1178, "AABC": 192}
SHELL = 1500
TESTS = [("primary", "R_aniso", "CR_all", 0.0125), ("primary", "H_SH_bp", "CR_all", 0.0125),
         ("primary", "gamma_inv", "CR_all", 0.0125), ("primary", "gamma_inv", "SCR", 0.0125),
         ("tensor", "gamma_inv", "CR_all", 0.05), ("tensor", "gamma_inv", "SCR", 0.05)]
NAMES = {"R_aniso": "R_aniso", "H_SH_bp": "H_SH", "gamma_inv": "NK"}


def stop(msg):
    print(f"STOP: {msg}")
    raise SystemExit(3)


def design(s, kind, study):
    """The covariates of one test: the paper's, plus the quadratic tensor model, plus the study indicator."""
    X = A.covmat(s)
    if kind == "tensor":
        X = np.column_stack([X, A.tensor_block(s, 2)])
    if study:
        X = np.column_stack([X, (s.study == "AABC").to_numpy(float)])
    return X


def fisher(r, n, k):
    h = stats.norm.ppf(0.975) / np.sqrt(n - 3 - k)
    return np.tanh(np.arctanh(r) - h), np.tanh(np.arctanh(r) + h)


def study_term(s, col, X):
    """The study indicator's coefficient in SD of the metric, with age in the model. The indicator is X's last column."""
    y = s[col].to_numpy(float)
    y = (y - y.mean()) / y.std()
    D = np.column_stack([np.ones(len(s)), s.age.to_numpy(float), X])
    b, *_ = np.linalg.lstsq(D, y, rcond=None)
    dof = len(y) - D.shape[1]
    e = y - D @ b
    se = np.sqrt(e @ e / dof * np.linalg.inv(D.T @ D)[-1, -1])
    h = stats.t.ppf(0.975, dof) * se
    return b[-1], b[-1] - h, b[-1] + h, 2 * stats.t.sf(abs(b[-1] / se), dof)


def versions(s, kind, col):
    out = {}
    for name, d, study in (("paper", s, False), ("study", s, True), ("hcpa", s[s.study == "HCA"], False)):
        X = design(d, kind, study)
        r, p = A.partial(d[col].to_numpy(float), d.age.to_numpy(float), X)
        lo, hi = fisher(r, len(d), X.shape[1])
        out[name] = dict(n=len(d), k=X.shape[1], r=r, lo=lo, hi=hi, p=p)
    b, lo, hi, p = study_term(s, col, design(s, kind, True))
    out["study"].update(study_sd=b, study_lo=lo, study_hi=hi, study_p=p)
    return out


def holds(v, limit):
    return all(np.sign(v[k]["r"]) == np.sign(v["paper"]["r"]) and v[k]["p"] < limit for k in ("study", "hcpa"))


def attach_study(D, table):
    """Add the study of each participant's first visit. Stops if one is missing or the counts are not the cohort's."""
    a = table.dropna(subset=["id_event"])
    a = a[a.id_event.str.endswith("_V1")].copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    D = D.assign(study=D.Subject_ID.astype(str).map(a.drop_duplicates("Subject_ID").set_index("Subject_ID").study))
    if D.study.isna().any():
        stop(f"{D[D.study.isna()].Subject_ID.nunique()} participants have no study label")
    got = D.drop_duplicates("Subject_ID").study.value_counts().to_dict()
    if got != N_STUDY:
        stop(f"study counts {got}, expected {N_STUDY}")
    return D


def run(D, refs):
    """refs maps (kind, col, roi) to the paper's stored r."""
    rows = []
    for kind, col, roi, limit in TESTS:
        s = D[D.ROI == roi].dropna(subset=["age", "sexn", "site", "motion_rel", "outlier_frac", col])
        if len(s) != sum(N_STUDY.values()):
            stop(f"{roi}: {len(s)} rows")
        v = versions(s, kind, col)
        gap = abs(v["paper"]["r"] - refs[(kind, col, roi)])
        if not gap <= 1e-9:
            stop(f"{kind} {NAMES[col]} {roi}: r differs from the paper's file by {gap:.1e}")
        ok = holds(v, limit)
        for name, x in v.items():
            rows.append(dict(shell=SHELL, kind=kind, metric=NAMES[col], ROI=roi, version=name, **x,
                             dr=x["r"] - v["paper"]["r"], p_limit=limit, holds=ok))
    return pd.DataFrame(rows)


def main():
    out = Path(os.environ["STUDY_OUT"])
    if PS.TAG != "v2" or PS.MEASURE != "K":
        stop("set MODELLIGHT_COHORT=v2 and MODELLIGHT_MEASURE=K")
    D = pd.read_csv(A.HCP / PS.name("v1_regions_b1500.csv"))
    D = attach_study(D, pd.read_csv(sorted(glob.glob(str(A.HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False))
    g, c = (pd.read_csv(A.HCP / PS.name(f)) for f in ("v1_grid.csv", "v1_condition.csv"))
    refs = {}
    for kind, col, roi, _ in TESTS:
        t, f = (g, "r") if kind == "primary" else (c, "r_cond")
        refs[(kind, col, roi)] = float(t[(t.shell == SHELL) & (t.ROI == roi) & (t.col == col)][f].iloc[0])
    R = run(D, refs)
    u = D.drop_duplicates("Subject_ID")
    G = u.groupby("study").agg(n=("age", "size"), age_mean=("age", "mean"), age_sd=("age", "std")).reset_index()
    G["r_study_age"] = np.corrcoef((u.study == "AABC").astype(float), u.age)[0, 1]
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / "study_check_v1.csv", index=False)
    G.to_csv(out / "study_check_v1_groups.csv", index=False)
    print(G.round(3).to_string(index=False))
    print("the paper's six values reproduce within 1e-9")
    for (kind, m, roi), t in R.groupby(["kind", "metric", "ROI"], sort=False):
        t = t.set_index("version")
        print(f"\n{kind} {m} {roi} (limit p < {t.p_limit.iloc[0]}): {'HOLDS' if t.holds.iloc[0] else 'DOES NOT HOLD'}")
        for name in ("paper", "study", "hcpa"):
            x = t.loc[name]
            print(f"  {name:6} n {int(x.n)} r {x.r:+.4f} [{x.lo:+.3f}, {x.hi:+.3f}] p {x.p:.2e} change {x.dr:+.4f}")
        x = t.loc["study"]
        print(f"  study term {x.study_sd:+.3f} SD [{x.study_lo:+.3f}, {x.study_hi:+.3f}] p {x.study_p:.2e}")
    x = R[R.version != "paper"]
    print(f"\nlargest change in r {x.dr.abs().max():.4f}. All hold: {bool(R.holds.all())}")


if __name__ == "__main__":
    main()
