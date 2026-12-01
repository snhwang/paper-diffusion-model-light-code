"""Audit, 2026-11-15: the partial-r p-value df rule (Work PM board item 0, 11-07) against the model-light paper.

v1_analysis.py takes p_cond, p_cond_cubic and p_beyondrish from stats.pearsonr on covariate residuals, which uses
n - 2 df. A partial r with k covariate columns needs n - 2 - k. (The grid p and p_noise come from
robustness_motion_site.partial_r, which already uses n - 2 - k.)

This script backs n out of each row's (r, p) under n - 2, recomputes p with n - 2 - k, redoes the per-shell BH q,
and reports the cells the paper quotes. Aggregates only: it reads reference_outputs/v1_condition.csv.
  k for each design in v1_analysis.py (covmat = sex, motion, outlier fraction + 3 site dummies for 4 HCP-A sites):
    Xc  (second-order tensor) 6 + 9 = 15
    Xc3 (third-order tensor)  6 + 12 = 18
    Xr  (R_aniso and H_SH)    6 + 2 = 8
Output: reference_outputs/audit_partial_df_v1.csv
Usage: python analysis/audit_partial_df_v1.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from statsmodels.stats.multitest import multipletests

REF = Path(__file__).resolve().parent / "reference_outputs"
K = {"p_cond": ("r_cond", 15), "p_cond_cubic": ("r_cond_cubic", 18), "p_beyondrish": ("r_beyondrish", 8)}


def p_of(r, dof):
    t = r * np.sqrt(dof / max(1e-300, 1 - r * r))
    return 2 * stats.t.sf(abs(t), dof)


def n_from(r, p):
    """Solve p_of(r, n - 2) = p for n in log space (p can be 1e-100)."""
    f = lambda n: np.log(max(p_of(r, n - 2), 1e-320)) - np.log(max(p, 1e-320))  # noqa: E731
    return optimize.brentq(f, 30, 5000) if abs(r) > 1e-3 and 1e-300 < p < 0.999 else np.nan


def main():
    C = pd.read_csv(REF / "v1_condition.csv")
    n_est = [n_from(r, p) for r, p in zip(C.r_cond, C.p_cond)]
    C["n_est"] = np.round(n_est)
    C["n_est"] = C.groupby("shell").n_est.transform(lambda x: x.median())     # one cohort n per shell
    for pc, (rc, k) in K.items():
        C[pc + "_fixed"] = [p_of(r, n - 2 - k) for r, n in zip(C[rc], C.n_est)]
        C[pc + "_ratio"] = C[pc + "_fixed"] / C[pc]
    C["q_cond_fixed"] = C.groupby("shell").p_cond_fixed.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    out = C[["shell", "ROI", "col", "n_est", "r_cond", "p_cond", "p_cond_fixed", "p_cond_cubic", "p_cond_cubic_fixed",
             "r_beyondrish", "p_beyondrish", "p_beyondrish_fixed", "q_cond", "q_cond_fixed"]]
    out.to_csv(REF / "audit_partial_df_v1.csv", index=False)

    print("n per shell (backed out of r, p):", C.groupby("shell").n_est.first().to_dict())
    for pc in K:
        print(f"{pc}: fixed/old p ratio, median {C[pc + '_ratio'].median():.3f}, max {C[pc + '_ratio'].max():.3f}")
    flips = {a: int(((C[a] < .05) != (C[a + "_fixed"] < .05)).sum()) for a in ("p_cond", "p_cond_cubic", "p_beyondrish")}
    flips["q_cond"] = int(((C.q_cond < .05) != (C.q_cond_fixed < .05)).sum())
    print("cells that cross 0.05:", flips, "of", len(C))
    print("\nquoted in the paper (b1500, gamma_inv unless named):")
    g = lambda roi, col="gamma_inv", sh=1500: C[(C.shell == sh) & (C.ROI == roi) & (C.col == col)].iloc[0]  # noqa: E731
    for roi, q in [("SCR", "6.5e-37"), ("PCR", "6.8e-18"), ("CR_all", "5.8e-5")]:
        x = g(roi); print(f"  beyond RISH {roi:6s} quoted {q:8s} old {x.p_beyondrish:.1e} fixed {x.p_beyondrish_fixed:.1e}")
    for roi, q in [("CR_all", "6.7e-10"), ("SCR", "3.8e-8"), ("PCR", "8.5e-8")]:
        x = g(roi); print(f"  conditioned {roi:6s} quoted {q:8s} old {x.p_cond:.1e} fixed {x.p_cond_fixed:.1e}")
    for roi in ("CR_all", "SCR", "PCR", "Splenium"):
        x = g(roi, "gamma_inv_scale2")
        print(f"  gamma_2 conditioned {roi:8s} r {x.r_cond:+.3f} old p {x.p_cond:.3g} fixed {x.p_cond_fixed:.3g}")


if __name__ == "__main__":
    main()
