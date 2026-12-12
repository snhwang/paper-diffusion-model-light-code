"""Two checks after the external review of 2026-11-28 (PLAN_review_checks_v1.md in the paper repo).

Check 1, a richer spectral baseline. Table 3's r_RISH conditions γ on R_aniso and H_SH only, two of the three free
parameters of the normalized order-6 spectrum (q0, q2, q4, q6). Here the age partial r of γ is taken given the full
covariates and the band-power block S3 = R_aniso, E2_frac and PR_aniso_bp to second order (9 columns, primary). Per
voxel these fix q0, q2 and the spread of the rest between degrees 4 and 6, but not which of the two holds more. The
sensitivity block S6 adds H_SH_bp, H_aniso_bp and CDCI_bp (all six summaries to second order, 27 columns). Ege4_frac is
1 - E2_frac in every voxel, so it is left out.
Check 2, uncertainty for the cross-validated gain. The same RepeatedKFold(10, 5, random_state=0) as v1_analysis.py,
the same folds for both models. Base = covariates + second-order tensor, augmented = base + γ1 + γ2. Reports the mean
fold R² of each, the paired difference with a Nadeau-Bengio corrected 95% interval, and the same for the mean
absolute error in years.
Reproduction checks: the linear R_aniso + H_SH partial r must match v1_condition.csv (r_beyondrish), and the base and
augmented R² must match v1_incremental.csv, within 1e-9. Otherwise exit 3 (planned stop).
Inputs: HCP/v1_regions_b{1500,3000}.csv, HCP/v1_condition.csv, HCP/v1_incremental.csv (participant level, local).
Outputs: reference_outputs/review_spectral_baseline_v1.csv and review_cv_gain_v1.csv (aggregate, no IDs).
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): file names and the gamma construction come
from paper_setting.py. MODELLIGHT_COHORT=v2 (default) reads and writes the v2_ files (standard needlets,
B = 2.5). MODELLIGHT_COHORT=v1 is the earlier record, unchanged.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python analysis/review_checks_v1.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold, cross_validate

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_analysis as A  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
OUT = BASE / "reference_outputs"
ROIS = ["CR_all", "ACR", "SCR", "PCR", "Genu", "Body", "Splenium"]
TOL = 1e-9


def block(s, names):
    """The named metrics, their squares and pairwise products, each z-scored (A.second_order for any count)."""
    lin = [A.ctr(s[n]) for n in names]
    cols = list(lin) + [A.ctr(a * a) for a in lin] + [A.ctr(lin[i] * lin[j]) for i in range(len(lin))
                                                       for j in range(i + 1, len(lin))]
    return np.column_stack(cols)


def nb_interval(d, n_train, n_test):
    """Nadeau and Bengio (2003) corrected resampled t interval for the mean of J fold-level differences."""
    J = len(d)
    var = np.var(d, ddof=1) * (1 / J + n_test / n_train)
    half = stats.t.ppf(0.975, J - 1) * np.sqrt(var)
    return d.mean() - half, d.mean() + half


def main():
    cond = pd.read_csv(HCP / PS.name("v1_condition.csv"))
    incr = pd.read_csv(HCP / PS.name("v1_incremental.csv"))
    spec_rows, cv_rows, worst_rish, worst_cv = [], [], 0.0, 0.0
    for shell in (1500, 3000):
        D = pd.read_csv(HCP / PS.name(f"v1_regions_b{shell}.csv"))
        for roi in ROIS:
            s = D[D.ROI == roi].reset_index(drop=True)
            if s.empty:
                continue
            Cm = A.covmat(s)
            a = s.age.to_numpy(float)
            Xr = np.column_stack([Cm, A.ctr(s.R_aniso), A.ctr(s.H_SH_bp)])
            X3 = np.column_stack([Cm, block(s, ["R_aniso", "E2_frac", "PR_aniso_bp"])])
            X6 = np.column_stack([Cm, block(s, ["R_aniso", "H_SH_bp", "E2_frac", "H_aniso_bp", "PR_aniso_bp", "CDCI_bp"])])
            cols = ["gamma_inv"] + (["gamma_inv_scale1", "gamma_inv_scale2"] if roi in ("CR_all", "SCR") else [])
            for col in cols:
                y = s[col].to_numpy(float)
                rr, pr_ = A.partial(y, a, Xr)
                ref = cond[(cond.shell == shell) & (cond.ROI == roi) & (cond.col == col)].r_beyondrish
                if len(ref) != 1:
                    worst_rish = np.inf                            # no reference row: the check must fail
                else:
                    worst_rish = max(worst_rish, abs(rr - float(ref.iloc[0])) / max(abs(float(ref.iloc[0])), 1e-12))
                r3, p3 = A.partial(y, a, X3)
                r6, p6 = A.partial(y, a, X6)
                spec_rows.append(dict(shell=shell, ROI=roi, desc=col, n=len(s), r_rish_RH=rr, p_rish_RH=pr_,
                                      r_S3=r3, p_S3=p3, k_S3=X3.shape[1] - Cm.shape[1],
                                      r_S6=r6, p_S6=p6, k_S6=X6.shape[1] - Cm.shape[1]))
            if roi not in ("CR_all", "SCR"):
                continue
            Xc = np.column_stack([Cm, A.tensor_block(s, 2)])
            Xo = np.column_stack([Xc, A.ctr(s.gamma_inv_scale1), A.ctr(s.gamma_inv_scale2)])
            cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
            sc = ["r2", "neg_mean_absolute_error"]
            rb = cross_validate(LinearRegression(), Xc, a, cv=cv, scoring=sc)
            ro = cross_validate(LinearRegression(), Xo, a, cv=cv, scoring=sc)
            dr2 = ro["test_r2"] - rb["test_r2"]
            mae_b, mae_o = -rb["test_neg_mean_absolute_error"], -ro["test_neg_mean_absolute_error"]
            dmae = mae_o - mae_b
            n_test = len(a) / 10
            n_train = len(a) - n_test
            lo, hi = nb_interval(dr2, n_train, n_test)
            mlo, mhi = nb_interval(dmae, n_train, n_test)
            ref = incr[(incr.shell == shell) & (incr.ROI == roi)]
            if len(ref) != 1:
                worst_cv = np.inf                                  # no reference row: the check must fail
            else:
                for c, v in (("cvR2_base", rb["test_r2"].mean()), ("cvR2_org", ro["test_r2"].mean())):
                    worst_cv = max(worst_cv, abs(v - float(ref[c].iloc[0])) / max(abs(float(ref[c].iloc[0])), 1e-12))
            cv_rows.append(dict(shell=shell, ROI=roi, n=len(a), folds=len(dr2), cv_r2_base=rb["test_r2"].mean(),
                                cv_r2_aug=ro["test_r2"].mean(), d_r2=dr2.mean(), d_r2_lo=lo, d_r2_hi=hi,
                                mae_base_years=mae_b.mean(), mae_aug_years=mae_o.mean(), d_mae_years=dmae.mean(),
                                d_mae_lo=mlo, d_mae_hi=mhi))
    S, C = pd.DataFrame(spec_rows), pd.DataFrame(cv_rows)
    S.to_csv(OUT / PS.name("review_spectral_baseline_v1.csv"), index=False)
    C.to_csv(OUT / PS.name("review_cv_gain_v1.csv"), index=False)
    pd.set_option("display.width", 200)
    print("Check 1, age partial r of gamma given band-power summaries (full covariates)")
    print(S.round(4).to_string(index=False))
    print("\nCheck 2, cross-validated gain from gamma_1 and gamma_2 over covariates + second-order tensor")
    print(C.round(4).to_string(index=False))
    print(f"\nreproduction: r_beyondrish max relative difference {worst_rish:.2e}, CV R2 {worst_cv:.2e}")
    if worst_rish > TOL or worst_cv > TOL:
        print("REPRODUCTION CHECK FAILED (plan: stop and report)")
        return 3
    print("REPRODUCTION CHECKS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
