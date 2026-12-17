"""Made-up data only. Does GCV reselection on case resamples (which repeat participants) undersmooth G at about the
cohort's signal strength? Compares G's edf on the full sample, on case resamples and on fresh cohorts, and the coverage
of G's slope interval at 75 and of the simultaneous slope band under three bootstrap variants (case resamples with GCV
reselected as in age_shape_v3, case resamples with alpha fixed at the full-sample choice, and a residual bootstrap from
G's fit with GCV reselected). Written 2026-12-13 after job 2058, to check why G's simultaneous slope bands were so wide
(critical value about 4). Not a paper number. Run on Windows at 03:29 (40 cohorts, 200 resamples), output in
PROJECT_RECORD item 112. Usage: python age_shape_v3_ties_check.py <analysis dir>
"""
import os
import sys
import numpy as np
import pandas as pd

os.environ["MODELLIGHT_COHORT"], os.environ["MODELLIGHT_MEASURE"] = "v2", "K"
sys.path.insert(0, sys.argv[1])
import age_shape_v2 as V2  # noqa: E402
import age_shape_v3 as A  # noqa: E402

N, NB, NC = 1370, 200, 40
rng = np.random.default_rng(31)


def cohort(rng, n=N):
    age = np.clip(36 + rng.gamma(2.2, 9.0, n), 36, 90)
    sexn = rng.integers(0, 2, n).astype(float)
    site = rng.choice(["s1", "s2", "s3", "s4"], n)
    motion = 0.1 + 0.002 * (age - 36) + rng.normal(0, 0.03, n)
    outl = np.abs(0.01 + 0.0002 * (age - 36) + rng.normal(0, 0.005, n))
    return pd.DataFrame(dict(Age=age, sexn=sexn, site=site, avg_rel_motion=motion, outlier_frac=outl))


def curve(a):
    return -0.0004 * (a - 36) ** 2


SIG = 0.55  # gives a linear partial r of about -0.5, as NK in SCR


def edf_of(R, idx, y):
    Z = R.Z[idx]
    ZtZ, M, edf = V2.gam_path(Z, R.P)
    i, _ = V2.gam_select(Z, y[idx], ZtZ, M, edf)
    return edf[i, R.k:].sum(), i


def boot_fixed_alpha(R, y, i_full, nb, rng):
    """Case resamples, alpha fixed at the full-sample GCV choice."""
    out = np.empty((nb, len(R.grid)))
    s75 = np.empty(nb)
    for b in range(nb):
        idx = R.resample(rng)
        Z = R.Z[idx]
        ZtZ = Z.T @ Z
        Ainv = np.linalg.solve(ZtZ + 2.0 * 10.0 ** V2.GAM_LOG_ALPHAS[i_full] * R.P, np.eye(len(ZtZ)))
        bG = Ainv @ (Z.T @ y[idx])
        sd = y[idx].std()
        out[b] = R.dBg @ bG[R.k:] * 10 / sd
        s75[b] = (R.dBs @ bG[R.k:] * 10 / sd)[1]
    return out, s75


def boot_residual(R, y, full, nb, rng):
    """Residual bootstrap from G's fit (design fixed, no repeated rows), GCV reselected on each copy."""
    Z = R.Z
    ZtZ, M, edf = V2.gam_path(Z, R.P)
    i, _ = V2.gam_select(Z, y, ZtZ, M, edf)
    b0 = M[i] @ (Z.T @ y)
    fit = Z @ b0
    res = y - fit
    out = np.empty((nb, len(R.grid)))
    s75 = np.empty(nb)
    edfs = np.empty(nb)
    for b in range(nb):
        ys = fit + res[rng.integers(0, len(y), len(y))]
        j, _ = V2.gam_select(Z, ys, ZtZ, M, edf)
        bG = M[j] @ (Z.T @ ys)
        sd = ys.std()
        out[b] = R.dBg @ bG[R.k:] * 10 / sd
        s75[b] = (R.dBs @ bG[R.k:] * 10 / sd)[1]
        edfs[b] = edf[j, R.k:].sum()
    return out, s75, edfs


def sim_cover(s_hat, reps, truth):
    se = reps.std(axis=0, ddof=1)
    c = np.quantile(np.max(np.abs(reps - s_hat) / se, axis=1), 0.95)
    return bool(((s_hat - c * se <= truth) & (truth <= s_hat + c * se)).all()), c


rows = []
for ci in range(NC):
    d = cohort(rng)
    age = d.Age.to_numpy(float)
    y = curve(age) + 0.2 * d.sexn.to_numpy() + rng.normal(0, SIG, N)
    R = A.Region(age, V2.covmat(d), d.site)
    full = R.fit(np.arange(N), y[:, None])
    e_full, i_full = edf_of(R, np.arange(N), y)
    e_case = [edf_of(R, R.resample(rng), y)[0] for _ in range(50)]
    d2 = cohort(rng)
    y2 = curve(d2.Age.to_numpy()) + 0.2 * d2.sexn.to_numpy() + rng.normal(0, SIG, N)
    R2 = A.Region(d2.Age.to_numpy(float), V2.covmat(d2), d2.site)
    e_fresh = edf_of(R2, np.arange(N), y2)[0]
    sc = 10 / y.std()
    truth = -0.0008 * (R.grid - 36) * sc
    t75 = -0.0008 * (75 - 36) * sc
    reps, _ = A.bootstrap(R, y[:, None], NB, [40, ci])
    s_hat = full["G_slope"][:, 0]
    cov_case, c_case = sim_cover(s_hat, reps["G_slope"][:, :, 0], truth)
    lo, hi = A.pct(reps["G_s"][:, 1, 0])
    rf, s75f = boot_fixed_alpha(R, y, i_full, NB, rng)
    cov_fix, c_fix = sim_cover(s_hat, rf, truth)
    lof, hif = A.pct(s75f)
    rr, s75r, edr = boot_residual(R, y, full, NB, rng)
    cov_res, c_res = sim_cover(s_hat, rr, truth)
    lor, hir = A.pct(s75r)
    rows.append(dict(r=float(full["r_lin"][0]), edf_full=e_full, edf_case_med=np.median(e_case), edf_fresh=e_fresh,
                     edf_resid_med=np.median(edr),
                     s75=float(full["G_s"][1, 0]), t75=t75,
                     case_lo=lo, case_hi=hi, case_cov75=lo <= t75 <= hi, case_sim=cov_case, case_c=c_case,
                     fix_lo=lof, fix_hi=hif, fix_cov75=lof <= t75 <= hif, fix_sim=cov_fix, fix_c=c_fix,
                     res_lo=lor, res_hi=hir, res_cov75=lor <= t75 <= hir, res_sim=cov_res, res_c=c_res))
T = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(T.describe().loc[["mean", "50%"]].T.to_string(float_format=lambda v: f"{v:.3f}"))
for k in ("case", "fix", "res"):
    w = (T[f"{k}_hi"] - T[f"{k}_lo"]).median()
    print(f"{k}: slope-75 coverage {T[f'{k}_cov75'].mean():.2f}, median width {w:.3f}, simultaneous coverage "
          f"{T[f'{k}_sim'].mean():.2f}, median c {T[f'{k}_c'].median():.2f}, median (hi - est)/(est - lo) "
          f"{((T[f'{k}_hi'] - T.s75) / (T.s75 - T[f'{k}_lo'])).median():.2f}")
