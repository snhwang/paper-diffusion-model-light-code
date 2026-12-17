"""Is the age relation of the Figure 6 metrics curved? (PLAN_age_shape_v1.md in the paper repo, sha256 b0e2576e.)

Scott, 2026-12-12: "The plots looked curved. Did we try LOWES or GANS?", "Just show me the result first. Do 1 and 2
without putting them in the paper yet", "approved" and "yes with the penalized GAM". Not for the paper unless Scott asks.

Part 1, a display. The Figure 6 layout (six metrics, b = 1500) for SCR and for CR_all, with the least-squares line and
a LOWESS curve (frac 0.3) of the plotted values on age. The PNGs hold participant points and are never opened in a
session.

Part 2, the test. In each of 24 cells (six metrics, SCR and CR_all, b = 1500 and 3000), OLS of the region value on age
plus the paper's covariates (L) against the same with a restricted cubic spline in age, 5 knots, 4 terms (S). F test of
the 3 nonlinear terms with BH over the 24 cells, the age-squared p of a quadratic model (Q), partial R^2 of age under L
and S, the cross-validated R^2 gain of S (RepeatedKFold 10 x 5, random_state 0), and the S slope at ages 45 and 75.
The penalized GAM arm (G): a 10-df cubic B-spline of age with a second-derivative penalty, fitted as statsmodels
GLMGam fits a Gaussian model, the penalty weight chosen by GCV on a log grid. Its edf, partial R^2, an approximate F
test against L, the cross-validated gain and the slopes.

Runs in K mode (MODELLIGHT_COHORT=v2, MODELLIGHT_MEASURE=K). Reads MODELLIGHT_DATA/HCP/v2k_regions_b{1500,3000}.csv and
analysis/reference_outputs/v2k_grid.csv. Writes only to AGE_SHAPE_OUT: age_shape_v1.csv (aggregates) and
age_shape_v1_{SCR,CR}_b1500.png. Exit 3 when a check fails, before anything is written.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.gam.smooth_basis import UnivariateBSplines
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RepeatedKFold, cross_val_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent              # analysis/
REPO = HERE.parent
sys.path.insert(0, str(REPO / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

METRICS = [("gamma_inv", PS.sym()), ("gamma_inv_scale1", PS.sym(1)), ("gamma_inv_scale2", PS.sym(2)),
           ("R_aniso", r"$R_{\mathrm{aniso}}$"), ("H_SH_bp", r"$H_{\mathrm{SH}}$"), ("FA", "FA")]
ROIS = ["SCR", "CR_all"]
SHOW = {"SCR": "SCR", "CR_all": "CR"}
SHELLS = [1500, 3000]
COV_NUM = ["sexn", "avg_rel_motion", "outlier_frac"]
NEED = ["Age", "site"] + COV_NUM
KNOTS_Q = [0.05, 0.275, 0.5, 0.725, 0.95]
FRAC = 0.3
SLOPE_AGES = (45.0, 75.0)
TOL_REF = 1e-6
GAM_DF = 10
GAM_LOG_ALPHAS = np.arange(-6.0, 10.0 + 1e-9, 0.25)


def stop(msg):
    print(f"STOP: {msg}. Nothing was written.", flush=True)
    raise SystemExit(3)


def load(hcp, shell):
    """The Figure 6 input (build_invariant_figs.load), with the rows Figure 6 drops removed."""
    d = pd.read_csv(hcp / PS.name(f"v1_regions_b{shell}.csv")).rename(
        columns={"age": "Age", "motion_rel": "avg_rel_motion"})
    return d.dropna(subset=NEED)


def rcs(x, knots):
    """Restricted cubic spline basis (Harrell 2015, section 2.4.5): x and len(knots) - 2 nonlinear terms, each scaled by
    the squared knot span. Linear beyond the outer knots."""
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    t = len(k)
    cube = lambda v: np.maximum(v, 0.0) ** 3
    span = (k[-1] - k[0]) ** 2
    cols = [x]
    for j in range(t - 2):
        cols.append((cube(x - k[j]) - cube(x - k[t - 2]) * (k[t - 1] - k[j]) / (k[t - 1] - k[t - 2])
                     + cube(x - k[t - 1]) * (k[t - 2] - k[j]) / (k[t - 1] - k[t - 2])) / span)
    return np.column_stack(cols)


def zscore(A, mu=None, sd=None):
    """Column z-scores. mu and sd, when given, come from the fitting sample (for prediction at new ages)."""
    A = np.asarray(A, float)
    if mu is None:
        mu, sd = A.mean(axis=0), A.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
    return (A - mu) / sd, mu, sd


def covmat(s):
    """The paper's covariates: sex, motion, eddy outlier fraction and site dummies (first site dropped)."""
    site = pd.get_dummies(s["site"].astype(str), drop_first=True).to_numpy(float)
    return np.column_stack([s[COV_NUM].to_numpy(float), site])


def full_rank(Xd):
    if np.linalg.matrix_rank(Xd) < Xd.shape[1]:
        stop(f"a design of {Xd.shape[1]} columns is not of full rank")


def ols(X, y):
    """OLS with an intercept. Returns coefficients, residual sum of squares and the number of parameters. Stops on a
    design that is not of full column rank (a dropped column would bias every comparison)."""
    Xd = np.column_stack([np.ones(len(y)), X])
    full_rank(Xd)
    b, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    e = y - Xd @ b
    return b, float(e @ e), Xd.shape[1]


def pls(Z, y, P, alpha):
    """Penalized least squares as statsmodels GLMGam fits a Gaussian model: (Z'Z + 2 alpha P) b = Z'y. Returns b, the
    residual sum of squares and the effective degrees of freedom of each column, diag((Z'Z + 2 alpha P)^-1 Z'Z)."""
    ZtZ = Z.T @ Z
    Ainv = np.linalg.solve(ZtZ + 2.0 * alpha * P, np.eye(len(ZtZ)))
    b = Ainv @ (Z.T @ y)
    e = y - Z @ b
    return b, float(e @ e), np.einsum("ij,ji->i", Ainv, ZtZ)


def gam_design(age, Cz):
    """Intercept, covariates and the B-spline of age (10 df, cubic, knots at age quantiles), with the penalty matrix
    (zero on the intercept and covariates, the integrated squared second derivative on the spline)."""
    ub = UnivariateBSplines(age, df=GAM_DF, degree=3)
    k = 1 + Cz.shape[1]
    Z = np.column_stack([np.ones(len(age)), Cz, ub.basis])
    P = np.zeros((Z.shape[1], Z.shape[1]))
    P[k:, k:] = ub.cov_der2
    return ub, Z, P, k


def gam(age, y, Cz, rss_lin, cv=None, cv_lin=None):
    """Arm G for one cell. rss_lin is the residual sum of squares of L. cv_lin, the per-fold R^2 of L on the same
    splits, is needed for the cross-validated gain."""
    n = len(y)
    ub, Z, P, k = gam_design(age, Cz)
    full_rank(Z)
    best = None
    for i, la in enumerate(GAM_LOG_ALPHAS):
        b, rss, edf = pls(Z, y, P, 10.0 ** la)
        g = n * rss / (n - edf.sum()) ** 2
        if best is None or g < best[0]:
            best = (g, i, b, rss, edf)
    _, i, b, rss, edf = best
    alpha = 10.0 ** GAM_LOG_ALPHAS[i]
    edf_age, edf_tot = float(edf[k:].sum()), float(edf.sum())
    if edf_age - 1 < 0.01:
        p = 1.0
    else:
        F = ((rss_lin - rss) / (edf_age - 1)) / (rss / (n - edf_tot))
        p = float(stats.f.sf(F, edf_age - 1, n - edf_tot))
    sl = [float((ub.transform(np.array([a]), deriv=1) @ b[k:])[0]) * 10.0 / y.std() for a in SLOPE_AGES]
    out = dict(gam_log10_alpha=float(GAM_LOG_ALPHAS[i]), gam_alpha_at_edge=i in (0, len(GAM_LOG_ALPHAS) - 1),
               gam_edf=edf_age, gam_rss=rss, gam_p_nonlin=p, gam_slope45_sd_per_decade=sl[0],
               gam_slope75_sd_per_decade=sl[1])
    if cv is not None:
        r2 = []
        for tr, te in cv.split(Z):
            bt, _, _ = pls(Z[tr], y[tr], P, alpha)
            e = y[te] - Z[te] @ bt
            r2.append(1.0 - float(e @ e) / float(((y[te] - y[te].mean()) ** 2).sum()))
        out["gam_cv_gain"] = float(np.mean(r2) - np.mean(cv_lin))
    return out


def cell(age, y, C, cv=None):
    """Part 2 for one cell. age and y are 1-D, C the raw covariate matrix. cv=None skips the cross-validation."""
    n = len(y)
    Cz, _, _ = zscore(C)
    Lz, _, _ = zscore(age[:, None])
    knots = np.quantile(age, KNOTS_Q)
    Sraw = rcs(age, knots)
    Sz, smu, ssd = zscore(Sraw)
    Qz, _, _ = zscore(np.column_stack([age, (age - age.mean()) ** 2]))
    _, r0, _ = ols(Cz, y)
    bl, rl, pl = ols(np.column_stack([Cz, Lz]), y)
    bs, rs, ps = ols(np.column_stack([Cz, Sz]), y)
    bq, rq, pq = ols(np.column_stack([Cz, Qz]), y)
    F = ((rl - rs) / (ps - pl)) / (rs / (n - ps))
    p_nl = float(stats.f.sf(F, ps - pl, n - ps))
    p_q = float(stats.f.sf((rl - rq) / (rq / (n - pq)), 1, n - pq))
    pr2_l, pr2_s = (r0 - rl) / r0, (r0 - rs) / r0
    r_lin = float(np.sign(bl[-1]) * np.sqrt(max(pr2_l, 0.0)))
    # slope of the S fit at the set ages, covariates at their means (z = 0), in SD of y per decade
    bS = bs[-Sz.shape[1]:]
    def fit_at(a):
        z, _, _ = zscore(rcs(np.array([a]), knots), smu, ssd)
        return float((z @ bS)[0])
    sl = [(fit_at(a + 0.5) - fit_at(a - 0.5)) * 10.0 / y.std() for a in SLOPE_AGES]
    out = dict(n=n, r_lin=r_lin, pr2_lin=pr2_l, pr2_spline=pr2_s, d_pr2=pr2_s - pr2_l, F_nonlin=F, p_nonlin=p_nl,
               p_age2=p_q, slope45_sd_per_decade=sl[0], slope75_sd_per_decade=sl[1],
               knots=" ".join(f"{k:.1f}" for k in knots), rss_lin=rl)
    gL = None
    if cv is not None:
        lr = LinearRegression()
        gL = cross_val_score(lr, np.column_stack([Cz, Lz]), y, cv=cv, scoring="r2")
        gS = cross_val_score(lr, np.column_stack([Cz, Sz]), y, cv=cv, scoring="r2")
        out["cv_gain"] = float(gS.mean() - gL.mean())
    out.update(gam(age, y, Cz, rl, cv, gL))
    out["gam_pr2"] = (r0 - out["gam_rss"]) / r0
    return out


def display(s, roi, res, path):
    """Part 1: the Figure 6 layout for one region at b = 1500, least squares (dashed) and LOWESS (red)."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.3))
    for ax, (col, lab) in zip(axes.ravel(), METRICS):
        x, y = s["Age"].to_numpy(float), s[col].to_numpy(float)
        ax.scatter(x, y, s=4, alpha=0.25, color="#357")
        sl, ic, *_ = stats.linregress(x, y)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, ic + sl * xs, color="0.3", lw=1.4, ls="--", label="least squares")
        lw = lowess(y, x, frac=FRAC, it=3, return_sorted=True)
        ax.plot(lw[:, 0], lw[:, 1], color="#d73027", lw=2, label=f"LOWESS (frac {FRAC})")
        r = res.get((col, "r_lin"), np.nan)
        p = res.get((col, "p_nonlin"), np.nan)
        e = res.get((col, "gam_edf"), np.nan)
        ax.set_title(f"{lab}   r={r:+.2f}, spline p={p:.1g}, GAM edf={e:.1f}", fontsize=8.5)
        ax.set_xlabel("age")
        ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=7, loc="best", frameon=False)
    fig.suptitle(f"{SHOW[roi]}, $b$=1500 (N={len(s):,}). Partial $r$ adjusted. Spline p: 5-knot restricted cubic "
                 f"spline vs line. GAM edf: penalized spline (1 = straight)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    if PS.TAG != "v2" or PS.MEASURE != "K":
        stop("run in K mode (MODELLIGHT_COHORT=v2, MODELLIGHT_MEASURE=K)")
    hcp = Path(os.environ["MODELLIGHT_DATA"]) / "HCP"
    out = Path(os.environ["AGE_SHAPE_OUT"])
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty")
    ref = pd.read_csv(HERE / "reference_outputs" / "v2k_grid.csv")
    cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
    rows, keep = [], {}
    for shell in SHELLS:
        D = load(hcp, shell)
        for roi in ROIS:
            s = D[D.ROI == roi].reset_index(drop=True)
            keep[(shell, roi)] = s
            C = covmat(s)
            for col, _ in METRICS:
                if s[col].isna().any():
                    stop(f"missing {col} at b={shell} {roi}")
                r = cell(s["Age"].to_numpy(float), s[col].to_numpy(float), C, cv)
                rows.append(dict(shell=shell, roi=roi, metric=col, **r))
    T = pd.DataFrame(rows)
    T["q_nonlin"] = multipletests(T.p_nonlin, method="fdr_bh")[1]
    T["curved"] = (T.q_nonlin < 0.05) & (T.cv_gain > 0)
    T["gam_q_nonlin"] = multipletests(T.gam_p_nonlin, method="fdr_bh")[1]
    T["gam_curved"] = (T.gam_q_nonlin < 0.05) & (T.gam_cv_gain > 0)
    # reproduction: the linear partial r is the paper's (reference grid, b = 1500)
    worst = 0.0
    for _, t in T[T.shell == 1500].iterrows():
        g = ref[(ref.shell == 1500) & (ref.ROI == t.roi) & (ref.col == t.metric)]
        if len(g) != 1:
            stop(f"no single reference row for {t.roi} {t.metric}")
        worst = max(worst, abs(float(g.r.iloc[0]) - t.r_lin))
    print(f"reproduction: max |r_lin - v2k_grid r| at b=1500 = {worst:.2e} (tolerance {TOL_REF:g})", flush=True)
    if worst > TOL_REF:
        stop("the linear partial r does not reproduce the reference grid")
    out.mkdir(parents=True, exist_ok=True)
    cols = ["shell", "roi", "metric", "n", "r_lin", "pr2_lin", "pr2_spline", "d_pr2", "F_nonlin", "p_nonlin",
            "q_nonlin", "p_age2", "cv_gain", "curved", "slope45_sd_per_decade", "slope75_sd_per_decade",
            "gam_log10_alpha", "gam_alpha_at_edge", "gam_edf", "gam_pr2", "gam_p_nonlin", "gam_q_nonlin",
            "gam_cv_gain", "gam_curved", "gam_slope45_sd_per_decade", "gam_slope75_sd_per_decade", "knots"]
    T[cols].to_csv(out / "age_shape_v1.csv", index=False)
    for roi in ROIS:
        s = keep[(1500, roi)]
        res = {}
        for _, t in T[(T.shell == 1500) & (T.roi == roi)].iterrows():
            for c in ("r_lin", "p_nonlin", "gam_edf"):
                res[(t.metric, c)] = t[c]
        display(s, roi, res, out / f"age_shape_v1_{SHOW[roi]}_b1500.png")
    pd.set_option("display.width", 250)
    f3 = lambda v: f"{v:.3g}"
    print("\nSpline arm (S) and quadratic check (Q)")
    print(T[["shell", "roi", "metric", "n", "r_lin", "pr2_lin", "pr2_spline", "p_nonlin", "q_nonlin", "p_age2",
             "cv_gain", "curved", "slope45_sd_per_decade", "slope75_sd_per_decade"]].to_string(index=False,
                                                                                         float_format=f3))
    print("\nPenalized GAM arm (G)")
    print(T[["shell", "roi", "metric", "gam_log10_alpha", "gam_alpha_at_edge", "gam_edf", "gam_pr2", "gam_p_nonlin",
             "gam_q_nonlin", "gam_cv_gain", "gam_curved", "gam_slope45_sd_per_decade",
             "gam_slope75_sd_per_decade"]].to_string(index=False, float_format=f3), flush=True)
    print("\nreading (PLAN_age_shape_v1 section 5)")
    names = {"pr2_lin": "L", "pr2_spline": "S", "gam_pr2": "G"}
    for shell in SHELLS:
        for roi in ROIS:
            u = T[(T.shell == shell) & (T.roi == roi)].set_index("metric")
            print(f"b={shell} {SHOW[roi]}: curved {int(u.curved.sum())} of 6 (spline), "
                  f"{int(u.gam_curved.sum())} of 6 (GAM).")
            for m, lab in names.items():
                rk = list(u[m].sort_values(ascending=False).index)
                lead = u.loc["gamma_inv", m] > u.loc["FA", m]
                print(f"  {lab}: rank by partial R2 {' > '.join(rk)}. NK's partial R2 "
                      f"{'exceeds' if lead else 'does not exceed'} FA's ({u.loc['gamma_inv', m]:.3f} vs "
                      f"{u.loc['FA', m]:.3f}).")
    print(f"\nwrote age_shape_v1.csv and 2 PNGs to {out.name}/", flush=True)


if __name__ == "__main__":
    main()
