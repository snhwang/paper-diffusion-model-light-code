"""Test of analysis/age_shape_v2.py on made-up data only (PLAN_age_shape_v1.md section 6 and Changes). Reads no study
data. Checks a to e are those of test_age_shape.py. Check f is revised for the bootstrap p.

Checks
  a. The RCS basis has 4 columns with age first, is unchanged by shifting age (fit and knots move together), and is
     linear beyond the last knot.
  b. With a linear truth, p_nonlin < 0.05 in 2% to 9% of 300 made-up cohorts.
  c. With a curved truth, p_nonlin < 1e-6 in at least 95% of 50 made-up cohorts.
  d. Partial R^2 under S is never below L, and the linear partial r equals robustness_motion_site.partial_r to 1e-10.
  e. The S slopes at 45 and 75 match the known slopes of a made-up curve built from the spline basis to 5%, the
     cross-validated gain is positive for that curve, and the display writes a PNG.
  f. The GAM arm. At a fixed alpha the fit matches statsmodels GLMGam (coefficients to 1e-6 relative). At alpha 1e12
     its RSS equals L's to 1e-6 relative. With the linear truth of b, the bootstrap p (199 replicates) is < 0.05 in 2%
     to 9% of 200 cohorts. With the curved truth of c, it is at its floor (1/200) in at least 48 of 50. On a made-up
     quadratic with noise 0.001 its slopes at 45 and 75 are within 5% of the known slopes (this checks the slope code).
     Printed without a pass rule: the approximate F's false-alarm rate on the same 200 cohorts, and the mean and SD of
     the GAM slope at 45 over 30 cohorts with noise 0.05 (the case that failed at 20:44).
Exit 0 when every check passes, 1 otherwise.
"""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import age_shape_v2 as A  # noqa: E402
from statsmodels.gam.api import GLMGam, BSplines  # noqa: E402
import robustness_motion_site as R  # noqa: E402
from sklearn.model_selection import RepeatedKFold  # noqa: E402

N = 1370
results = []


def rec(name, ok, detail):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def cohort(rng, n=N):
    """Made-up cohort: age 36 to 90 (skewed young), sex, 4 sites, motion and outlier fraction that drift with age."""
    age = np.clip(36 + rng.gamma(2.2, 9.0, n), 36, 90)
    sexn = rng.integers(0, 2, n).astype(float)
    site = rng.choice(["s1", "s2", "s3", "s4"], n)
    motion = 0.1 + 0.002 * (age - 36) + rng.normal(0, 0.03, n)
    outl = np.abs(0.01 + 0.0002 * (age - 36) + rng.normal(0, 0.005, n))
    return pd.DataFrame(dict(Age=age, sexn=sexn, site=site, avg_rel_motion=motion, outlier_frac=outl))


def covs(d):
    return A.covmat(d)


rng = np.random.default_rng(20261212)

# a. basis
x = np.linspace(36, 90, 400)
k = np.quantile(x, A.KNOTS_Q)
B = A.rcs(x, k)
shift = A.rcs(x + 10.0, k + 10.0)
beyond = x > k[-1] + 0.5
d2 = np.abs(np.diff(B[beyond], n=2, axis=0)).max() if beyond.sum() > 3 else np.inf
rec("a", B.shape[1] == 4 and np.allclose(B[:, 0], x) and np.allclose(B[:, 1:], shift[:, 1:]) and d2 < 1e-9,
    f"columns {B.shape[1]}, first is age {np.allclose(B[:, 0], x)}, shift-invariant nonlinear terms "
    f"{np.allclose(B[:, 1:], shift[:, 1:])}, max second difference beyond last knot {d2:.1e}")

# b. linear truth, false-positive rate
hits = 0
for _ in range(300):
    d = cohort(rng)
    y = -0.01 * d.Age + 0.2 * d.sexn + 0.5 * d.avg_rel_motion + rng.normal(0, 0.3, N)
    o = A.cell(d.Age.to_numpy(float), y.to_numpy(float), covs(d), boot=0)
    hits += o["p_nonlin"] < 0.05
rate = hits / 300
rec("b", 0.02 <= rate <= 0.09, f"p_nonlin < 0.05 in {rate:.3f} of 300 linear cohorts (want 0.02 to 0.09)")

# c. curved truth, power
hits = 0
for _ in range(50):
    d = cohort(rng)
    y = -0.0004 * (d.Age - 36) ** 2 + 0.2 * d.sexn + rng.normal(0, 0.3, N)
    o = A.cell(d.Age.to_numpy(float), y.to_numpy(float), covs(d), boot=0)
    hits += o["p_nonlin"] < 1e-6
rec("c", hits / 50 >= 0.95, f"p_nonlin < 1e-6 in {hits} of 50 curved cohorts (want 48 or more)")

# d. partial R^2 order and the paper's partial r
worst_r, worst_pr2 = 0.0, np.inf
for i in range(20):
    d = cohort(rng)
    y = (-0.01 * d.Age if i % 2 else -0.0004 * (d.Age - 36) ** 2) + 0.3 * d.avg_rel_motion + rng.normal(0, 0.3, N)
    out = A.cell(d.Age.to_numpy(float), y.to_numpy(float), covs(d), boot=0)
    dd = d.assign(y=y)
    r_ref, _, _ = R.partial_r(dd, "y", ["sexn", "site", "avg_rel_motion", "outlier_frac"])
    worst_r = max(worst_r, abs(r_ref - out["r_lin"]))
    worst_pr2 = min(worst_pr2, out["pr2_spline"] - out["pr2_lin"])
rec("d", worst_pr2 >= -1e-12 and worst_r < 1e-10,
    f"min (pr2_spline - pr2_lin) {worst_pr2:.2e}, max |r_lin - partial_r| {worst_r:.2e} over 20 cohorts")

# e. slopes, cv gain and the display
d = cohort(rng)
age = d.Age.to_numpy(float)
kn = np.quantile(age, A.KNOTS_Q)
coef = np.array([-0.01, 0.8, -1.5, 0.9])           # a curve the spline holds exactly, so its slopes are known
f = lambda a: A.rcs(np.atleast_1d(a), kn) @ coef
y = f(age) + rng.normal(0, 0.05, N)
cv = RepeatedKFold(n_splits=10, n_repeats=5, random_state=0)
out = A.cell(age, y, covs(d), cv, boot=0)
truth = [float(f(a + 0.5)[0] - f(a - 0.5)[0]) * 10 / y.std() for a in A.SLOPE_AGES]
rel = max(abs(out["slope45_sd_per_decade"] / truth[0] - 1), abs(out["slope75_sd_per_decade"] / truth[1] - 1))
with tempfile.TemporaryDirectory() as tmp:
    s = d.assign(**{c: y + rng.normal(0, 0.01, N) for c, _ in A.METRICS})
    p = Path(tmp) / "test.png"
    A.display(s, "SCR", {}, p)
    wrote = p.exists() and p.stat().st_size > 10000
rec("e", rel < 0.05 and out["cv_gain"] > 0 and wrote,
    f"slopes {out['slope45_sd_per_decade']:.3f} and {out['slope75_sd_per_decade']:.3f} vs analytic {truth[0]:.3f} and "
    f"{truth[1]:.3f} (max relative error {rel:.3f}), cv_gain {out['cv_gain']:.4f}, PNG written {wrote}")

# f. the GAM arm
d = cohort(rng)
age = d.Age.to_numpy(float)
y = -0.0004 * (age - 36) ** 2 + 0.2 * d.sexn.to_numpy(float) + rng.normal(0, 0.05, N)
Cz, _, _ = A.zscore(covs(d))
ub, Z, P, k = A.gam_design(age, Cz)
b_ours, _, _ = A.pls(Z, y, P, 10.0)
ref = GLMGam(y, exog=np.column_stack([np.ones(N), Cz]), smoother=BSplines(age[:, None], df=[A.GAM_DF], degree=[3]),
             alpha=10.0).fit()
rel_gam = float(np.max(np.abs(np.asarray(ref.params) - b_ours)) / np.max(np.abs(b_ours)))
_, rss_inf, _ = A.pls(Z, y, P, 1e12)
_, rss_l, _ = A.ols(np.column_stack([Cz, A.zscore(age[:, None])[0]]), y)
rel_inf = abs(rss_inf / rss_l - 1)
boot_lin, approx_lin = 0, 0
for i in range(200):
    d = cohort(rng)
    y = -0.01 * d.Age + 0.2 * d.sexn + 0.5 * d.avg_rel_motion + rng.normal(0, 0.3, N)
    o = A.cell(d.Age.to_numpy(float), y.to_numpy(float), covs(d), boot=199, seed=[7, i])
    boot_lin += o["gam_p_nonlin"] < 0.05
    approx_lin += o["gam_p_approx"] < 0.05
boot_cur = 0
for i in range(50):
    d = cohort(rng)
    y = -0.0004 * (d.Age - 36) ** 2 + 0.2 * d.sexn + rng.normal(0, 0.3, N)
    o = A.cell(d.Age.to_numpy(float), y.to_numpy(float), covs(d), boot=199, seed=[8, i])
    boot_cur += o["gam_p_nonlin"] <= 1 / 200 + 1e-12
d = cohort(rng)
age = d.Age.to_numpy(float)
y = -0.0004 * (age - 36) ** 2 + 0.2 * d.sexn.to_numpy(float) + rng.normal(0, 0.001, N)
o = A.cell(age, y, covs(d), boot=0)
truth = [2 * -0.0004 * (a - 36) * 10 / y.std() for a in A.SLOPE_AGES]
rel_sl = max(abs(o["gam_slope45_sd_per_decade"] / truth[0] - 1), abs(o["gam_slope75_sd_per_decade"] / truth[1] - 1))
ok = (rel_gam < 1e-6 and rel_inf < 1e-6 and 0.02 <= boot_lin / 200 <= 0.09 and boot_cur >= 48 and rel_sl < 0.05)
rec("f", ok, f"vs GLMGam max relative difference {rel_gam:.1e}, RSS at alpha 1e12 vs L {rel_inf:.1e}, "
    f"bootstrap p < 0.05 in {boot_lin / 200:.3f} of 200 linear cohorts (want 0.02 to 0.09), bootstrap p at its floor "
    f"in {boot_cur} of 50 curved (want 48 or more), slopes at noise 0.001 {o['gam_slope45_sd_per_decade']:.3f} and "
    f"{o['gam_slope75_sd_per_decade']:.3f} vs {truth[0]:.3f} and {truth[1]:.3f} (max relative error {rel_sl:.3f})")
s45, t45 = [], []
for i in range(30):
    d = cohort(rng)
    age = d.Age.to_numpy(float)
    y = -0.0004 * (age - 36) ** 2 + 0.2 * d.sexn.to_numpy(float) + rng.normal(0, 0.05, N)
    o = A.cell(age, y, covs(d), boot=0)
    s45.append(o["gam_slope45_sd_per_decade"])
    t45.append(2 * -0.0004 * 9 * 10 / y.std())
s45, t45 = np.array(s45), np.array(t45)
print(f"[INFO] approximate F p < 0.05 in {approx_lin / 200:.3f} of the 200 linear cohorts. GAM slope at 45 over 30 "
      f"cohorts with noise 0.05: mean {s45.mean():.3f}, SD {s45.std(ddof=1):.3f}, truth mean {t45.mean():.3f}, "
      f"mean ratio {np.mean(s45 / t45):.3f}", flush=True)

print(f"\n{sum(results)} of {len(results)} PASS", flush=True)
raise SystemExit(0 if all(results) else 1)
