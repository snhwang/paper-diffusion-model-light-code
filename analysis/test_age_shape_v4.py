"""Test of analysis/age_shape_v4.py on made-up data only (PLAN_age_shape_v4.md section 4). Reads no study data.

The cohort generator is test_age_shape_v2.cohort, copied (importing that file runs its checks).

Checks
  a. S's pointwise band equals statsmodels get_prediction's mean interval for the S fit to 1e-8.
  b. S's slope standard errors at 45 and 75 equal those of v3's exact t intervals (s_exact) to 1e-10, and the
     simultaneous critical value from two seeds differs by less than 0.02.
  c. 200 made-up cohorts with a truth the spline holds exactly (v2's quadratic projected onto the spline basis on the
     cohort's knots), noise set for a linear partial r near -0.3 (100 cohorts) and near -0.5 (100). The simultaneous
     band covers the whole true slope curve in 0.92 or more of cohorts, and the pointwise band covers the true curve at
     0.93 or more of grid ages on average. This is the weak-signal case v3's test missed.
  d. The same cohorts with v2's quadratic truth itself, which the spline does not hold exactly. Coverage printed
     without a pass rule.
  e. The figure is drawn from made-up data, and compare() returns zero for a table against its own CSV and flags a
     changed value.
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
import age_shape_v4 as A  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

V2, A3 = A.V2, A.A3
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


def region(d):
    return A.RegionS(d.Age.to_numpy(float), V2.covmat(d), d.site)


def quad(a):
    return -0.0004 * (np.asarray(a, float) - 36) ** 2


def projected(age, knots):
    """v2's quadratic projected onto [1, rcs(age, knots)] in this cohort: a curve the spline holds exactly."""
    B = np.column_stack([np.ones(len(age)), V2.rcs(age, knots)])
    coef, *_ = np.linalg.lstsq(B, quad(age), rcond=None)
    return lambda a: np.column_stack([np.ones(len(np.atleast_1d(a))), V2.rcs(np.atleast_1d(a), knots)]) @ coef


rng = np.random.default_rng(20261214)

# a. S's pointwise band against statsmodels
d = cohort(rng)
y = quad(d.Age.to_numpy()) + 0.2 * d.sexn.to_numpy() + rng.normal(0, 0.3, N)
R = region(d)
full = R.fit(np.arange(N), y[:, None])
sb = A.s_band(R, full, 0, [1], 2000)
sf = sm.OLS(y, R.XS).fit().get_prediction(R.XSg).summary_frame(alpha=0.05)
dev = max(np.max(np.abs(sb["S_fit"] - sf["mean"].to_numpy())), np.max(np.abs(sb["S_lo"] - sf["mean_ci_lower"].to_numpy())),
          np.max(np.abs(sb["S_hi"] - sf["mean_ci_upper"].to_numpy())))
rec("a", dev < 1e-8, f"largest difference from get_prediction over {len(R.grid)} grid ages {dev:.1e}")

# b. slope standard errors against v3, and the Monte Carlo critical value
ex = A3.s_exact(R, full, 0)
n, p = R.XS.shape
t = stats.t.ppf(0.975, n - p)
i45, i75 = int(np.argmin(np.abs(R.grid - 45))), int(np.argmin(np.abs(R.grid - 75)))
se3 = [(ex[0][2] - ex[0][1]) / (2 * t), (ex[1][2] - ex[1][1]) / (2 * t)]
rel = max(abs(sb["S_slope_se"][i45] / se3[0] - 1), abs(sb["S_slope_se"][i75] / se3[1] - 1))
c1 = A.s_band(R, full, 0, [2])["S_sim_c"]
c2 = A.s_band(R, full, 0, [3])["S_sim_c"]
rec("b", rel < 1e-10 and abs(c1 - c2) < 0.02 and R.grid[i45] == 45 and R.grid[i75] == 75,
    f"slope se at 45 and 75 against v3's exact intervals, largest relative difference {rel:.1e}, c from two seeds "
    f"{c1:.4f} and {c2:.4f}")

# noise levels for a linear partial r near -0.3 and -0.5: bisection on the partial r of age (covariates removed, as
# L) in one large made-up reference cohort
big = cohort(rng, 100000)
ab = big.Age.to_numpy(float)
fb = projected(ab, np.quantile(ab, V2.KNOTS_Q))(ab)
Xb = np.column_stack([np.ones(len(ab)), V2.covmat(big)])
Hb = np.linalg.lstsq(Xb, np.column_stack([ab, fb + 0.2 * big.sexn.to_numpy()]), rcond=None)[0]
ra, rfb = (np.column_stack([ab, fb + 0.2 * big.sexn.to_numpy()]) - Xb @ Hb).T
zb = rng.normal(0, 1, len(ab))
zb = zb - Xb @ np.linalg.lstsq(Xb, zb, rcond=None)[0]


def r_at(sd):
    return abs(np.corrcoef(ra, rfb + sd * zb)[0, 1])


sig = {}
for target in (0.3, 0.5):
    lo, hi = 0.01, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if r_at(mid) > target else (lo, mid)
    sig[target] = 0.5 * (lo + hi)
print(f"[INFO] noise SD {sig[0.3]:.3f} for r near -0.3, {sig[0.5]:.3f} for r near -0.5", flush=True)

# c and d. coverage at the cohort's signal strength
cov = {k: dict(sim=0, pw=[], r=[]) for k in ("c", "d")}
for i in range(200):
    target = 0.3 if i < 100 else 0.5
    d = cohort(rng)
    age = d.Age.to_numpy(float)
    R = region(d)
    knots = np.quantile(age, V2.KNOTS_Q)
    noise = rng.normal(0, sig[target], N)
    for k, fun in (("c", projected(age, knots)), ("d", quad)):
        y = fun(age) + 0.2 * d.sexn.to_numpy() + noise
        full = R.fit(np.arange(N), y[:, None])
        sb = A.s_band(R, full, 0, [20, i, ord(k)])
        truth = fun(R.grid) + 0.2 * d.sexn.mean()
        tslope = (fun(R.grid + 0.5) - fun(R.grid - 0.5)) * 10.0 / y.std()
        inside = (sb["S_slope_sim_lo"] <= tslope) & (tslope <= sb["S_slope_sim_hi"])
        cov[k]["sim"] += bool(inside.all())
        if not inside.all():
            out_ages = R.grid[~inside]
            cov[k].setdefault("tail", []).append(bool(((out_ages < knots[0]) | (out_ages > knots[-1])).all()))
        cov[k]["pw"].append(np.mean((sb["S_lo"] <= truth) & (truth <= sb["S_hi"])))
        cov[k]["r"].append(float(full["r_lin"][0]))
rc = cov["c"]
pw_c = float(np.mean(rc["pw"]))
rec("c", rc["sim"] / 200 >= 0.92 and pw_c >= 0.93,
    f"simultaneous band covers the whole true slope curve in {rc['sim'] / 200:.3f} of 200 cohorts (want 0.92 or more), "
    f"pointwise band coverage {pw_c:.3f} (want 0.93 or more), mean linear r {np.mean(rc['r'][:100]):.3f} and "
    f"{np.mean(rc['r'][100:]):.3f}")
rd_ = cov["d"]
print(f"[INFO] d, v2's quadratic truth: simultaneous coverage {rd_['sim'] / 200:.3f}, pointwise coverage "
      f"{float(np.mean(rd_['pw'])):.3f}, mean linear r {np.mean(rd_['r'][:100]):.3f} and {np.mean(rd_['r'][100:]):.3f}. "
      f"Of the {len(rd_.get('tail', []))} cohorts with a miss, {sum(rd_.get('tail', []))} miss only beyond the outer knots",
      flush=True)

# e. the figure and the comparison
d = cohort(rng)
age = d.Age.to_numpy(float)
cols = [c for c, _ in A.METRICS]
Y = np.column_stack([quad(age) * (1 + 0.1 * j) + rng.normal(0, 0.3, N) for j in range(len(cols))])
R = region(d)
full = R.fit(np.arange(N), Y)
reps, _ = A3.bootstrap(R, Y, 20, [13, 0])
vr = {c: {"gam_p_nonlin": 0.001, "p_nonlin": 1e-5} for c in cols}
c1, c2, c3 = A3.summarize(R, Y, full, reps, cols, vr)
e1, e2 = A.s_extras(R, Y, full, cols, vr, [5, 0, 0], 2000)
C4 = pd.DataFrame(c1).merge(pd.DataFrame(e1), on="metric", validate="one_to_one")
G4 = pd.DataFrame(c2).merge(pd.DataFrame(e2), on=["metric", "age"], validate="one_to_one")
with tempfile.TemporaryDirectory() as tmp:
    png = Path(tmp) / "test.png"
    A.display(R, Y, full, C4.to_dict("records"), G4.to_dict("records"), "SCR", png)
    wrote = png.exists() and png.stat().st_size > 10000
    T = G4.assign(shell=1500, roi="SCR")
    T.to_csv(Path(tmp) / "t.csv", index=False)
    back = pd.read_csv(Path(tmp) / "t.csv", float_precision="round_trip")
    key = ["shell", "roi", "metric", "age"]
    w0, b0 = A.compare(T, back, key)
    T2 = T.copy()
    T2.loc[3, "S_fit"] = T2.loc[3, "S_fit"] + 1.0
    T2.loc[5, "S_slope_changes"] = not T2.loc[5, "S_slope_changes"]
    w1, b1 = A.compare(T2, back, key)
rec("e", wrote and len(C4) == 6 and len(G4) == 6 * len(R.grid) and w0 == 0.0 and not b0 and w1 > 0.1
    and b1 == ["S_slope_changes"],
    f"PNG written {wrote}, {len(C4)} cells and {len(G4)} grid rows, comparison with its own CSV {w0:.1e} "
    f"{b0 or 'no mismatch'}, after a change {w1:.2f} {b1}")

print(f"\n{sum(results)} of {len(results)} PASS", flush=True)
raise SystemExit(0 if all(results) else 1)
