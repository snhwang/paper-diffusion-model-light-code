"""Test of analysis/age_shape_v3.py on made-up data only (PLAN_age_shape_v3.md section 5). Reads no study data.

The cohort generator is test_age_shape_v2.cohort, copied here because importing that file runs its checks. Some checks
need a population partial r that is known exactly. They use cohort_indep: normal ages and covariates drawn
independently of age.

Checks
  a. The partial r, its p and its Fisher interval equal a direct statsmodels OLS computation to 1e-10. In 400 made-up
     linear cohorts with a known population partial r, the 95% Fisher interval covers it in 92% to 98%.
  b. L's band equals statsmodels get_prediction's mean interval to 1e-8.
  c. Resampling keeps each site's count and each position's site, the same seed gives the same draws, and all metrics
     of a cell get identical resamples (two identical columns give identical replicates).
  d. 100 made-up cohorts with v2's curve (y = -0.0004 (age - 36)^2 + 0.2 sex + noise of SD 0.05), 200 resamples each.
     G's pointwise band covers the true curve at 0.88 or more of grid ages on average. G's slope intervals at 45 and at
     75 and the interval of their difference each cover the truth in 0.85 or more of cohorts. The simultaneous slope
     band covers the whole true slope curve in 0.85 or more.
  e. Paired difference under L, 100 cohorts, 200 resamples each. With two made-up metrics of equal true partial R^2,
     the interval of the difference excludes zero in 10% or fewer. With a known difference of 0.10, it covers the
     truth in 0.88 or more. Rates under S and G are printed without a pass rule.
  f. On a made-up linear cohort, S's bootstrap slope intervals (45, 75, difference, 2,000 resamples) and its exact t
     intervals agree in width within 15%.
  g. Added in the code (not in the plan's list), so the run cannot fail after writing. The candidate figure is drawn
     from made-up data, and the v2 comparison returns zero for a table against its own CSV and flags a changed value.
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
import age_shape_v3 as A  # noqa: E402
import age_shape_v2 as V2  # noqa: E402
import statsmodels.api as sm  # noqa: E402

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


AGE_MU, AGE_SD = 63.0, 12.0


def cohort_indep(rng, n=N):
    """Made-up cohort with normal ages and covariates independent of age, so the population partial r of a linear
    metric is beta * AGE_SD / sqrt(beta^2 AGE_SD^2 + sigma^2)."""
    age = rng.normal(AGE_MU, AGE_SD, n)
    sexn = rng.integers(0, 2, n).astype(float)
    site = rng.choice(["s1", "s2", "s3", "s4"], n)
    motion = 0.1 + rng.normal(0, 0.03, n)
    outl = np.abs(0.01 + rng.normal(0, 0.005, n))
    return pd.DataFrame(dict(Age=age, sexn=sexn, site=site, avg_rel_motion=motion, outlier_frac=outl))


def region(d):
    return A.Region(d.Age.to_numpy(float), V2.covmat(d), d.site)


rng = np.random.default_rng(20261213)

# a. partial r, p and Fisher interval
d = cohort(rng)
y = -0.01 * d.Age.to_numpy() + 0.2 * d.sexn.to_numpy() + 0.5 * d.avg_rel_motion.to_numpy() + rng.normal(0, 0.3, N)
R = region(d)
full = R.fit(np.arange(N), y[:, None])
r = float(full["r_lin"][0])
p, lo, hi = A.r_stats(r, N, R.kc)
res = sm.OLS(y, R.XL).fit()
t, dof = float(res.tvalues[-1]), float(res.df_resid)
r_sm = t / np.sqrt(t * t + dof)
h = 1.96 / np.sqrt(dof - 1)
lo_sm, hi_sm = np.tanh(np.arctanh(r_sm) - h), np.tanh(np.arctanh(r_sm) + h)
dev = max(abs(r - r_sm), abs(p / float(res.pvalues[-1]) - 1), abs(lo - lo_sm), abs(hi - hi_sm))
beta, sig = -0.01, 0.3
rho = beta * AGE_SD / np.sqrt(beta ** 2 * AGE_SD ** 2 + sig ** 2)
cover = 0
for _ in range(400):
    d = cohort_indep(rng)
    y = beta * d.Age.to_numpy() + 0.2 * d.sexn.to_numpy() + 0.5 * d.avg_rel_motion.to_numpy() + rng.normal(0, sig, N)
    R = region(d)
    rr = float(R.fit(np.arange(N), y[:, None])["r_lin"][0])
    _, l, u = A.r_stats(rr, N, R.kc)
    cover += l <= rho <= u
rec("a", dev < 1e-10 and 0.92 <= cover / 400 <= 0.98,
    f"largest difference from statsmodels {dev:.1e} (r, relative p, Fisher bounds), Fisher interval covers the "
    f"population partial r {rho:.4f} in {cover / 400:.3f} of 400 cohorts (want 0.92 to 0.98)")

# b. L's exact band
d = cohort(rng)
y = -0.01 * d.Age.to_numpy() + 0.2 * d.sexn.to_numpy() + rng.normal(0, 0.3, N)
R = region(d)
full = R.fit(np.arange(N), y[:, None])
f, l, u = A.l_band(R, full, 0)
sf = sm.OLS(y, R.XL).fit().get_prediction(R.XLg).summary_frame(alpha=0.05)
dev = max(np.max(np.abs(f - sf["mean"].to_numpy())), np.max(np.abs(l - sf["mean_ci_lower"].to_numpy())),
          np.max(np.abs(u - sf["mean_ci_upper"].to_numpy())))
rec("b", dev < 1e-8, f"largest difference from get_prediction over {len(R.grid)} grid ages {dev:.1e}")

# c. resampling
d = cohort(rng)
R = region(d)
site = d.site.to_numpy().astype(str)
g = np.random.default_rng(5)
same_site, counts_kept = True, True
for _ in range(50):
    idx = R.resample(g)
    same_site &= bool((site[idx] == site).all())
    counts_kept &= pd.Series(site[idx]).value_counts().sort_index().equals(pd.Series(site).value_counts().sort_index())
y1 = -0.01 * d.Age.to_numpy() + rng.normal(0, 0.3, N)
y2 = -0.0004 * (d.Age.to_numpy() - 36) ** 2 + rng.normal(0, 0.3, N)
Y = np.column_stack([y1, y1, y2])
reps1, first1 = A.bootstrap(R, Y, 20, [11, 0])
reps2, first2 = A.bootstrap(R, Y, 20, [11, 0])
paired = all(np.array_equal(reps1[k][..., 0], reps1[k][..., 1]) for k in A.BOOT_KEYS)
repro = all(np.array_equal(a, b) for a, b in zip(first1, first2)) and all(
    np.array_equal(reps1[k], reps2[k]) for k in A.BOOT_KEYS)
rec("c", same_site and counts_kept and paired and repro,
    f"each position keeps its site {same_site}, site counts kept {counts_kept} (50 resamples), identical columns get "
    f"identical replicates {paired}, same seed gives the same draws and replicates {repro}")

# d. G's bands and slopes on v2's curve
pw, c45, c75, cdf, csim, widths = [], 0, 0, 0, 0, []
for i in range(100):
    d = cohort(rng)
    age = d.Age.to_numpy(float)
    y = -0.0004 * (age - 36) ** 2 + 0.2 * d.sexn.to_numpy() + rng.normal(0, 0.05, N)
    R = region(d)
    full = R.fit(np.arange(N), y[:, None])
    reps, _ = A.bootstrap(R, y[:, None], 200, [9, i])
    truth = -0.0004 * (R.grid - 36) ** 2 + 0.2 * d.sexn.mean()
    glo, ghi = A.pct(reps["G_grid"][:, :, 0])
    pw.append(np.mean((glo <= truth) & (truth <= ghi)))
    sc = 10.0 / y.std()
    ts = np.array([-0.0008 * (a - 36) * sc for a in V2.SLOPE_AGES])
    s45 = A.pct(reps["G_s"][:, 0, 0])
    s75 = A.pct(reps["G_s"][:, 1, 0])
    sdf = A.pct(reps["G_s"][:, 1, 0] - reps["G_s"][:, 0, 0])
    c45 += s45[0] <= ts[0] <= s45[1]
    c75 += s75[0] <= ts[1] <= s75[1]
    cdf += sdf[0] <= ts[1] - ts[0] <= sdf[1]
    _, slo, shi, cc = A.sim_band(full, reps, 0)
    tsg = -0.0008 * (R.grid - 36) * sc
    csim += bool(((slo <= tsg) & (tsg <= shi)).all())
pw = float(np.mean(pw))
ok = pw >= 0.88 and min(c45, c75, cdf) >= 85 and csim >= 85
rec("d", ok, f"pointwise band coverage {pw:.3f} (want 0.88 or more), slope coverage at 45 {c45}, at 75 {c75}, "
    f"difference {cdf} of 100 (want 85 or more each), simultaneous band covers the whole slope curve in {csim} of 100 "
    f"(want 85 or more)")

# e. paired differences against a known truth
sig, r2 = 0.3, np.array([0.25, 0.25, 0.15])
betas = -sig * np.sqrt(r2 / ((1 - r2) * AGE_SD ** 2))
cov = sig ** 2 * (0.5 + 0.5 * np.eye(3))
excl = {m: 0 for m in A.MODELS}
covd = {m: 0 for m in A.MODELS}
for i in range(100):
    d = cohort_indep(rng)
    age = d.Age.to_numpy(float)
    E = rng.multivariate_normal(np.zeros(3), cov, N)
    Y = age[:, None] * betas + 0.2 * d.sexn.to_numpy()[:, None] + E
    R = region(d)
    reps, _ = A.bootstrap(R, Y, 200, [10, i])
    for m in A.MODELS:
        a = reps[f"pr2_{m}"]
        l0, u0 = A.pct(a[:, 0] - a[:, 1])
        l1, u1 = A.pct(a[:, 0] - a[:, 2])
        excl[m] += (l0 > 0) or (u0 < 0)
        covd[m] += l1 <= 0.10 <= u1
rec("e", excl["L"] <= 10 and covd["L"] >= 88,
    f"under L, equal partial R^2 excluded zero in {excl['L']} of 100 (want 10 or fewer), the known 0.10 covered in "
    f"{covd['L']} of 100 (want 88 or more)")
print(f"[INFO] under S, excluded {excl['S']}, covered {covd['S']}. Under G, excluded {excl['G']}, covered "
      f"{covd['G']}", flush=True)

# f. S's bootstrap against its exact t intervals
d = cohort(rng)
y = -0.01 * d.Age.to_numpy() + 0.2 * d.sexn.to_numpy() + 0.5 * d.avg_rel_motion.to_numpy() + rng.normal(0, 0.3, N)
R = region(d)
full = R.fit(np.arange(N), y[:, None])
reps, _ = A.bootstrap(R, y[:, None], A.NBOOT, [12, 0])
ex = A.s_exact(R, full, 0)
bs = [A.pct(reps["S_s"][:, 0, 0]), A.pct(reps["S_s"][:, 1, 0]), A.pct(reps["S_s"][:, 1, 0] - reps["S_s"][:, 0, 0])]
ratios = [(b[1] - b[0]) / (e[2] - e[1]) for b, e in zip(bs, ex)]
rec("f", all(abs(q - 1) <= 0.15 for q in ratios),
    f"bootstrap over exact width at 45, 75 and the difference {', '.join(f'{q:.3f}' for q in ratios)} (want 0.85 to "
    f"1.15)")

# g. the figure and the v2 comparison
d = cohort(rng)
age = d.Age.to_numpy(float)
cols = [c for c, _ in A.METRICS]
Y = np.column_stack([-0.0004 * (age - 36) ** 2 * (1 + 0.1 * j) + rng.normal(0, 0.05, N) for j in range(len(cols))])
R = region(d)
full = R.fit(np.arange(N), Y)
reps, _ = A.bootstrap(R, Y, 20, [13, 0])
v2r = {c: {"gam_p_nonlin": 0.001} for c in cols}
cells, curves, vsfa = A.summarize(R, Y, full, reps, cols, v2r)
with tempfile.TemporaryDirectory() as tmp:
    png = Path(tmp) / "test.png"
    A.display(R, d, Y, full, cells, curves, "SCR", png)
    wrote = png.exists() and png.stat().st_size > 10000
    T = pd.DataFrame(dict(shell=[1500, 1500], roi=["SCR", "SCR"], metric=["FA", "R_aniso"],
                          x=[0.1234567890123456, -3.3e-200], flag=[True, False], knots=["40.1 50.2", "40.1 50.2"]))
    T.to_csv(Path(tmp) / "t.csv", index=False)
    back = pd.read_csv(Path(tmp) / "t.csv", float_precision="round_trip")
    w0, b0 = A.compare_v2(T, back)
    T2 = T.copy()
    T2.loc[0, "flag"] = False
    T2.loc[1, "x"] = 1.0
    w1, b1 = A.compare_v2(T2, back)
shapes = len(cells) == 6 and len(vsfa) == 9 and len(curves) == 6 * len(R.grid)
rec("g", wrote and shapes and w0 == 0.0 and not b0 and w1 > 0.5 and b1 == ["flag"],
    f"PNG written {wrote}, rows {len(cells)} cells, {len(vsfa)} against FA, {len(curves)} grid, comparison of a table "
    f"with its own CSV {w0:.1e} {b0 or 'no mismatch'}, after a change {w1:.2f} {b1}")

print(f"\n{sum(results)} of {len(results)} PASS", flush=True)
raise SystemExit(0 if all(results) else 1)
