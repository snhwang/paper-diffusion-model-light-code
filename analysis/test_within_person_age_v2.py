"""Made-up-data test of within_person_age_v2.py (PLAN_within_person_age_v2, section "Code, test and run"). No study
data or results are read.

The made-up cohort is the generator of test_within_person_age_v1.py (copied, because that file runs its tests on
import). Visits 1 and 2 are HCP-A and later visits AABC, 5% of participants change scanner at visit 3, four sites, and
noise power drifts with time. The rate is any function of age at the first visit.
a. With 4 knots and no check, the main fit equals within_person_age_v1.model_s on the grid (rate, interval, level),
   its curvature p is model_s's, and its rates at 45, 60 and 75 equal the grid's.
b. On 100 cohorts whose rate is a restricted cubic spline in age with fixed knots (the model is right), c is above
   1.96 every time and the simultaneous band covers the true rate at every age from 40 to 85 in 88 to 99 of them.
c. On 100 cohorts whose rate does not depend on age, at least one of the three differences has adjusted p < 0.05 in
   1 to 12 of them.
d. Every fit (main, the five checks, 3 and 5 knots) runs on one cohort and gives finite values. The curvature test has
   2 df with 4 knots, 1 with 3 and 3 with 5. Check 3 has no rates. Check 2 keeps all 600 participants and check 5
   fewer. reading() gives one row per metric and difference.
e. max_t. One contrast gives c within 0.02 of 1.96 and an adjusted p within 0.003 of the two-sided normal p at z = 2.
   Three copies of one contrast give c within 0.02 of 1.96. Three independent contrasts give c within 0.02 of
   2.388 (Sidak). A z beyond every draw gives p = 1/NDRAW with the bound flag set.
f. repro_b_checks finds every value identical when the stored table is checks_b's own output written to CSV and read
   back with the exact parser, and flags a value changed by 1e-6 relative and a missing row. shape_values and
   stored_shape round-trip a curve exactly.
g. The four-panel figure draws from made-up data, one metric with model S and its dashed line and one with model B.
   If WPA2_TEST_PNG is set, the made-up figure is also written there (for a look at the layout).
Exit 0 if all pass, 1 otherwise.
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as F  # noqa: E402
import within_person_age_v1 as W  # noqa: E402
import within_person_age_v2 as V  # noqa: E402
from age_shape_v2 import rcs  # noqa: E402

ok = True


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def cohort(seed, n=600, rate=lambda a: -0.008):
    """test_within_person_age_v1.cohort, unchanged."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        site = ["S1", "S2", "S3", "S4"][i % 4]
        age0 = rng.uniform(36, 90)
        sexn = float(rng.integers(0, 2))
        u = rng.normal(0, 0.02)
        nvis = rng.choice([2, 3, 4], p=[0.5, 0.38, 0.12])
        tt = [0.0, rng.uniform(1.5, 3.0), rng.uniform(3.5, 5.5), rng.uniform(5.5, 7.5)][:nvis]
        change = rng.uniform() < 0.05
        r = rate(age0)
        for k, t in enumerate(tt):
            base = 1.3 - 0.004 * (age0 - 60) + r * t + 0.01 * sexn + 0.005 * (i % 4) + u
            rows.append(dict(Subject_ID=f"P{i:04d}", visit=f"V{k + 1}", age=age0 + t, age_bl=age0, sexn=sexn,
                             site=site, scanner="B" if (change and k >= 2) else "A",
                             motion_rel=rng.normal(0.2, 0.05), outlier_frac=rng.normal(0.01, 0.003),
                             noisepow=1e-3 * (1 - 0.008 * t) + rng.normal(0, 1e-4), t=t, days_from_V1=t * 365.25,
                             study="HCA" if k < 2 else "AABC", aabc=float(k >= 2),
                             y=base + rng.normal(0, 0.006), gamma_inv=base + rng.normal(0, 0.006),
                             FA=0.3 * base + rng.normal(0, 0.002),
                             **{f"tb{j}": rng.normal() for j in range(9)}))
    return M.add_terms(pd.DataFrame(rows))


def first_mean(d, col="y"):
    return float(d.loc[d.t == 0, col].mean())


# a
KTRUE = np.array([40.0, 55.0, 70.0, 85.0])


def spline_truth(a):
    a = np.atleast_1d(np.asarray(a, float))
    B = rcs(a, KTRUE)[:, 1:]
    r = -0.008 - 0.003 * (a - 60) / 10 + B @ np.array([-2e-4, 4e-4])
    return r if r.size > 1 else float(r[0])


s = cohort(5, rate=spline_truth)
mu = first_mean(s)
k4 = W.knots_for(s)
cv1, info1 = W.model_s(s, "y", mu, k4)
row, fitted = V.fit_variant(s, "y", mu, k4, "y", "main", seed=(1,))
cv2 = V.band_curve(fitted, k4, mu, (2,))
rep, worst = F.compare(V.shape_values(cv2, "y", "S"), V.shape_values(cv1, "y", "S"), tol=1e-12)
same_p = abs(row["p_nonlin"] - info1["p_nonlin"]) <= 1e-12 * max(info1["p_nonlin"], 1e-300)
same_r = all(abs(row[f"rate{a}_pct"] - cv2[cv2.age == a].rate_pct.iloc[0]) <= 1e-12 * abs(row[f"rate{a}_pct"])
             for a in V.AGES)
report("a", worst <= 1e-12 and len(rep) == len(V.GRID) * len(V.SHAPE_FIELDS) and same_p and same_r,
       f"largest relative difference from model_s {worst:.3g} over {len(rep)} values, curvature p equal {same_p}, "
       f"rates equal the grid's {same_r}")

# b
cover, cs = 0, []
for k in range(100):
    d = cohort(2000 + k, rate=spline_truth)
    m_ = first_mean(d)
    _, ft = V.fit_variant(d, "y", m_, KTRUE, "y", "main", seed=(3, k))
    cb = V.band_curve(ft, KTRUE, m_, (4, k))
    tr = spline_truth(cb.age.to_numpy(float))
    cover += bool(((cb.sim_lo <= tr) & (tr <= cb.sim_hi)).all())
    cs.append(float(cb.c_band.iloc[0]))
report("b", min(cs) > 1.96 and 88 <= cover <= 99,
       f"simultaneous band covered the true rate on {cover} of 100 cohorts, c from {min(cs):.3f} to {max(cs):.3f}")

# c
rej = 0
for k in range(100):
    d = cohort(3000 + k, n=300)
    m_ = first_mean(d)
    r_, _ = V.fit_variant(d, "y", m_, W.knots_for(d), "y", "main", seed=(5, k))
    rej += int(min(r_[f"d{a2}_{a1}_p_adj"] for a2, a1 in V.PAIRS) < 0.05)
report("c", 1 <= rej <= 12, f"cohorts with no age dependence where a difference had adjusted p < 0.05, {rej} of 100")

# d
rows, main, kk = V.all_fits(s, "y", mu, "y", 0)
con = pd.DataFrame(rows)
have = list(con.fit) == list(V.FITS)
dcols = [f"d{a2}_{a1}{q}" for a2, a1 in V.PAIRS for q in ("_pct", "_lo_pct", "_hi_pct", "_p_adj")]
rcols = [f"{q}{a}_pct" for a in V.AGES for q in ("rate", "lo", "hi")]
fin = bool(np.isfinite(con[dcols + ["p_nonlin", "c_diff"]].to_numpy(float)).all())
fin_r = bool(np.isfinite(con[con.fit != "3 site"][rcols].to_numpy(float)).all())
no_site_rates = bool(con[con.fit == "3 site"][rcols].isna().all(axis=None))
dfs = dict(zip(con.fit, con.wald_df))
df_ok = dfs["3 knots"] == 1 and dfs["5 knots"] == 3 and all(dfs[f] == 2 for f in V.FITS[:6])
n_h = int(con[con.fit == "2 HCP-A only"].n_participants.iloc[0])
n_sc = int(con[con.fit == "5 scanner unchanged"].n_participants.iloc[0])
rd = V.reading(pd.concat([con, con.assign(metric="y2")], ignore_index=True))
report("d", have and fin and fin_r and no_site_rates and df_ok and n_h == 600 and 0 < n_sc < 600 and len(rd) == 6
       and np.array_equal(kk, k4),
       f"fits {have}, finite {fin}, rates {fin_r}, none for site {no_site_rates}, df {dfs['3 knots']}/{dfs['main']}/"
       f"{dfs['5 knots']}, HCP-A {n_h}, scanner unchanged {n_sc}, reading rows {len(rd)}")

# e
c1, mx1, se1 = V.max_t(np.array([[1.0, 0.0]]), np.eye(2), 7)
p1, b1 = V.p_adjusted(mx1, 2.0)
c3, _, _ = V.max_t(np.array([[1.0, 0.0]] * 3), np.eye(2), 8)
ci, mxi, _ = V.max_t(np.eye(3), np.diag([1.0, 4.0, 9.0]), 9)
sidak = float(stats.norm.ppf(1 - (1 - 0.95 ** (1 / 3)) / 2))
pb, bb = V.p_adjusted(mxi, 50.0)
e_ok = abs(c1 - 1.959964) < 0.02 and abs(p1 - 2 * stats.norm.sf(2.0)) < 0.003 and not b1 and abs(c3 - 1.959964) < 0.02 \
    and abs(ci - sidak) < 0.02 and bb and pb == 1 / V.NDRAW
report("e", e_ok, f"one contrast c {c1:.4f} p {p1:.4f}, three copies c {c3:.4f}, three independent c {ci:.4f} "
       f"(Sidak {sidak:.4f}), beyond every draw p {pb:.2g} bound {bb}")

# f
b_rows = []
for name in V.METRICS:
    b_rows += W.checks_b(s, "y", mu, name)
with tempfile.TemporaryDirectory() as dd:
    p = Path(dd) / "checks.csv"
    pd.DataFrame(b_rows).assign(shell=V.CELL[0], ROI=V.CELL[1]).to_csv(p, index=False)
    stored = pd.read_csv(p, float_precision="round_trip")
    q = Path(dd) / "shape.csv"
    cvB, _ = F.curve(s, "y", mu)
    pd.concat([cv1.assign(model="S"), cvB.assign(model="B")]).assign(shell=V.CELL[0], ROI=V.CELL[1], metric="NK") \
        .to_csv(q, index=False)
    sshape = pd.read_csv(q, float_precision="round_trip")
rep0, w0 = V.repro_b_checks(b_rows, stored)
ch = stored.copy()
ch.loc[ch.index[0], "age_term"] *= 1 + 1e-6
rep1, w1 = V.repro_b_checks(b_rows, ch)
extra = pd.concat([stored, stored.iloc[[0]].assign(check="9 made up")], ignore_index=True)
_, w2 = V.repro_b_checks(b_rows, extra)
newsh = {**V.shape_values(cv1, "NK", "S"), **V.shape_values(cvB, "NK", "B")}
_, w3 = F.compare(newsh, V.stored_shape(sshape, "NK"))
report("f", w0 == 0.0 and len(rep0) > 100 and w1 > V.REL_TOL and int((~rep1.ok).sum()) == 1 and w2 == np.inf
       and w3 == 0.0,
       f"identical {w0} over {len(rep0)} values, changed {w1:.2g}, missing {w2}, shape round trip {w3}")

# g
tr = F.trajectories(s, "y", mu)
w_, lo_, hi_, _ = M.rate_a(s, "y")
ra = (100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu)
pan = [dict(name="made-up S", traj=tr, curve=cv2, line=cvB, model="S", rate_a=ra,
            p_age=float(cvB.p_interaction.iloc[0]), p_nonlin=row["p_nonlin"]),
       dict(name="made-up B", traj=tr, curve=cvB.assign(sim_lo_pct=cvB.ci_lo_pct, sim_hi_pct=cvB.ci_hi_pct),
            line=None, model="B", rate_a=ra, p_age=float(cvB.p_interaction.iloc[0]), p_nonlin=0.3)]
with tempfile.TemporaryDirectory() as dd:
    png = Path(dd) / "test_figure.png"
    clipped = V.draw(pan, png)
    drawn = png.exists() and png.stat().st_size > 10_000
    keep = os.environ.get("WPA2_TEST_PNG")
    if keep and drawn:
        shutil.copyfile(png, keep)
report("g", drawn and len(clipped) == 2, f"figure drawn {drawn}, clipped {clipped}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
