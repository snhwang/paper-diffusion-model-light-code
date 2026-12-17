"""Made-up-data test of within_person_fig_v1.py (PLAN_within_person_fig_v1, section 5). No study data is read.

The made-up cohort is the generator of test_longitudinal_nk_v1.py, with a within-person rate that steepens with age at
the first visit (-0.008 per year at 60, -0.004 per year per decade).
a. The curve at 45, 60 and 75 equals rates_b's output exactly, and at every grid age the rate and interval equal the
   linear combination of the fitted coefficients, computed here independently, to 1e-10.
b. The level at each grid age equals the mean over sessions of the fixed-effect prediction with t = 0 and the age set
   to that age, to 1e-10.
c. compare() passes identical values, and flags a value changed by 1e-6 relative, a missing value and a NaN on one
   side only.
d. The figure draws from made-up data to a temporary folder, and each trajectory's y equals 100 (value / mu - 1)
   with x equal to age at the first visit plus t.
Exit 0 if all pass, 1 otherwise.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as W  # noqa: E402

ok = True


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def cohort(seed, n=500, w=-0.008, x=-0.004, w_age=0.0):
    """The generator of test_longitudinal_nk_v1.py (without its era and site options)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        site = ["S1", "S2", "S3", "S4"][i % 4]
        age0 = rng.uniform(36, 90)
        sexn = float(rng.integers(0, 2))
        u = rng.normal(0, 0.02)
        nvis = rng.choice([2, 3, 4], p=[0.5, 0.38, 0.12])
        tt = np.concatenate([[0.0], np.sort(rng.uniform(1, 7, nvis - 1))])
        rate = w + w_age * (age0 - 60) / 10
        for k, t in enumerate(tt):
            y = 1.3 + x * (age0 - 60) + rate * t + 0.01 * sexn + 0.005 * (i % 4) + u + rng.normal(0, 0.006)
            rows.append(dict(Subject_ID=f"P{i:04d}", visit=f"V{k + 1}", age=age0 + t, age_bl=age0, sexn=sexn,
                             site=site, scanner="A", motion_rel=rng.normal(0.2, 0.05),
                             outlier_frac=rng.normal(0.01, 0.003), noisepow=rng.normal(1e-3, 1e-4), t=t,
                             study="HCA", aabc=0.0, y=y))
    return M.add_terms(pd.DataFrame(rows))


s = cohort(2, w_age=-0.004)
mu = float(s.loc[s.t == 0, "y"].mean())
cv, m = W.curve(s, "y", mu)

# a
rb, pint = M.rates_b(s, "y")
exact = all(cv[cv.age == a].iloc[0][["rate", "ci_lo", "ci_hi"]].tolist() == list(rb[a]) for a in M.AGES)
fe = m.fe_params
C = m.cov_params().loc[["t", "t:age_c"], ["t", "t:age_c"]].to_numpy(float)
worst = 0.0
for r in cv.itertuples():
    g = np.array([1.0, (r.age - 60) / 10])
    b = fe["t"] + g[1] * fe["t:age_c"]
    se = np.sqrt(g @ C @ g)
    for got, want in ((r.rate, b), (r.ci_lo, b - 1.959964 * se), (r.ci_hi, b + 1.959964 * se)):
        worst = max(worst, abs(got - want) / max(abs(want), 1e-300))
report("a", exact and worst <= 1e-10 and len(cv) == 46 and pint == cv.p_interaction.iloc[0],
       f"45/60/75 identical to rates_b: {exact}, largest relative difference on the grid {worst:.2g}, "
       f"rate at 75 {cv[cv.age == 75].rate.iloc[0]:.5f} (truth -0.014)")

# b
X = pd.DataFrame(np.asarray(m.model.exog, float), columns=m.model.exog_names)
worst_b = 0.0
for r in cv.itertuples():
    Xa = X.copy()
    Xa["age_c"], Xa["t"], Xa["t:age_c"] = (r.age - 60) / 10, 0.0, 0.0
    want = float((Xa[fe.index].to_numpy(float) @ fe.to_numpy(float)).mean())
    worst_b = max(worst_b, abs(r.level - want) / abs(want))
pct_ok = np.allclose(cv.level_pct, 100 * (cv.level / mu - 1), rtol=0, atol=1e-12)
report("b", worst_b <= 1e-10 and pct_ok, f"largest relative difference of the level {worst_b:.2g}")

# c
old = {("y", "A", None, "rate"): -0.008, ("y", "B", 45.0, "rate"): -0.002, ("y", "B", 45.0, "p_interaction"): 1e-5}
_, w0 = W.compare(dict(old), old)
ch = dict(old); ch[("y", "B", 45.0, "rate")] *= 1 + 1e-6
rep1, w1 = W.compare(ch, old)
miss = dict(old); miss.pop(("y", "A", None, "rate"))
_, w2 = W.compare(miss, old)
nan1 = dict(old); nan1[("y", "B", 45.0, "p_interaction")] = np.nan
_, w3 = W.compare(nan1, old)
report("c", w0 == 0.0 and w1 > W.REL_TOL and int((~rep1.ok).sum()) == 1 and w2 == np.inf and w3 == np.inf,
       f"identical {w0}, changed {w1:.2g}, missing {w2}, NaN on one side {w3}")

# d
tr = W.trajectories(s, "y", mu)
y_ok = np.allclose(tr.y.to_numpy(), 100 * (s.y.to_numpy() / mu - 1), rtol=0, atol=1e-12)
x_ok = np.allclose(tr.x.to_numpy(), (s.age_bl + s.t).to_numpy(), rtol=0, atol=1e-12)
w_, lo_, hi_, _ = M.rate_a(s, "y")
with tempfile.TemporaryDirectory() as d:
    png = Path(d) / "test_figure.png"
    clipped = W.draw([("(a) made-up", tr, cv, (100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu)),
                      ("(b) made-up", tr, cv, (100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu))], png)
    drawn = png.exists() and png.stat().st_size > 10_000
report("d", y_ok and x_ok and drawn and len(clipped) == 2,
       f"trajectories y {y_ok}, x {x_ok}, figure drawn {drawn}, clipped {clipped}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
