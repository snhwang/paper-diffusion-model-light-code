"""Made-up-data test of within_person_fig_v2.py (PLAN_within_person_fig_v2, section 5). No study data is read.

The made-up cohort is the generator of test_within_person_fig_v1.py, with a within-person rate that steepens with age
at the first visit (-0.008 per year at 60, -0.004 per year per decade). Model B is correctly specified for it, so its
mean path at the covariate means is known exactly.
a. The band's center equals level(a) + t rate(a) of within_person_fig_v1.curve to 1e-10 at every t, for a = 45, 60, 75.
b. The band's variance at t equals var(level) + t^2 var(rate) + 2 t cov(level, rate) to 1e-10. var(level) and
   cov(level, rate) are computed here from the session-mean design row and the fixed-effect covariance, and var(rate)
   from the interval that rates_b gives.
c. On 200 made-up cohorts, the band covers the true mean at t = 5 in 91% to 99% of them, at each of 45, 60 and 75.
d. The figure draws from made-up data with two axes and no inset axes.
e. compare() on curve_values() passes identical curves and flags one value changed by 1e-6 relative.
Exit 0 if all pass, 1 otherwise.
"""
import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal_nk_v1 as M  # noqa: E402
import within_person_fig_v1 as W1  # noqa: E402
import within_person_fig_v2 as W  # noqa: E402

ok = True
N_COVER = 200
W0, X0, W_AGE = -0.008, -0.004, -0.004


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def cohort(seed, n=500, w=W0, x=X0, w_age=W_AGE):
    """The generator of test_within_person_fig_v1.py."""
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
                             study="HCA", aabc=0.0, y=y, site_k=float(i % 4)))
    return M.add_terms(pd.DataFrame(rows))


def true_mean(s, a, t, w=W0, x=X0, w_age=W_AGE):
    """The generator's mean at first-visit age a and time t, with sex and site at their means over sessions, which is
    what model B's design row holds (motion and outliers have no effect in the generator)."""
    rate = w + w_age * (a - 60) / 10
    return 1.3 + x * (a - 60) + rate * t + 0.01 * s.sexn.mean() + 0.005 * s.site_k.mean()


s = cohort(2)
mu = float(s.loc[s.t == 0, "y"].mean())
cv, m = W1.curve(s, "y", mu)
pa = pd.concat([W.path(m, a, mu) for a in W1.SEG_AGES], ignore_index=True)

# a
worst_a = 0.0
for a in W1.SEG_AGES:
    r = cv[cv.age == a].iloc[0]
    p = pa[pa.age0 == a]
    want = r.level + p.t.to_numpy() * r.rate
    worst_a = max(worst_a, float(np.max(np.abs(p.center.to_numpy() - want) / np.abs(want))))
pct_ok = np.allclose(pa.center_pct, 100 * (pa.center / mu - 1), rtol=0, atol=1e-12)
report("a", worst_a <= 1e-10 and pct_ok and len(pa) == 3 * len(W.T_GRID),
       f"largest relative difference of the center from level + t rate {worst_a:.2g}")

# b
fe = m.fe_params
V = m.cov_params().loc[fe.index, fe.index]
xbar = pd.DataFrame(np.asarray(m.model.exog, float), columns=m.model.exog_names).mean()[fe.index]
rb, _ = M.rates_b(s, "y")
worst_b = 0.0
for a in W1.SEG_AGES:
    x0 = xbar.copy()
    x0["age_c"], x0["t"], x0["t:age_c"] = (a - 60) / 10, 0.0, 0.0
    g = pd.Series(0.0, index=fe.index)
    g["t"], g["t:age_c"] = 1.0, (a - 60) / 10
    var_level = float(x0 @ V @ x0)
    cov_lr = float(x0 @ V @ g)
    _, rlo, rhi = rb[a]
    var_rate = ((rhi - rlo) / (2 * 1.959964)) ** 2
    for r in pa[pa.age0 == a].itertuples():
        want = var_level + r.t ** 2 * var_rate + 2 * r.t * cov_lr
        worst_b = max(worst_b, abs(r.se ** 2 - want) / want)
half_ok = np.allclose(pa.hi - pa.center, W.Z95 * pa.se, rtol=1e-12, atol=0) and np.allclose(
    pa.center - pa.lo, W.Z95 * pa.se, rtol=1e-12, atol=0)
report("b", worst_b <= 1e-10 and half_ok, f"largest relative difference of the variance {worst_b:.2g}")

# c
hits = {a: 0 for a in W1.SEG_AGES}
fits = 0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for k in range(N_COVER):
        sk = cohort(1000 + k, n=200)
        mk = W.W1.fit_b(sk, "y")
        if mk is None:
            continue
        fits += 1
        muk = float(sk.loc[sk.t == 0, "y"].mean())
        for a in W1.SEG_AGES:
            p = W.path(mk, a, muk, ts=[5.0]).iloc[0]
            hits[a] += int(p.lo <= true_mean(sk, a, 5.0) <= p.hi)
cover = {a: hits[a] / max(fits, 1) for a in W1.SEG_AGES}
report("c", fits == N_COVER and all(0.91 <= c <= 0.99 for c in cover.values()),
       f"{fits} fits, coverage at t = 5 " + ", ".join(f"{a}: {c:.3f}" for a, c in cover.items()))

# d
tr = W1.trajectories(s, "y", mu)
w_, lo_, hi_, _ = M.rate_a(s, "y")
ra = (100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu)
with tempfile.TemporaryDirectory() as d:
    png = Path(d) / "test_figure.png"
    clipped, n_axes, n_inset = W.draw([("(a) made-up", tr, cv, pa, ra), ("(b) made-up", tr, cv, pa, ra)], png)
    drawn = png.exists() and png.stat().st_size > 10_000
report("d", drawn and n_axes == 2 and n_inset == 0 and len(clipped) == 2,
       f"figure drawn {drawn}, axes {n_axes}, inset axes {n_inset}, clipped {clipped}")

# e
cvs = cv.assign(first_mean=mu)
old = W.curve_values(cvs, "y")
_, w0 = W1.compare(W.curve_values(cv, "y", first_mean=mu), old)
ch = dict(old)
key = ("y", "curve", 75.0, "level")
ch[key] *= 1 + 1e-6
rep1, w1 = W1.compare(ch, old)
report("e", w0 == 0.0 and len(old) == len(W1.GRID) * len(W.CURVE_Q) and w1 > W1.REL_TOL
       and int((~rep1.ok).sum()) == 1, f"identical {w0}, changed {w1:.2g}, keys {len(old)}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
