"""Made-up-data test of within_person_age_v1.py (PLAN_within_person_age_v1, section "Code, test and run"). No study
data or results are read.

The made-up cohort extends the generator of test_within_person_fig_v1.py with what the checks need. Visits 1 and 2
are HCP-A and later visits AABC, 5% of participants change scanner at visit 3, four sites, and noise power drifts with
time. The rate is any function of age at the first visit. Nothing in the truth depends on era, site, noise or scanner.
a. A linear age term of -0.004 per year per decade is recovered by model B within 3 standard errors, and the check
   table's rates at 45, 60 and 75 equal within_person_fig_v1.curve's.
b. A rate that is quadratic in age at the first visit gives a nonlinear Wald p below 1e-3, model S recovers the rate at
   45, 60 and 75 within 3 standard errors, and the plan's rule picks S. The rule picks B at p = 0.05 and above.
c. Every check (0 to 5) runs and gives a finite age term, checks 0, 1, 2, 4 and 5 give finite rates, and check 3 gives
   a finite Wald p and one row per site.
d. On 100 cohorts with no age term, B's age term, S's nonlinear test and check 3's site test each reject at p < 0.05
   in 1 to 12 of them.
e. wald() for one coefficient gives that coefficient's p, and level() equals within_person_fig_v1.level_at for model B.
f. repro_checks finds every value identical when the stored table is longitudinal_nk_v1.cell's own output, written to
   CSV and read back with the exact parser, and flags a value changed by 1e-6 relative and a missing row.
g. The four-panel figure draws from made-up data, one metric with model B and one with model S.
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
import within_person_fig_v1 as F  # noqa: E402
import within_person_age_v1 as W  # noqa: E402

ok = True
Z = 1.959964


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def cohort(seed, n=600, rate=lambda a: -0.008):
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


def se(lo, hi):
    return (hi - lo) / (2 * Z)


# a
s = cohort(3, rate=lambda a: -0.008 - 0.004 * (a - 60) / 10)
mu = float(s.loc[s.t == 0, "y"].mean())
chk = pd.DataFrame(W.checks_b(s, "y", mu, "y"))
b0 = chk[chk.check == "0 model B"].iloc[0]
within = abs(b0.age_term + 0.004) <= 3 * se(b0.age_lo, b0.age_hi)
cv, mB = F.curve(s, "y", mu)
same = all(abs(b0[f"rate{a}_pct"] - cv[cv.age == a].rate_pct.iloc[0]) <= 1e-12 * abs(b0[f"rate{a}_pct"])
           for a in M.AGES)
report("a", within and same, f"age term {b0.age_term:.5f} [{b0.age_lo:.5f}, {b0.age_hi:.5f}] (truth -0.004), "
       f"rates equal the curve's {same}")

# b
truth = lambda a: -0.008 - 0.002 * ((a - 60) / 10) ** 2   # noqa: E731
s2 = cohort(4, n=800, rate=truth)
mu2 = float(s2.loc[s2.t == 0, "y"].mean())
cvS, info = W.model_s(s2, "y", mu2, W.knots_for(s2))
near = all(abs(cvS[cvS.age == a].rate.iloc[0] - truth(a))
           <= 3 * se(cvS[cvS.age == a].ci_lo.iloc[0], cvS[cvS.age == a].ci_hi.iloc[0]) for a in M.AGES)
rule = W.choose(info["p_nonlin"]) == "S" and W.choose(0.05) == "B" and W.choose(0.2) == "B" \
    and W.choose(np.nan) == "B" and W.choose(0.049) == "S"
report("b", info["p_nonlin"] < 1e-3 and near and rule,
       f"nonlinear p {info['p_nonlin']:.2g}, rate at 45/60/75 "
       + ", ".join(f"{cvS[cvS.age == a].rate.iloc[0]:.5f}" for a in M.AGES)
       + f" (truth {truth(45):.5f}, {truth(60):.5f}, {truth(75):.5f}), rule {rule}")

# c
names = ["0 model B", "1 era", "2 HCP-A only", "3 site", "4 noise", "5 scanner unchanged"]
have = all((chk.check == c).sum() == 1 for c in names)
fin_age = bool(np.isfinite(chk[chk.check.isin(names)].age_term).all())
rate_cols = [f"{k}{a}_pct" for a in M.AGES for k in ("rate", "lo", "hi")]
fin_rates = bool(np.isfinite(chk[chk.check.isin([c for c in names if c != "3 site"])][rate_cols].to_numpy()).all())
site_rows = chk[chk.check == "3 site, per site"]
fin_site = np.isfinite(chk[chk.check == "3 site"].p_sites_differ.iloc[0]) and len(site_rows) == 4 \
    and bool(np.isfinite(site_rows.age_term).all())
n_h = int(chk[chk.check == "2 HCP-A only"].n_participants.iloc[0])
n_sc = int(chk[chk.check == "5 scanner unchanged"].n_participants.iloc[0])
report("c", have and fin_age and fin_rates and fin_site and n_h == 600 and 0 < n_sc < 600,
       f"all checks present {have}, finite age terms {fin_age}, rates {fin_rates}, site test {fin_site}, "
       f"HCP-A participants {n_h}, scanner unchanged {n_sc}")

# d
rej = np.zeros(3, int)
for k in range(100):
    d = cohort(1000 + k, n=300)
    mud = float(d.loc[d.t == 0, "y"].mean())
    mb = M.mixed(d, f"y ~ age_c + t + t:age_c + {W.covs()}")
    _, inf_ = W.model_s(d, "y", mud, W.knots_for(d))
    _, p_site = W.site_check(d, "y", mud, "y")
    rej += np.array([mb.pvalues["t:age_c"] < 0.05, inf_["p_nonlin"] < 0.05, p_site < 0.05], int)
report("d", bool(((rej >= 1) & (rej <= 12)).all()),
       f"rejections in 100 null cohorts, B's age term {rej[0]}, S's nonlinear test {rej[1]}, site test {rej[2]}")

# e
_, _, p1 = W.wald(mB, ["t:age_c"])
wald_ok = abs(p1 - float(mB.pvalues["t:age_c"])) <= 1e-10 * max(p1, 1e-300)
lev_ok = all(abs(W.level(mB, {"age_c": (a - 60) / 10}) - F.level_at(mB, a)) <= 1e-12 for a in (45, 60, 75))
report("e", wald_ok and lev_ok, f"one-coefficient Wald p equals the model's {wald_ok}, level equals level_at {lev_ok}")

# f
st = []
for name in W.METRICS:
    st += M.cell(s, W.CELL[0], W.CELL[1], name, M.DESC[name], {})[1]
st = pd.DataFrame(st)
with tempfile.TemporaryDirectory() as dd:
    p = Path(dd) / "checks.csv"
    st.to_csv(p, index=False)
    stored = pd.read_csv(p, float_precision="round_trip")
rep0, w0 = W.repro_checks(s, stored)
ch = stored.copy()
ch.loc[ch.index[0], "rate"] *= 1 + 1e-6
rep1, w1 = W.repro_checks(s, ch)
extra = pd.concat([stored, stored.iloc[[0]].assign(check="9 made up")], ignore_index=True)
_, w2 = W.repro_checks(s, extra)
report("f", w0 == 0.0 and len(rep0) > 50 and w1 > W.REL_TOL and int((~rep1.ok).sum()) == 1 and w2 == np.inf,
       f"identical {w0} over {len(rep0)} values, changed {w1:.2g}, missing {w2}")

# g
tr = F.trajectories(s, "y", mu)
w_, lo_, hi_, _ = M.rate_a(s, "y")
cvS2, info2 = W.model_s(s, "y", mu, W.knots_for(s))
pan = [dict(name="made-up B", traj=tr, curve=cv, model="B", rate_a=(100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu),
            p_age=float(cv.p_interaction.iloc[0]), p_nonlin=info2["p_nonlin"]),
       dict(name="made-up S", traj=tr, curve=cvS2, model="S", rate_a=(100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu),
            p_age=float(cv.p_interaction.iloc[0]), p_nonlin=info2["p_nonlin"])]
with tempfile.TemporaryDirectory() as dd:
    png = Path(dd) / "test_figure.png"
    clipped = W.draw(pan, png)
    drawn = png.exists() and png.stat().st_size > 10_000
report("g", drawn and len(clipped) == 2, f"figure drawn {drawn}, clipped {clipped}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
