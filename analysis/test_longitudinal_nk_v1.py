"""Made-up-data test of longitudinal_nk_v1.py (PLAN_longitudinal_nk_v1, Steps 2 and 3). No study data is read.

A made-up cohort of 500 participants at 4 sites with 2 to 4 visits has a known within-person rate (-0.008 per year)
and a known cross-sectional slope (-0.004 per year), so the ratio is 2.
a. Over 20 made-up cohorts, Model A's 95% CI covers the within-person rate in at least 16, and the cross-sectional
   CI covers the cross-sectional slope in at least 16. (One cohort alone misses by chance about 1 time in 20.)
b. The bootstrap of the ratio is calibrated. The SD of 200 bootstrap ratios of one cohort is within 35% of the SD of
   the ratio over 12 made-up cohorts, and that cohort's interval lies above 1.
c. Models B and C cover the rate at age 60. With a planted rate that steepens by 0.004 per year per decade, B's
   interaction p is below 0.001.
d. Over 20 made-up cohorts with an AABC-era step of +0.02 at later visits, the era model's CI covers the step and
   the rate in at least 16 each, while Model A's mean rate is biased by more than 5 SE of that mean.
e. Planted site rates (one site 3 times faster) give a joint p below 0.001 for equal site rates, and equal site
   rates give p above 0.01.
f. person_slopes gives the exact least-squares slope and span.
g. reproduce_check finds no difference for identical tables, a planted 1e-8 relative change, and a missing row.
Exit 0 if all pass, 1 otherwise.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal_nk_v1 as M  # noqa: E402

ok = True


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def cohort(seed, n=500, w=-0.008, x=-0.004, w_age=0.0, era=0.0, site_w=None):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        site = ["S1", "S2", "S3", "S4"][i % 4]
        age0 = rng.uniform(36, 90)
        sexn = float(rng.integers(0, 2))
        u = rng.normal(0, 0.02)
        nvis = rng.choice([2, 3, 4], p=[0.5, 0.38, 0.12])
        tt = np.concatenate([[0.0], np.sort(rng.uniform(1, 7, nvis - 1))])
        rate = (site_w or {}).get(site, w) + w_age * (age0 - 60) / 10
        for k, t in enumerate(tt):
            aabc = float(t > 3.5)
            y = (1.3 + x * (age0 - 60) + rate * t + 0.01 * sexn + 0.005 * (i % 4) + u + era * aabc
                 + rng.normal(0, 0.006))
            rows.append(dict(Subject_ID=f"P{i:04d}", visit=f"V{k + 1}", age=age0 + t, age_bl=age0, sexn=sexn,
                             site=site, scanner="A", motion_rel=rng.normal(0.2, 0.05),
                             outlier_frac=rng.normal(0.01, 0.003), noisepow=rng.normal(1e-3, 1e-4), t=t,
                             study="AABC" if aabc else "HCA", aabc=aabc, y=y))
    return M.add_terms(pd.DataFrame(rows))


# a, b
cw = cx = 0
ratios = []
for seed in range(1, 21):
    sd_ = cohort(seed)
    w, lo, hi, p = M.rate_a(sd_, "y")
    x, xlo, xhi, xp = M.cross_slope(sd_, "y")
    cw += lo <= -0.008 <= hi
    cx += xlo <= -0.004 <= xhi
    if seed <= 12:
        ratios.append(w / x)
report("a", cw >= 16 and cx >= 16, f"coverage over 20 cohorts: within {cw}, cross {cx}")
s = cohort(5)
r = M.boot_ratio((s, "y", 200, 11))
rlo, rhi = np.nanpercentile(r, [2.5, 97.5])
sd_boot, sd_emp = float(np.nanstd(r)), float(np.std(ratios, ddof=1))
report("b", abs(sd_boot / sd_emp - 1) <= 0.35 and rlo > 1 and np.isfinite(r).sum() == 200,
       f"bootstrap SD {sd_boot:.4f}, SD over 12 cohorts {sd_emp:.4f}, interval [{rlo:.3f}, {rhi:.3f}], "
       f"mean ratio over cohorts {np.mean(ratios):.3f}")

# c
rb, pb = M.rates_b(s, "y")
rc, pc = M.rates_c(s, "y")
cov60 = rb[60][1] <= -0.008 <= rb[60][2] and rc[60][1] <= -0.008 <= rc[60][2]
s2 = cohort(2, w_age=-0.004)
rb2, pb2 = M.rates_b(s2, "y")
rc2, pc2 = M.rates_c(s2, "y")
report("c", cov60 and pb2 < 1e-3 and pc2 < 1e-3 and rb2[75][1] <= -0.008 - 0.006 <= rb2[75][2],
       f"B at 60 [{rb[60][1]:.5f}, {rb[60][2]:.5f}], C at 60 [{rc[60][1]:.5f}, {rc[60][2]:.5f}], "
       f"steepening p B {pb2:.2g} C {pc2:.2g}, B at 75 [{rb2[75][1]:.5f}, {rb2[75][2]:.5f}]")

# d
cs_ = cr_ = 0
wa = []
for seed in range(101, 121):
    s3 = cohort(seed, era=0.02)
    m = M.mixed(s3, "y ~ age_bl_z + t + aabc + " + " + ".join(M.COV))
    ci = m.conf_int()
    cs_ += ci.loc["aabc", 0] <= 0.02 <= ci.loc["aabc", 1]
    cr_ += ci.loc["t", 0] <= -0.008 <= ci.loc["t", 1]
    wa.append(M.rate_a(s3, "y")[0])
bias_z = (np.mean(wa) + 0.008) / (np.std(wa, ddof=1) / np.sqrt(len(wa)))
report("d", cs_ >= 16 and cr_ >= 16 and abs(bias_z) > 5,
       f"era model coverage: step {cs_}, rate {cr_} of 20, model A mean rate {np.mean(wa):.5f} (bias {bias_z:.1f} SE)")

# e
s4 = cohort(4, site_w={"S1": -0.024})
rows4, p4 = M.site_rates(s4, "y")
rows1, p1 = M.site_rates(s, "y")
report("e", p4 < 1e-3 and p1 > 0.01 and len(rows4) == 4, f"p equal: planted {p4:.2g}, equal {p1:.2g}")

# f
tiny = pd.DataFrame(dict(Subject_ID=["A", "A", "A", "B", "B"], t=[0.0, 1.0, 3.0, 0.0, 2.0],
                         y=[1.0, 0.9, 0.7, 2.0, 2.2], age_c=[0.0] * 3 + [1.0] * 2, sexn=[0.0] * 3 + [1.0] * 2))
ps = M.person_slopes(tiny, "y").set_index("Subject_ID")
tA = np.array([0, 1, 3.0]); yA = np.array([1.0, 0.9, 0.7])
report("f", abs(ps.loc["A", "slope"] - np.polyfit(tA, yA, 1)[0]) < 1e-12 and abs(ps.loc["B", "slope"] - 0.1) < 1e-12
       and ps.loc["A", "span"] == 3.0, f"slopes {ps.slope.round(6).to_dict()}")

# g
rng = np.random.default_rng(9)
ref = pd.DataFrame([dict(Subject_ID=f"P{i}", ROI=roi, FA=rng.random(), gamma_inv=1 + rng.random())
                    for i in range(5) for roi in ("SCR", "CR_all")])
mine = ref.assign(visit="V1", shell=1500)
n, mt, wv, wc = M.reproduce_check(mine, {1500: ref}, ["FA", "gamma_inv"])
mine2 = mine.copy(); mine2.loc[3, "gamma_inv"] *= 1 + 1e-8
n2, mt2, w2, wc2 = M.reproduce_check(mine2, {1500: ref}, ["FA", "gamma_inv"])
n3, mt3, w3, wc3 = M.reproduce_check(mine.iloc[1:], {1500: ref}, ["FA", "gamma_inv"])
report("g", (n, mt, wv) == (10, 10, 0.0) and w2 > M.REPRO_TOL and wc2 == "gamma_inv" and mt3 == 9 and w3 == np.inf,
       f"identical {wv}, planted {w2:.3g} in {wc2}, missing row matched {mt3} of {n3}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
