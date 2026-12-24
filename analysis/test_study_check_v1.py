"""Made-up-data test of study_check_v1.py (PLAN_study_check_v1). No study data is read.

a. The partial r and p equal those from the t statistic of age in an ordinary regression (statsmodels).
b. A planted step between the studies is recovered in SD of the metric, inside its interval.
c. A metric that depends on the study and not on age, with the AABC group older, has an age association in the paper's
   model. The study term and the HCP-Aging subset both remove it, and holds() says the test does not hold.
d. The HCP-Aging version equals a run on those rows alone, and changing the AABC rows does not change it.
e. holds() follows the plan's rule for a changed sign, a p above the limit, and a pass.
f. A wrong study count, a missing study label and a paper value off by 1e-6 each stop with exit 3.
g. The Fisher interval equals the hand formula.
Exit 0 if all pass, 1 otherwise.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

os.environ.setdefault("MODELLIGHT_COHORT", "v2")
os.environ.setdefault("MODELLIGHT_MEASURE", "K")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import study_check_v1 as W  # noqa: E402

ok = True


def check(name, good, detail=""):
    global ok
    ok &= bool(good)
    print(f"[{'PASS' if good else 'FAIL'}] {name} {detail}")


def exits3(f):
    try:
        f()
    except SystemExit as e:
        return e.code == 3
    return False


rng = np.random.default_rng(20261224)
N = sum(W.N_STUDY.values())
study = np.array(["HCA"] * W.N_STUDY["HCA"] + ["AABC"] * W.N_STUDY["AABC"])
new = (study == "AABC").astype(float)
age = np.clip(rng.normal(60, 14, N) + 12 * new, 36, 90)
base = pd.DataFrame(dict(Subject_ID=[f"made{i:04d}" for i in range(N)], age=age, sexn=rng.integers(0, 2, N).astype(float),
                         site=rng.choice(["A", "B", "C", "D"], N), motion_rel=rng.gamma(4, 0.05, N),
                         outlier_frac=rng.gamma(2, 0.002, N)))
base["FA"] = 0.45 - 0.0006 * (age - 60) + rng.normal(0, 0.02, N)
base["AD"] = 1.1 + 0.001 * (age - 60) + rng.normal(0, 0.03, N)
base["RD"] = 0.55 + 0.002 * (age - 60) + rng.normal(0, 0.03, N)
base["R_aniso"] = 0.2 + 0.0004 * (age - 60) + rng.normal(0, 0.02, N)
base["H_SH_bp"] = 0.5 + 0.02 * new + rng.normal(0, 0.02, N)                      # the study only, no age effect
base["gamma_inv"] = 2.0 - 0.004 * (age - 60) + 0.03 * new + rng.normal(0, 0.08, N)  # age effect and a planted step
D = pd.concat([base.assign(ROI=r) for r in ("CR_all", "SCR")], ignore_index=True)
table = pd.DataFrame(dict(id_event=[f"{s}_V1" for s in base.Subject_ID] + [f"{s}_V2" for s in base.Subject_ID[:50]],
                          study=list(study) + ["AABC"] * 50))
D = W.attach_study(D, table)
s = D[D.ROI == "CR_all"]
check("study labels come from the first visit", (s.study.to_numpy() == study).all())

worst = 0.0
for kind in ("primary", "tensor"):
    for st in (False, True):
        X = W.design(s, kind, st)
        r, p = W.A.partial(s.gamma_inv.to_numpy(float), s.age.to_numpy(float), X)
        m = sm.OLS(s.gamma_inv.to_numpy(float), np.column_stack([np.ones(N), s.age, X])).fit()
        t = m.tvalues[1]
        worst = max(worst, abs(r - t / np.sqrt(t * t + m.df_resid)), abs(np.log(p) - np.log(m.pvalues[1])))
check("a. partial r and p equal the regression's", worst < 1e-6, f"worst {worst:.1e}")

X = W.design(s, "primary", True)
b, lo, hi, p = W.study_term(s, "gamma_inv", X)
m = sm.OLS((s.gamma_inv - s.gamma_inv.mean()) / s.gamma_inv.std(ddof=0), np.column_stack([np.ones(N), s.age, X])).fit()
true = 0.03 / s.gamma_inv.std(ddof=0)
check("b. planted step recovered", lo < true < hi and abs(b - np.asarray(m.params)[-1]) < 1e-9 and
      np.allclose([lo, hi], np.asarray(m.conf_int())[-1], atol=1e-9), f"planted {true:.3f}, found {b:.3f}")

v = W.versions(s, "primary", "H_SH_bp")
check("c. a study-only metric does not hold", v["paper"]["p"] < 0.0125 and v["study"]["p"] > 0.0125 and
      v["hcpa"]["p"] > 0.0125 and not W.holds(v, 0.0125),
      f"r {v['paper']['r']:+.3f}, study {v['study']['r']:+.3f}, hcpa {v['hcpa']['r']:+.3f}")
v = W.versions(s, "primary", "gamma_inv")
check("c. a true age effect holds", W.holds(v, 0.0125), f"study r {v['study']['r']:+.3f}")

h = s[s.study == "HCA"]
r, p = W.A.partial(h.gamma_inv.to_numpy(float), h.age.to_numpy(float), W.A.covmat(h))
s2 = s.copy()
s2.loc[s2.study == "AABC", "gamma_inv"] += 5
check("d. HCP-Aging version uses only its rows", v["hcpa"]["n"] == W.N_STUDY["HCA"] and v["hcpa"]["r"] == r and
      W.versions(s2, "primary", "gamma_inv")["hcpa"]["r"] == r)

mk = lambda a, b_, pa, pb: dict(paper=dict(r=-0.4, p=1e-9), study=dict(r=a, p=pa), hcpa=dict(r=b_, p=pb))  # noqa: E731
check("e. reading rule", W.holds(mk(-0.3, -0.3, 0.001, 0.012), 0.0125) and not W.holds(mk(0.3, -0.3, 0.001, 0.001), 0.0125)
      and not W.holds(mk(-0.3, -0.3, 0.001, 0.013), 0.0125) and not W.holds(mk(-0.3, -0.3, 0.02, 0.001), 0.0125))

refs = {(k, c, r_): W.versions(D[D.ROI == r_], k, c)["paper"]["r"] for k, c, r_, _ in W.TESTS}
R = W.run(D, refs)
check("run gives 18 rows, 3 per test", len(R) == 18 and R.groupby(["kind", "metric", "ROI"]).size().eq(3).all())
t2 = table.copy()
t2.loc[0, "study"] = "AABC"
raw = D.drop(columns="study")
check("f. wrong counts, a missing label and a changed paper value stop",
      exits3(lambda: W.attach_study(raw, t2)) and exits3(lambda: W.attach_study(raw, table.iloc[1:])) and
      exits3(lambda: W.run(D, {k: x + 1e-6 for k, x in refs.items()})))

lo, hi = W.fisher(-0.45, 1370, 6)
half = 1.959963984540054 / np.sqrt(1370 - 3 - 6)
z = 0.5 * np.log((1 - 0.45) / (1 + 0.45))
check("g. Fisher interval", abs(np.arctanh(lo) - (z - half)) < 1e-12 and abs(np.arctanh(hi) - (z + half)) < 1e-12,
      f"[{lo:.3f}, {hi:.3f}]")
print("all pass" if ok else "FAILED")
sys.exit(0 if ok else 1)
