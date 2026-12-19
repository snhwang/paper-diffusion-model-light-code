"""Made-up-data test of within_person_fig_v3.py (PLAN_within_person_fig_v3, section 4). No study data is read.

The made-up cohort is the generator of test_within_person_fig_v2.py, copied here. Panel (b) is panel (a) with the participant
values and the paths stretched twice as far from zero, so v2's rule gives the two panels different y limits.
a. Both axes have the same y limits, equal to the lowest lower and highest upper of v2's per-panel limits, and those
   per-panel limits differ.
b. Each axis carries exactly three segment labels, "45", "60" and "75", at x = a - 1 and at the segment's value at
   t = 0.
c. The count of participants outside the range equals an independent count against the shared limits.
d. Two axes and no inset axes.
e. check4() passes identical paths and flags one value changed by 1e-6 relative.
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
import within_person_fig_v1 as W1  # noqa: E402
import within_person_fig_v2 as W2  # noqa: E402
import within_person_fig_v3 as W  # noqa: E402

ok = True


def cohort(seed, n=500, w=-0.008, x=-0.004, w_age=-0.004):
    """The generator of test_within_person_fig_v2.py (copied, since importing that test would run it)."""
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


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


s = cohort(3)
mu = float(s.loc[s.t == 0, "y"].mean())
cv, m = W1.curve(s, "y", mu)
pa = pd.concat([W2.path(m, a, mu) for a in W1.SEG_AGES], ignore_index=True)
tr = W1.trajectories(s, "y", mu)
w_, lo_, hi_, _ = M.rate_a(s, "y")
ra = (100 * w_ / mu, 100 * lo_ / mu, 100 * hi_ / mu)
tr2 = tr.assign(y=2 * tr.y)
pa2 = pa.assign(center_pct=2 * pa.center_pct, lo_pct=2 * pa.lo_pct, hi_pct=2 * pa.hi_pct)
panels = [("(a) made-up", tr, cv, pa, ra), ("(b) made-up", tr2, cv, pa2, ra)]

lim_a, lim_b = W.panel_limits(tr), W.panel_limits(tr2)
want = (min(lim_a[0], lim_b[0]), max(lim_a[1], lim_b[1]))
with tempfile.TemporaryDirectory() as d:
    png = Path(d) / "test_figure.png"
    clipped, n_axes, n_inset, ylims, labels = W.draw(panels, png)
    drawn = png.exists() and png.stat().st_size > 10_000

# a
report("a", lim_a != lim_b and all(tuple(map(float, y)) == tuple(map(float, want)) for y in ylims),
       f"v2 limits {lim_a} and {lim_b}, shared {want}, drawn {ylims}")

# b
good_b = True
for lab, p_ in zip(labels, (pa, pa2)):
    texts = [t for t, _, _ in lab]
    good_b &= texts == ["45", "60", "75"]
    for (t, x, y), a in zip(lab, W1.SEG_AGES):
        y0 = float(p_[(p_.age0 == a) & (p_.t == 0)].center_pct.iloc[0])
        good_b &= abs(x - (a - 1)) < 1e-12 and abs(y - y0) < 1e-12
report("b", good_b, f"labels {[[t for t, _, _ in lab] for lab in labels]}")

# c
indep = []
for t_ in (tr, tr2):
    ids = set(t_.Subject_ID[(t_.y < want[0]) | (t_.y > want[1])])
    indep.append(len(ids))
report("c", clipped == indep, f"drawn {clipped}, independent {indep}")

# d
report("d", drawn and n_axes == 2 and n_inset == 0, f"figure drawn {drawn}, axes {n_axes}, inset axes {n_inset}")

# e
stored = pd.concat([pa.assign(shell=W1.CELL[0], ROI=W1.CELL[1], metric=name, first_mean=mu) for name in W1.METRICS],
                   ignore_index=True)
two = [panels[0], panels[0]]
rep0, w0 = W.check4(two, [mu, mu], stored)
ch = stored.copy()
ch.loc[(ch.metric == W1.METRICS[1]) & (ch.age0 == 75.0) & (ch.t == 10.0), "hi"] *= 1 + 1e-6
rep1, w1 = W.check4(two, [mu, mu], ch)
n_want = 2 * len(W1.SEG_AGES) * len(W2.T_GRID) * len(W.PATH_Q) + 2
report("e", w0 == 0.0 and len(rep0) == n_want and w1 > W1.REL_TOL and int((~rep1.ok).sum()) == 1,
       f"identical {w0}, changed {w1:.2g}, values {len(rep0)}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
