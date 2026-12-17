"""Made-up-data test of v2_followup.py (PLAN_longitudinal_nk_v1, Step 1). No study data is read.

a. followup_jobs keeps a visit only with a complete zip and a known age, and counts both.
b. relabel sets the visit and the age on every row.
c. parity_pick spreads k scans over the age order and skips the registration screen.
d. parity_compare finds no difference for identical tables, finds a planted 1e-8 relative change, and reports a
   missing row as unmatched.
Exit 0 if all pass, 1 otherwise.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_followup as F  # noqa: E402

ok = True


def report(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


rng = np.random.default_rng(7)
ids = [f"P{i:03d}" for i in range(20)]
c = pd.DataFrame({"Subject_ID": ids, "sexn": rng.integers(0, 2, 20).astype(float),
                  "age": np.sort(rng.integers(36, 91, 20)).astype(float)})
c["zip"] = [f"/z/{s}_V1_MR_DiffusionRecommended.zip" for s in ids]

# a. zips: P000-P009 have V2, P000-P004 have V3, P000 has V4. Ages are missing for P009 V2.
have = {(s, "V2") for s in ids[:10]} | {(s, "V3") for s in ids[:5]} | {("P000", "V4")}
ages = pd.Series({(s, v): 50.0 for s, v in have if (s, v) != ("P009", "V2")})
ages.index = pd.MultiIndex.from_tuples(ages.index)
okf = lambda p: (Path(p).name.split("_")[0], Path(p).name.split("_")[1]) in have
jobs, counts = F.followup_jobs(c, ages, {"f": 1}, "/z", ok=okf)
want = {"V2": dict(zip_complete=10, with_age=9), "V3": dict(zip_complete=5, with_age=5),
        "V4": dict(zip_complete=1, with_age=1)}
args_ok = all(a[4] is False and a[5] == {"f": 1} and a[3].endswith(f"_{v}_MR_DiffusionRecommended.zip")
              for a, v in jobs)
report("a", counts == want and len(jobs) == 15 and args_ok, f"counts {counts}, jobs {len(jobs)}")

# b.
rows = F.relabel([{"visit": "V1", "age": 40.0}, {"visit": "V1", "age": 40.0}], "V3", 47.0)
report("b", all(r["visit"] == "V3" and r["age"] == 47.0 for r in rows))

# c.
screen = {"P000", "P019", "P010"}
pick = F.parity_pick(c, screen, 5)
report("c", len(pick) == 5 and not set(pick.Subject_ID) & screen
       and pick.age.is_monotonic_increasing and pick.Subject_ID.iloc[0] == "P001"
       and pick.Subject_ID.iloc[-1] == "P018", f"picked {list(pick.Subject_ID)}")

# d.
ref = pd.DataFrame([dict(Subject_ID=s, visit="V1", age=50.0, sexn=0.0, reg=reg, reg_q=0.9, reg_method="fnirt",
                         shell=sh, label=L, nvox=100, motion_rel=0.1, outlier_frac=0.01, scan_sec=180.0,
                         FA=rng.random(), gamma_B2p5=rng.random())
                    for s in ids[:3] for reg in ("nonlin", "lin") for sh in (1500, 3000) for L in (25, 26)])
ref = ref[~((ref.Subject_ID != "P000") & (ref.reg == "lin"))]
new = ref[ref.reg == "nonlin"].copy()
new["scan_sec"] = 999.0
n, m, w, col = F.parity_compare(new, ref)
d1 = n == 12 and m == 12 and w == 0.0
new2 = new.copy(); new2.iloc[3, new2.columns.get_loc("gamma_B2p5")] *= 1 + 1e-8
n2, m2, w2, col2 = F.parity_compare(new2, ref)
d2 = 5e-9 < w2 < 2e-8 and col2 == "gamma_B2p5" and w2 > F.PARITY_TOL
new3 = new.iloc[1:].copy()
n3, m3, w3, col3 = F.parity_compare(new3, ref)
d3 = n3 == 12 and m3 == 11 and w3 == np.inf
report("d", d1 and d2 and d3, f"identical {w}, planted {w2:.3g} in {col2}, missing row matched {m3} of {n3}")

print("all passed" if ok else "a check failed", flush=True)
sys.exit(0 if ok else 1)
