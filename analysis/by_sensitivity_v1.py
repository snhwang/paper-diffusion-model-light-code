"""Benjamini-Yekutieli sensitivity check for the BH-FDR families (PLAN_by_sensitivity_v1.md in the paper repo,
sha256 5ff204b6, approved by Scott 2026-12-06 01:28 EST).

BH controls the false-discovery rate for independent or positively dependent tests. The cells of each family are
strongly correlated and the tests are two-sided, so BY (valid under any dependence) is applied as a sensitivity check.
BH stays the reported method. For m tests BY q = min(1, c(m) * BH q) with c(m) = 1 + 1/2 + ... + 1/m.

Families, each per shell with 70 cells (10 descriptors in 7 regions), exactly as BH is applied in v1_analysis.py:
  grid  raw age partial r                    v1_grid.csv       p       (stored BH q in column q)
  cond  age partial r given the 2nd-order tensor  v1_condition.csv  p_cond  (stored BH q in column q_cond)
  sex   age x sex interaction                v1_sex.csv        p_int   (stored BH q in column q)
Checks (exit 3, planned stop): input sha256 as in the plan, BH from the stored p matches the stored q within 1e-12,
and BY q = min(1, c(70) * BH q) within 1e-12.
Inputs: analysis/reference_outputs/v1_{grid,condition,sex}.csv (aggregate, no IDs).
Output: analysis/reference_outputs/by_sensitivity_v1.csv (aggregate, no IDs).
Stage C (7 Dec 2026, PLAN_stage_c_needlets_v1 05ebd32b, step C4): file names and the gamma construction come
from paper_setting.py. MODELLIGHT_COHORT=v2 (default) reads and writes the v2_ files (standard needlets,
B = 2.5). MODELLIGHT_COHORT=v1 is the earlier record, unchanged.
In v2 each family has 63 cells per shell (9 descriptors in 7 regions, scale 0 left out), the inputs are
reference_outputs/v2_{grid,condition,sex}.csv, their hashes are printed (the plan pinned only the v1 files), and
the output is reference_outputs/v2_by_sensitivity_v1.csv.
Usage: python analysis/by_sensitivity_v1.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sh_needlet_computation"))
import paper_setting as PS  # noqa: E402

REF = Path(__file__).resolve().parent / "reference_outputs"
SHA = {"v1_grid.csv": "a68bb4fe0cb5b3cb57cdc323d548acfc2c83a7d834f14f3cc9a8ca43a2d3006d",
       "v1_condition.csv": "5811efce01908c600a2610a4f17c4b4a7169f785a877f37dd64d6ac6d3fac0af",
       "v1_sex.csv": "de9f74570afe414857a41661eb3345eb6726b08da0f08d59ce36b019eddf3e7b"}
FAMILIES = [("grid", PS.name("v1_grid.csv"), "p", "q", "r"),
            ("cond", PS.name("v1_condition.csv"), "p_cond", "q_cond", "r_cond"),
            ("sex", PS.name("v1_sex.csv"), "p_int", "q", None)]
M = 7 * (7 + len(PS.SCALES))      # cells per family and shell: 70 in v1, 63 in v2
TOL = 1e-12


def stop(msg):
    print("STOP:", msg)
    sys.exit(3)


def main():
    print(f"cohort {PS.TAG}, gamma from {PS.LABEL}")
    for _, f, *_ in FAMILIES:
        got = hashlib.sha256((REF / f).read_bytes()).hexdigest()
        if PS.TAG == "v1" and got != SHA[f]:
            stop(f"{f} sha256 {got[:8]} differs from the plan's {SHA[f][:8]}")
        print(f"  {f} sha256 {got[:8]}")
    rows = []
    for fam, f, pcol, qcol, rcol in FAMILIES:
        D = pd.read_csv(REF / f)
        name = "metric" if "metric" in D.columns else "col"
        for shell, d in D.groupby("shell"):
            m = len(d)
            if m != M:
                stop(f"{fam} b{shell} has {m} cells, expected {M}")
            p = d[pcol].to_numpy(float)
            q_bh = multipletests(p, method="fdr_bh")[1]
            if np.max(np.abs(q_bh - d[qcol].to_numpy(float))) > TOL:
                stop(f"{fam} b{shell}: BH from the stored p does not match the stored {qcol}")
            q_by = multipletests(p, method="fdr_by")[1]
            c = float(np.sum(1.0 / np.arange(1, m + 1)))
            if np.max(np.abs(q_by - np.minimum(1.0, c * q_bh))) > TOL:
                stop(f"{fam} b{shell}: BY q is not min(1, c(m) * BH q)")
            for i, x in enumerate(d.itertuples(index=False)):
                rows.append(dict(shell=shell, family=fam, ROI=x.ROI, metric=getattr(x, name),
                                 r=(getattr(x, rcol) if rcol else np.nan), p=p[i], q_bh=q_bh[i], q_by=q_by[i],
                                 pass_bh=bool(q_bh[i] < 0.05), pass_by=bool(q_by[i] < 0.05)))
    out = pd.DataFrame(rows)
    out.to_csv(REF / PS.name("by_sensitivity_v1.csv"), index=False)
    c = np.sum(1.0 / np.arange(1, M + 1))
    print(f"c({M}) = {c:.4f}; a cell passes BY when its BH q < {0.05 / c:.4f}")
    print("checks passed: input hashes, BH reproduces the stored q, BY = min(1, c * BH)\n")
    for (fam, shell), d in out.groupby(["family", "shell"], sort=False):
        lost = d[d.pass_bh & ~d.pass_by]
        print(f"{fam:4s} b{shell}: BH {int(d.pass_bh.sum())}/{M}, BY {int(d.pass_by.sum())}/{M}, "
              f"lost {len(lost)}")
        for x in lost.sort_values("q_bh").itertuples():
            print(f"      {x.metric:12s} {x.ROI:8s} r={x.r:+.3f}  q_BH={x.q_bh:.3g}  q_BY={x.q_by:.3g}")
    print(f"\nwrote reference_outputs/{PS.name('by_sensitivity_v1.csv')}")


if __name__ == "__main__":
    main()
