"""Test of invariant_split_v1.py on made-up data (PLAN_invariant_split_v2.md, sha256 67817463, section 4 step 2).

No study data is read. The script makes a small inv_cohort-style table (200 made-up people "FAKE0000" to "FAKE0199",
both shells, the 9 labels of the seven core regions, the 25 Z columns in the order of
reference_outputs/zucchelli_set_v1.csv, 6 S columns) and a site table, in a temporary folder, then runs:
  1. invariant_compare_v1.py on it (K mode), as the v1 output to reproduce
  2. invariant_split_v1.py against that output: exit 0, "reproduction OK", 8 tests x 14 cells in the output
  3. invariant_split_v1.py against a copy of the v1 output with one K | base+Z gain moved by a relative 1e-8:
     exit 3 and no output file (the reproduction check stops it)
  4. invariant_split_v1.py on data where Z_222 equals Z_22: exit 3 (rank-deficient design) and no output file
Prints one PASS or FAIL line per check and exits 1 if any fails. The temporary folder is removed at the end.
Usage: python analysis/test_invariant_split.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
LABELS = [3, 4, 5, 23, 24, 25, 26, 27, 28]
N = 200


def make(tmp, tie=False):
    rng = np.random.default_rng(1)
    zn = pd.read_csv(BASE / "reference_outputs" / "zucchelli_set_v1.csv").name.tolist()
    people = [f"FAKE{i:04d}" for i in range(N)]
    age = rng.uniform(36, 90, N)
    sexn = rng.integers(0, 2, N)
    mot = rng.gamma(2.0, 0.1, N)
    out = rng.uniform(0, 0.02, N)
    rows = []
    for shell in (1500, 3000):
        for lab in LABELS:
            a = (age - 60) / 15
            d = dict(Subject_ID=people, shell=shell, label=lab, reg="nonlin", nvox=rng.integers(50, 500, N),
                     age=age, sexn=sexn, motion_rel=mot, outlier_frac=out,
                     FA=0.45 - 0.03 * a + rng.normal(0, 0.03, N), MD=7e-4 + 2e-5 * a + rng.normal(0, 2e-5, N),
                     AD=1.2e-3 + rng.normal(0, 5e-5, N), RD=4.5e-4 + 2e-5 * a + rng.normal(0, 2e-5, N),
                     gamma_B2p5_s1=np.clip(0.65 - 0.02 * a + rng.normal(0, 0.03, N), 0.4, 0.9),
                     gamma_B2p5_s2=np.clip(0.60 - 0.01 * a + rng.normal(0, 0.03, N), 0.4, 0.9))
            for k, z in enumerate(zn):
                d[z] = rng.normal(0, 1, N) + (0.3 * a if k % 5 == 0 else 0.0)
            if tie:
                d["Z_222"] = d["Z_22"]
            for k in range(6):
                d[f"S_{k + 1}"] = rng.normal(0, 1, N) + (0.2 * a if k == 0 else 0.0)
            rows.append(pd.DataFrame(d))
    V = pd.concat(rows, ignore_index=True)
    inv = tmp / ("inv_tie.csv" if tie else "inv.csv")
    V.to_csv(inv, index=False)
    site = tmp / "site.csv"
    pd.DataFrame(dict(Subject_ID=people, site=rng.choice(["A", "B", "C", "D"], N))).to_csv(site, index=False)
    return inv, site


def run(script, env):
    e = dict(os.environ, MODELLIGHT_COHORT="v2", MODELLIGHT_MEASURE="K", **env)
    p = subprocess.run([sys.executable, "-E", "-B", str(BASE / script)], env=e, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    tmp = Path(tempfile.mkdtemp(prefix="inv_split_test_"))
    results = []
    try:
        inv, site = make(tmp)
        v1 = tmp / "v1.csv"
        code, txt = run("invariant_compare_v1.py", dict(INV_COHORT_CSV=str(inv), INV_SITE_CSV=str(site),
                                                         INV_COMPARE_OUT=str(v1)))
        results.append(("v1 on made-up data exits 0 and writes its output", code == 0 and v1.exists()))
        out = tmp / "split.csv"
        code, txt = run("invariant_split_v1.py", dict(INV_COHORT_CSV=str(inv), INV_SITE_CSV=str(site),
                                                      INV_COMPARE_REF=str(v1), INV_SPLIT_OUT=str(out)))
        ok = code == 0 and "reproduction OK" in txt and out.exists()
        if ok:
            T = pd.read_csv(out)
            ok = len(T) == 8 * 14 and T.test.nunique() == 8 and set(T.groupby("test").size()) == {14}
            ok = ok and set(T[T.test == "H | base+K"].q) == {21} and set(T[T.test == "P | base+K"].q) == {4}
        results.append(("split exits 0, reproduces v1 within 1e-10, writes 8 tests x 14 cells, H has 21 and P 4 "
                        "columns", ok))
        print(txt[txt.find("reproduction against"):].split("\n")[0] if "reproduction against" in txt else txt[-2000:])
        bad = tmp / "v1_bad.csv"
        R = pd.read_csv(v1)
        i = R.index[R.test == "K | base+Z"][0]
        R.loc[i, "gain"] = R.loc[i, "gain"] * (1 + 1e-8)
        R.to_csv(bad, index=False)
        out2 = tmp / "split_bad.csv"
        code, txt = run("invariant_split_v1.py", dict(INV_COHORT_CSV=str(inv), INV_SITE_CSV=str(site),
                                                      INV_COMPARE_REF=str(bad), INV_SPLIT_OUT=str(out2)))
        results.append(("a 1e-8 change in v1's output stops it (exit 3, nothing written)",
                        code == 3 and not out2.exists() and "reproduction above" in txt))
        inv_t, _ = make(tmp, tie=True)
        out3 = tmp / "split_tie.csv"
        code, txt = run("invariant_split_v1.py", dict(INV_COHORT_CSV=str(inv_t), INV_SITE_CSV=str(site),
                                                      INV_COMPARE_REF=str(v1), INV_SPLIT_OUT=str(out3)))
        results.append(("a rank-deficient design stops it (exit 3, nothing written)",
                        code == 3 and not out3.exists() and "rank-deficient" in txt))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for name, ok in results:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if len(results) != 4 or not all(ok for _, ok in results):
        print("TEST FAILED")
        sys.exit(1)
    print("ALL PASS")


if __name__ == "__main__":
    main()
