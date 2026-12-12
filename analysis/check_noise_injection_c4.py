"""Check the Stage C noise-injection rerun against the earlier runs (PLAN_stage_c_needlets_v1 05ebd32b, step C4,
written 2026-12-07).

The C4 run (noise_injection.py, MODELLIGHT_COHORT=v2, all four models, HCP/v2_noise_injection.csv) changes only the
gamma windows. Each model keeps its own seeded noise stream, so every other column must repeat the earlier runs:
  rician and chi4 against HCP/noise_injection_v2.csv (5 Nov 2026)
  avg4 and avg5 against HCP/noise_injection_v3.csv (5 Nov 2026)
  MD, AD and RD against HCP/noise_injection_v4_tensor.csv (job 471, 21 Nov 2026), every model
Rows are matched on scan, model, shell and k. Integer columns (nvox) must be equal. Other columns must agree to a
relative REL_TOL, since the earlier runs may have used another Python build (the v4 run found FA equal to 2e-14).
It also checks that the run has every scan, model, shell and k, and that the gamma columns are filled.
Exit 3 (planned stop) on any failure. Prints aggregates only.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python check_noise_injection_c4.py [--in FILE] [--scans N]
       (--in a file name inside HCP/, default v2_noise_injection.csv. --scans 2 for the 2-scan pilot.)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
NEW = HCP / "v2_noise_injection.csv"
REL_TOL = 1e-6
KEY = ["Subject_ID", "model", "shell", "k"]
SHAPE = ["FA", "R_aniso", "H_SH_bp", "H_aniso_bp", "PR_aniso_bp", "CDCI_bp", "E2_frac", "Ege4_frac",
         "noisepow", "sigma0", "age"]
TENSOR = ["MD", "AD", "RD"]
GAMMA = ["gamma_inv", "gamma_inv_scale1", "gamma_inv_scale2"]
N_SCANS, MODELS, SHELLS, KS = 50, ["rician", "chi4", "avg4", "avg5"], [1500, 3000], [0.0, 0.25, 0.5, 1.0]


def compare(new, old, cols, label, bad):
    m = new.merge(old[KEY + [c for c in cols + ["nvox"] if c in old.columns]], on=KEY, suffixes=("", "_old"))
    exp = old[old.model.isin(new.model.unique())]
    if len(m) != len(exp):
        bad.append(f"{label}: {len(m)} rows matched of {len(exp)}")
    worst = {}
    for c in cols:
        if f"{c}_old" not in m:
            bad.append(f"{label}: no column {c}")
            continue
        a, b = m[c].to_numpy(float), m[f"{c}_old"].to_numpy(float)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
        worst[c] = float(np.nanmax(rel)) if len(rel) else np.nan
        if np.isnan(a).sum() != np.isnan(b).sum() or worst[c] > REL_TOL:
            bad.append(f"{label}: {c} differs (largest relative {worst[c]:.1e})")
    if "nvox_old" in m and not (m.nvox == m.nvox_old).all():
        bad.append(f"{label}: nvox differs in {int((m.nvox != m.nvox_old).sum())} rows")
    top = max(worst, key=lambda c: worst[c]) if worst else None
    print(f"  {label:34s} rows {len(m):5d}  largest relative difference {worst.get(top, np.nan):.1e} ({top})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=NEW.name)
    ap.add_argument("--scans", type=int, default=N_SCANS)
    a = ap.parse_args()
    bad = []
    N = pd.read_csv(HCP / a.inp)
    n_scan = N.Subject_ID.nunique()
    full = len(N) == a.scans * len(MODELS) * len(SHELLS) * len(KS)
    cells = N.groupby(KEY).size()
    print(f"C4 injection: {n_scan} scans, {len(N)} rows, models {sorted(N.model.unique())}")
    if n_scan != a.scans or not full or (cells != 1).any():
        bad.append(f"run is not complete or has duplicates ({n_scan} scans, {len(N)} rows)")
    if set(N.model) != set(MODELS) or set(N.shell) != set(SHELLS) or set(N.k) != set(KS):
        bad.append("models, shells or k differ from the plan")
    miss = [c for c in GAMMA if c not in N or N[c].isna().any()]
    if miss or "gamma_inv_scale0" in N:
        bad.append(f"gamma columns wrong (missing or empty {miss}, scale0 present {'gamma_inv_scale0' in N})")
    for f, models in (("noise_injection_v2.csv", ["rician", "chi4"]), ("noise_injection_v3.csv", ["avg4", "avg5"])):
        old = pd.read_csv(HCP / f)
        if "model" not in old:
            old["model"] = "rician"
        old = old[old.Subject_ID.isin(N.Subject_ID)]
        compare(N[N.model.isin(models)], old[old.model.isin(models)], SHAPE, f"{'/'.join(models)} vs {f}", bad)
    old = pd.read_csv(HCP / "noise_injection_v4_tensor.csv")
    compare(N, old[old.Subject_ID.isin(N.Subject_ID)], TENSOR + ["FA"], "MD/AD/RD/FA vs noise_injection_v4_tensor", bad)
    for c in GAMMA:
        k0 = N[N.k == 0]
        print(f"  {c:18s} at k = 0: mean {k0[c].mean():.4f}, range {k0[c].min():.4f} to {k0[c].max():.4f}")
    if bad:
        print("FAIL: " + "; ".join(bad))
        sys.exit(3)
    print("PASS: complete, and every column other than gamma repeats the earlier runs")


if __name__ == "__main__":
    main()
