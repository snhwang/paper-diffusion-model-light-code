"""Checks for the tensor-only noise injection (PLAN_noise_tensor_adrd_v2, sha256 075f031f, 19 Nov 2026).

The tensor-only run must repeat the earlier injections exactly, and must change only what the plan allows.
  inject  check (a): every scan x shell x k x model row of the new file has FA, noise power and sigma0 equal to
          noise_injection_v2.csv (rician, chi4) or noise_injection_v3.csv (avg4, avg5) within a relative 1e-9,
          and nvox equal exactly. --expect N requires N scans in the new file, and N = 50 also requires every
          earlier row to be present.
          check (b), with --summary: FA's sensitivity_median per model and shell equals the v2 and v3 summaries
          within a relative 1e-9.
  model   check (c): every value of reference_outputs/noise_model_check.csv equals the copy made before the rerun
          within a relative 1e-9, except r_nc of "gamma_inv | tensor". The only new rows are MD, AD and RD.
Writes HCP/check_noise_tensor_adrd_v1_<stage>.csv (aggregate, no participant IDs) and prints aggregates only.
Exit 0 when every check passes, 3 when one fails (a planned stop, stopcode=3). Any other exit is a crash.
Usage: MODELLIGHT_DATA=<dir holding HCP/> python check_noise_tensor_adrd_v1.py inject --new <file in HCP/>
           --expect N [--summary <file in HCP/>] --stage pilot|full
       MODELLIGHT_DATA=... python check_noise_tensor_adrd_v1.py model --before <file in HCP/> --stage model
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
TOL = 1e-9
OLD = {"rician": "noise_injection_v2.csv", "chi4": "noise_injection_v2.csv",
       "avg4": "noise_injection_v3.csv", "avg5": "noise_injection_v3.csv"}
OLD_SUMMARY = ["noise_injection_summary_v2.csv", "noise_injection_summary_v3.csv"]
KEY = ["Subject_ID", "model", "shell", "k"]


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    d[both_nan] = 0.0
    d[np.isnan(d)] = np.inf          # one NaN and one number
    return d


def inject(a):
    rows, ok = [], True
    new = pd.read_csv(HCP / a.new)
    n_scans = new.Subject_ID.nunique()
    rows.append(dict(check="a", item="scans in new file", value=n_scans, limit=a.expect, ok=n_scans == a.expect))
    old = pd.concat([pd.read_csv(HCP / f) for f in sorted(set(OLD.values()))], ignore_index=True)
    old = old[old.model.isin(OLD)]
    m = new.merge(old[KEY + ["FA", "noisepow", "sigma0", "nvox"]], on=KEY, how="left", suffixes=("", "_old"),
                  indicator=True)
    missing_old = int((m._merge == "left_only").sum())
    rows.append(dict(check="a", item="new rows without an earlier row", value=missing_old, limit=0,
                     ok=missing_old == 0))
    if a.expect == 50:
        mo = old.merge(new[KEY], on=KEY, how="left", indicator=True)
        missing_new = int((mo._merge == "left_only").sum())
        rows.append(dict(check="a", item="earlier rows missing from the new file", value=missing_new, limit=0,
                         ok=missing_new == 0))
    both = m[m._merge == "both"]
    for model, g in both.groupby("model"):
        for col in ("FA", "noisepow", "sigma0"):
            v = float(rel(g[col], g[col + "_old"]).max())
            rows.append(dict(check="a", item=f"{model} {col} max relative difference ({len(g)} rows)", value=v,
                             limit=TOL, ok=v <= TOL))
        nv = int((g.nvox != g.nvox_old).sum())
        rows.append(dict(check="a", item=f"{model} nvox mismatches", value=nv, limit=0, ok=nv == 0))
    for col in ("MD", "AD", "RD"):
        bad = int((~np.isfinite(new[col]) | (new[col] <= 0)).sum())
        rows.append(dict(check="a", item=f"{col} non-positive or missing values", value=bad, limit=0, ok=bad == 0))
    if a.summary:
        S = pd.read_csv(HCP / a.summary)
        O = pd.concat([pd.read_csv(HCP / f) for f in OLD_SUMMARY], ignore_index=True)
        f = lambda D: D[D.descriptor == "FA"].drop_duplicates(["model", "shell"])[["model", "shell", "sensitivity_median"]]
        mm = f(S).merge(f(O), on=["model", "shell"], how="left", suffixes=("", "_old"))
        v = float(rel(mm.sensitivity_median, mm.sensitivity_median_old).max())
        rows.append(dict(check="b", item=f"FA sensitivity_median max relative difference ({len(mm)} model x shell)",
                         value=v, limit=TOL, ok=v <= TOL))
    return rows


def model(a):
    rows = []
    key = ["model", "shell", "ROI", "desc"]
    before = pd.read_csv(HCP / a.before)
    after = pd.read_csv(BASE / "reference_outputs" / "noise_model_check.csv")
    m = before.merge(after, on=key, how="left", suffixes=("", "_new"), indicator=True)
    lost = int((m._merge == "left_only").sum())
    rows.append(dict(check="c", item="earlier rows missing after the rerun", value=lost, limit=0, ok=lost == 0))
    m = m[m._merge == "both"]
    tensor_row = m.desc == "gamma_inv | tensor"
    for col in ("sensitivity", "share", "r", "r_nc"):
        sel = ~tensor_row if col == "r_nc" else np.ones(len(m), bool)
        v = float(rel(m.loc[sel, col + "_new"], m.loc[sel, col]).max())
        rows.append(dict(check="c", item=f"{col} max relative difference ({int(sel.sum())} rows)", value=v,
                         limit=TOL, ok=v <= TOL))
    added = after.merge(before[key], on=key, how="left", indicator=True)
    added = added[added._merge == "left_only"]
    extra = sorted(set(added.desc) - {"MD", "AD", "RD"})
    rows.append(dict(check="c", item="new rows other than MD, AD and RD", value=len(extra), limit=0, ok=not extra))
    rows.append(dict(check="c", item="new MD, AD and RD rows", value=len(added), limit=float("nan"), ok=True))
    t = m[tensor_row & (m.model == "avg5")]
    for r in t.itertuples():
        rows.append(dict(check="c (report)", item=f"avg5 b{r.shell} {r.ROI} gamma_inv | tensor r_nc before {r.r_nc:+.4f}",
                         value=r.r_nc_new, limit=float("nan"), ok=True))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inject", "model"])
    ap.add_argument("--new")
    ap.add_argument("--expect", type=int)
    ap.add_argument("--summary")
    ap.add_argument("--before")
    ap.add_argument("--stage", required=True)
    a = ap.parse_args()
    rows = inject(a) if a.mode == "inject" else model(a)
    out = pd.DataFrame(rows)
    out.to_csv(HCP / f"check_noise_tensor_adrd_v1_{a.stage}.csv", index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    print(out.to_string(index=False))
    if out.ok.all():
        print("ALL CHECKS PASS")
        return 0
    print("CHECK FAILED: stop and report to Scott before using any output (plan step 4)")
    return 3


if __name__ == "__main__":
    sys.exit(main())
