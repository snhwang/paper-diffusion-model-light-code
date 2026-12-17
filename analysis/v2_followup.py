"""Follow-up visits (V2-V4) with the per-scan code of the paper's first-visit cohort (v2_cohort.py).

Step 1 of PLAN_longitudinal_nk_v1.md (sha256 59bcff47, approved by Scott 2026-12-13, "Agree with plan.").
For every participant of the first-visit cohort (v2_cohort.cohort(), 1,370 scans), each later visit whose
DiffusionRecommended zip is present and complete (> 100 MB) and whose age is in the AABC records is processed with
v2_cohort.one, unchanged. That means the nonlinear registration only (as for every first-visit scan outside the
50-scan registration screen), the same needlet forms (standard needlets at the chosen B and the others), and the
same label means. The visit label and the age at that visit are set on the rows afterwards. v2_cohort.py is not
edited. Visit ages come from followup_cohort.visit_ages, as in the 2026-10-24 follow-up run.

Modes
  parity <k> <workers>   reruns k first-visit scans (spread over the age order, none from the registration screen)
                         through the same path and compares every value with v2_cohort.csv. Stops with exit 3 if a
                         row is missing or the largest relative difference exceeds PARITY_TOL.
  run all <workers>      processes every follow-up visit, resuming from a partial output.
  summary                counts per visit and errors (aggregates only).

Outputs (participant-level, they stay in diffusion/HCP and are never committed):
  HCP/v2_followup.csv, HCP/v2_followup_errors.csv, HCP/v2_followup_parity.csv
Printed output holds no participant IDs.
Env as v2_cohort.py, plus V2F_OUT_CSV.
"""
import os
import sys
import time
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v2_cohort as V                                            # noqa: E402
import v1_cohort as v1                                           # noqa: E402
from followup_cohort import visit_ages                           # noqa: E402

HCP = v1.HCP
OUT = Path(os.environ.get("V2F_OUT_CSV", str(HCP / "v2_followup.csv")))
PARITY_OUT = OUT.with_name(OUT.stem + "_parity.csv")
ERRF = OUT.with_name(OUT.stem + "_errors.csv")
VISITS = ("V2", "V3", "V4")
PARITY_TOL = 1e-10
KEYS = ["Subject_ID", "reg", "shell", "label"]
SKIP = {"Subject_ID", "visit", "age", "sexn", "reg", "reg_method", "shell", "label", "scan_sec"}


def stop(msg):
    print(f"STOP: {V.mask_ids(msg)}", flush=True)
    sys.exit(3)


def setup():
    """The preamble of v2_cohort.main: the needlet test, the atlas check, the forms and the column order."""
    r = subprocess.run([sys.executable, str(BASE / "test_standard_needlets.py")], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        stop("test_standard_needlets.py failed")
    print("test_standard_needlets.py passed", flush=True)
    v1.check_atlas()
    cand, src = V.chosen_candidate()
    forms = V.build_forms(cand)
    print(f"chosen {cand} (from {src}); forms {forms}", flush=True)
    cols = ["Subject_ID", "visit", "age", "sexn", "reg", "reg_q", "reg_method", "shell", "label", "nvox",
            "motion_rel", "outlier_frac", "scan_sec"] + V.BASE_MAPS + V.form_columns(forms)
    have = list(pd.read_csv(V.OUT, nrows=0).columns)
    if have != cols:
        stop("v2_cohort.csv has other columns than this run would write (forms changed?)")
    return forms, cols


def zip_ok(p):
    p = Path(p)
    return p.exists() and p.stat().st_size > 100e6


def followup_jobs(c, ages, forms, ziproot, ok=zip_ok):
    """One job per later visit with a complete zip and a known age. c holds Subject_ID and sexn. Returns the jobs
    (each the v2_cohort.one arguments plus visit) and the counts per visit."""
    jobs, counts = [], {}
    for v in VISITS:
        n_zip = n_age = 0
        for r in c.itertuples():
            zp = Path(ziproot) / f"{r.Subject_ID}_{v}_MR_DiffusionRecommended.zip"
            if not ok(zp):
                continue
            n_zip += 1
            age = ages.get((r.Subject_ID, v))
            if age is None or pd.isna(age):
                continue
            n_age += 1
            jobs.append(((r.Subject_ID, float(age), r.sexn, str(zp), False, forms), v))
        counts[v] = dict(zip_complete=n_zip, with_age=n_age)
    return jobs, counts


def relabel(rows, visit, age):
    for row in rows:
        row["visit"] = visit
        row["age"] = age
    return rows


def parity_pick(c, screen, k):
    """k first-visit scans spread over the age order, none from the registration screen."""
    d = c[~c.Subject_ID.astype(str).isin(screen)].reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(d) - 1, k).round().astype(int))
    return d.iloc[idx]


def parity_compare(new, ref):
    """Every value of the rerun against v2_cohort.csv, over the nonlinear-registration rows of the same scans.
    Returns (rows in ref, rows matched, largest relative difference, column of that difference)."""
    ref = ref[ref.Subject_ID.astype(str).isin(set(new.Subject_ID.astype(str))) & (ref.reg == "nonlin")]
    m = ref.merge(new, on=KEYS, how="left", suffixes=("", "_new"), indicator=True)
    matched = int((m._merge == "both").sum())
    worst, wcol = 0.0, ""
    for col in ref.columns:
        if col in SKIP or col not in new.columns:
            continue
        x = pd.to_numeric(m[col + "_new"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(m[col], errors="coerce").to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        rel = np.where(both_nan, 0.0, np.abs(x - y) / np.maximum(np.abs(y), 1e-300))
        rel = np.where(np.isnan(rel), np.inf, rel)
        if rel.size and rel.max() > worst:
            worst, wcol = float(rel.max()), col
    return len(ref), matched, worst, wcol


def run_jobs(jobs, cols, out, workers):
    nerr = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(V.one, a): (a, v) for a, v in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            a, v = futs[fu]
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                nerr += 1
                pd.DataFrame([{"Subject_ID": a[0], "visit": v, "error": err}]).to_csv(
                    ERRF, mode="a", header=not ERRF.exists(), index=False)
            else:
                rows = relabel(rows, v, a[1])
                pd.DataFrame(rows).reindex(columns=cols).to_csv(out, mode="a", header=not out.exists(), index=False)
            if i % 10 == 0 or err or i == len(jobs):
                print(f"[{i}/{len(jobs)}] {time.strftime('%H:%M:%S')} {v} {V.mask_ids(err)}", flush=True)
    return nerr


def parity(k, workers):
    forms, cols = setup()
    c, screen = V.cohort()
    pick = parity_pick(c, screen, k)
    if PARITY_OUT.exists():
        PARITY_OUT.unlink()
    jobs = [((r.Subject_ID, r.age, r.sexn, str(r.zip), False, forms), "V1") for r in pick.itertuples()]
    print(f"parity: {len(jobs)} first-visit scans, ages {pick.age.min():.0f} to {pick.age.max():.0f}", flush=True)
    nerr = run_jobs(jobs, cols, PARITY_OUT, workers)
    if nerr:
        stop(f"parity: {nerr} of {len(jobs)} scans failed")
    new = pd.read_csv(PARITY_OUT, low_memory=False)
    ref = pd.read_csv(V.OUT, low_memory=False)
    n_ref, matched, worst, wcol = parity_compare(new, ref)
    print(f"parity: rows in v2_cohort.csv {n_ref}, matched {matched}, largest relative difference {worst:.3g}"
          f" ({wcol or 'none'})", flush=True)
    if matched != n_ref or len(new) != n_ref:
        stop(f"parity: rows differ (v2_cohort {n_ref}, rerun {len(new)}, matched {matched})")
    if worst > PARITY_TOL:
        stop(f"parity: largest relative difference {worst:.3g} in {wcol} exceeds {PARITY_TOL}")
    print("parity passed", flush=True)


def run(workers):
    forms, cols = setup()
    if OUT.exists() and list(pd.read_csv(OUT, nrows=0).columns) != cols:
        stop("the partial output has other columns than this run would write")
    c, _ = V.cohort()
    jobs, counts = followup_jobs(c, visit_ages(), forms, v1.ZIPROOT)
    for v, n in counts.items():
        print(f"{v}: complete zips {n['zip_complete']}, with an age {n['with_age']}", flush=True)
    done = set()
    if OUT.exists():
        d = pd.read_csv(OUT, usecols=["Subject_ID", "visit"])
        done = set(zip(d.Subject_ID.astype(str), d.visit))
    jobs = [j for j in jobs if (str(j[0][0]), j[1]) not in done]
    print(f"follow-up scans to do {len(jobs)}, done {len(done)}, workers {workers}", flush=True)
    nerr = run_jobs(jobs, cols, OUT, workers)
    print(f"run done, {nerr} errors", flush=True)


def summary():
    d = pd.read_csv(OUT, usecols=["Subject_ID", "visit"]).drop_duplicates()
    per = d.groupby("visit").size().to_dict()
    n_people = d.Subject_ID.nunique()
    nerr = len(pd.read_csv(ERRF)) if ERRF.exists() else 0
    print(f"scans with results per visit {per}, participants with a follow-up scan {n_people}, errors {nerr}",
          flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if mode == "parity":
        parity(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif mode == "run":
        run(int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif mode == "summary":
        summary()
    else:
        stop(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
