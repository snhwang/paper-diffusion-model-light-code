"""Follow-up visits (V2-V4) of the model-light cohort, for the within-person (longitudinal) analysis.

For every participant of the first-visit cohort (HCP/v1_regions_b1500.csv), each later visit whose
DiffusionRecommended zip is present and complete (> 100 MB) is processed with exactly the per-scan code of
v1_cohort.py: one FLIRT+FNIRT registration of the JHU labels, order-6 SH fit of S/S0 per shell, the
band-power invariants, the integral needlet coherence, tensor FA/MD/AD/RD, b0 temporal SNR, head motion and
eddy outlier fraction, and the mean of every map in each of the 48 JHU labels. Age at the visit comes from
the AABC records (age_open, "90 or older" coded as 90).

Output (long, resumable, participant-level, keep out of any public repository under the AABC Data Use
Terms): HCP/followup_cohort.csv, one row per subject x visit x shell x label, same columns as v1_cohort.csv.
Usage: python followup_cohort.py [n_scans|all] [n_workers]     (defaults: all, 4)
Env: MODELLIGHT_DATA, RAWDWI_ROOT, ATLAS_DIR, SCRATCH_DIR, FOLLOWUP_OUT_CSV
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import v1_cohort as C  # noqa: E402

HCP = C.HCP
OUT = Path(os.environ.get("FOLLOWUP_OUT_CSV", str(HCP / "followup_cohort.csv")))
VISITS = ("V2", "V3", "V4")


def visit_ages():
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a.dropna(subset=["id_event"]).copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    a["visit"] = a.id_event.str.rsplit("_", n=1).str[1]
    a["age"] = pd.to_numeric(a.age_open.astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
    return a.drop_duplicates(["Subject_ID", "visit"]).set_index(["Subject_ID", "visit"]).age


def main():
    C.check_atlas()
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    base = pd.read_csv(HCP / "v1_regions_b1500.csv")
    base = base[base.ROI == "CR_all"][["Subject_ID", "sexn"]].drop_duplicates("Subject_ID")
    ages = visit_ages()
    jobs = []
    for r in base.itertuples():
        for v in VISITS:
            zp = C.ZIPROOT / f"{r.Subject_ID}_{v}_MR_DiffusionRecommended.zip"
            age = ages.get((r.Subject_ID, v))
            if zp.exists() and zp.stat().st_size > 100e6 and pd.notna(age):
                jobs.append((r.Subject_ID, float(age), r.sexn, str(zp), False, v))
    done = set()
    if OUT.exists():
        d = pd.read_csv(OUT, usecols=["Subject_ID", "visit"])
        done = set(zip(d.Subject_ID.astype(str), d.visit))
    jobs = [j for j in jobs if (j[0], j[5]) not in done]
    if n:
        jobs = jobs[:n]
    print(f"follow-up scans to process: {len(jobs)} (already done {len(done)}), workers={workers}", flush=True)
    errf = OUT.with_name(OUT.stem + "_errors.csv")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(C.one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                pd.DataFrame([{"Subject_ID": rows[0].get("Subject_ID") if rows else "", "error": err}]).to_csv(
                    errf, mode="a", header=not errf.exists(), index=False)
            else:
                pd.DataFrame(rows).reindex(columns=C.COLS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            if i % 10 == 0 or err:
                print(f"[{i}/{len(jobs)}] {err}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
