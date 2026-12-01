"""
Extract per-subject head-motion from the HCP-A DiffusionRecommended zips for the
N=1379 cohort. Reads the upstream FSL eddy QC file
  <subj>_<visit>_MR/T1w/Diffusion/eddylogs/eddy_unwarped_images.eddy_restricted_movement_rms
(2 columns: RMS displacement relative to the first volume, and relative to the
previous volume) and records the mean of column 1 as the per-scan motion
summary. Motion is a property of the single multi-shell acquisition, so it is
identical for the b=1500 and b=3000 analyses.

Also records the eddy outlier burden: the percentage of slices flagged as
outliers in eddy_outlier_map (one row per scan, one column per slice; 1=outlier).

Output: HCP/motion_rms_n1379.csv
        (subject_id, visit, motion_rms, motion_rms_relprev, pct_outliers, status)
"""
import zipfile
import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent
ZIP_ROOTS = ["H:/", "P:/"]
man = pd.read_csv(BASE / "HCP" / "manifest_n1379_b1500.tsv", sep="\t")

rows = []
for i, r in man.iterrows():
    stem = f"{r.subject_id}_{r.visit}_MR_DiffusionRecommended.zip"
    zp = next((Path(root + stem) for root in ZIP_ROOTS if Path(root + stem).exists()), None)
    rec = dict(subject_id=r.subject_id, visit=r.visit,
               motion_rms=np.nan, motion_rms_relprev=np.nan, pct_outliers=np.nan, status="")
    if zp is None:
        rec["status"] = "no_zip"
    else:
        try:
            z = zipfile.ZipFile(zp)
            mem = [n for n in z.namelist() if n.endswith("eddy_restricted_movement_rms")]
            if not mem:
                rec["status"] = "no_rms"
            else:
                arr = np.array([[float(x) for x in ln.split()]
                                for ln in z.read(mem[0]).decode().strip().splitlines()])
                rec["motion_rms"] = float(arr[:, 0].mean())
                rec["motion_rms_relprev"] = float(arr[:, 1].mean())
                omem = [n for n in z.namelist() if n.endswith("eddy_outlier_map")]
                if omem:
                    vals = []
                    for ln in z.read(omem[0]).decode().splitlines():
                        p = ln.split()
                        if p and all(x in ("0", "1") for x in p):
                            vals.extend(int(x) for x in p)
                    if vals:
                        rec["pct_outliers"] = 100.0 * sum(vals) / len(vals)
                rec["status"] = "ok"
        except Exception as e:
            rec["status"] = f"err:{type(e).__name__}"
    rows.append(rec)
    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(man)}  ok={sum(x['status']=='ok' for x in rows)}", flush=True)

out = pd.DataFrame(rows)
out.to_csv(BASE / "HCP" / "motion_rms_n1379.csv", index=False)
ok = out[out.status == "ok"]
print(f"\ndone: {len(ok)}/{len(out)} extracted")
print(f"motion_rms (rel-first): mean={ok.motion_rms.mean():.3f} median={ok.motion_rms.median():.3f} "
      f"range=[{ok.motion_rms.min():.3f}, {ok.motion_rms.max():.3f}]")
print(f"pct_outliers: mean={ok.pct_outliers.mean():.3f} median={ok.pct_outliers.median():.3f} "
      f"range=[{ok.pct_outliers.min():.3f}, {ok.pct_outliers.max():.3f}]")
print("status counts:", out.status.value_counts().to_dict())
