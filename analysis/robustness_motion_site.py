"""Motion + site robustness check for the Information Theory of Directional
Diffusion paper.

Reviewers of aging dMRI routinely ask whether age associations are confounded by
(a) head motion — older subjects move more — and (b) scanner site. This script:

  1. Extracts per-subject head motion from the HCP-A DiffusionRecommended zips.
     Motion = FSL eddy's restricted movement RMS
     (T1w/Diffusion/eddylogs/eddy_unwarped_images.eddy_restricted_movement_rms),
     two columns per volume: col1 = RMS vs the first volume (absolute), col2 =
     RMS vs the previous volume (relative). We summarize each subject by the mean
     over volumes -> avg_abs_motion, avg_rel_motion. Cached to
     HCP/motion_rms_n1379.csv so the (slow) zip pass runs only once.
  2. Merges scanner site from the AABC demographics (keyed by id_event = Subject_ID_V1).
  3. Re-runs the primary CR_all age associations, comparing the paper's model
     (metric ~ age | sex) against the motion+site-adjusted model
     (metric ~ age | sex + motion + site). Partial correlation is computed by
     residualizing both the metric and age on the covariates (handles the
     categorical site cleanly), so the "sex-only" number reproduces the paper's
     reported partial r.

Run:  DTI zips on H:/ and P:/ ;  python robustness_motion_site.py [--bval 1500]
"""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import os
BASE = Path(os.environ.get("MODELLIGHT_DATA", "."))
HCP = BASE / "HCP"
DEMOG = HCP / "AABC2_subjects_2026_02_05_14_29_11.csv"
ZIP_DRIVES = ["H:/", "P:/"]
RMS_MEMBER = "T1w/Diffusion/eddylogs/eddy_unwarped_images.eddy_restricted_movement_rms"

# CR_all primary metrics (paper column -> label). PR_ang/N and H_D are the two
# pre-specified primaries; FA and CDCI_D are reported alongside.
METRICS = {
    "PR_ang_norm_mean": "PR_ang/N",
    "H_ang_norm_mean": "H~_D",
    "FA_mean": "FA",
    "CDCI_mean": "CDCI_D",
}


def zip_path(subject_id: str, visit: str) -> str | None:
    fn = f"{subject_id}_{visit}_MR_DiffusionRecommended.zip"
    for drv in ZIP_DRIVES:
        p = drv + fn
        if os.path.exists(p):
            return p
    return None


def extract_motion(subjects: list[tuple[str, str]], cache: Path) -> pd.DataFrame:
    """Return DataFrame[Subject_ID, avg_abs_motion, avg_rel_motion]. Cached."""
    if cache.exists():
        print(f"[motion] using cache {cache.name}")
        c = pd.read_csv(cache)
        # Normalize to canonical columns. The shared motion cache uses
        # subject_id / motion_rms (abs) / motion_rms_relprev (rel) / status.
        ren = {"subject_id": "Subject_ID", "motion_rms": "avg_abs_motion",
               "motion_rms_relprev": "avg_rel_motion"}
        c = c.rename(columns={k: v for k, v in ren.items() if k in c.columns})
        if "status" in c.columns:
            c = c[c["status"] == "ok"]
        return c[["Subject_ID", "avg_abs_motion", "avg_rel_motion"]]

    rows, missing, bad = [], [], []
    for i, (sid, vis) in enumerate(subjects, 1):
        zp = zip_path(sid, vis)
        if zp is None:
            missing.append(sid)
            continue
        member = f"{sid}_{vis}_MR/{RMS_MEMBER}"
        try:
            with zipfile.ZipFile(zp) as z:
                with z.open(member) as fh:
                    arr = np.loadtxt(fh)
            # rows = volumes, col0 = abs, col1 = rel
            rows.append({
                "Subject_ID": sid,
                "avg_abs_motion": float(np.mean(arr[:, 0])),
                "avg_rel_motion": float(np.mean(arr[:, 1])),
                "n_vols": int(arr.shape[0]),
            })
        except (KeyError, ValueError, OSError) as e:
            bad.append((sid, str(e)))
        if i % 100 == 0:
            print(f"[motion] {i}/{len(subjects)}")

    df = pd.DataFrame(rows)
    df.to_csv(cache, index=False)
    print(f"[motion] extracted={len(df)} missing_zip={len(missing)} unreadable={len(bad)}")
    if bad:
        print("        first unreadable:", bad[:3])
    return df


def load_site() -> pd.DataFrame:
    # the release file used for the paper, else the newest AABC2_subjects_*.csv (as v1_cohort.py does)
    demog = DEMOG if DEMOG.exists() else sorted(HCP.glob("AABC2_subjects_*.csv"))[-1]
    d = pd.read_csv(demog, low_memory=False)
    # id_event is Subject_ID_Visit (e.g. HCAxxxxxxx_V1)
    d["Subject_ID"] = d["id_event"].str.rsplit("_", n=1).str[0]
    d["visit"] = d["id_event"].str.rsplit("_", n=1).str[1]
    d = d[d["visit"] == "V1"][["Subject_ID", "site", "scanner"]].drop_duplicates("Subject_ID")
    return d


def residualize(y: np.ndarray, X: pd.DataFrame) -> np.ndarray:
    """Residuals of y on design X (with intercept). X may hold categorical dummies."""
    Xd = np.column_stack([np.ones(len(X)), X.values.astype(float)])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return y - Xd @ beta


def partial_r(df: pd.DataFrame, metric: str, covars: list[str]) -> tuple[float, float, int]:
    """Partial correlation of metric with Age, controlling for covars.
    Categorical covars (object dtype) are one-hot encoded (drop first)."""
    cols = ["Age", metric] + covars
    sub = df[cols].dropna()
    n = len(sub)
    # build covariate design (numeric + dummied categoricals)
    parts = []
    for c in covars:
        if pd.api.types.is_numeric_dtype(sub[c]):
            parts.append(sub[[c]].astype(float))
        else:  # categorical (Sex, site) -> one-hot, drop first
            parts.append(pd.get_dummies(sub[c], prefix=c, drop_first=True).astype(float))
    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=sub.index)
    ry = residualize(sub[metric].to_numpy(float), X)
    ra = residualize(sub["Age"].to_numpy(float), X)
    r, _ = stats.pearsonr(ra, ry)
    # p-value with df reduced by number of covariate columns
    k = X.shape[1]
    dof = n - 2 - k
    t = r * np.sqrt(dof / max(1e-12, 1 - r * r))
    p = 2 * stats.t.sf(abs(t), dof)
    return r, p, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bval", type=int, default=1500)
    args = ap.parse_args()

    metrics_csv = HCP / f"cr_metrics_long_b{args.bval}_n1379.csv"
    df = pd.read_csv(metrics_csv)
    cr = df[df["ROI"] == "CR_all"].copy()
    # HCP-A top-codes age as the string "90 or older" -> 90 (ages span 36-90)
    cr["Age"] = pd.to_numeric(
        cr["Age"].astype(str).str.replace("90 or older", "90", regex=False),
        errors="coerce")
    print(f"[data] {metrics_csv.name}  CR_all rows={len(cr)}")

    subjects = list(cr[["Subject_ID"]].drop_duplicates()["Subject_ID"])
    # visit is V1 for the n1379 cohort; confirm via manifest ordering not needed here
    subj_vis = [(s, "V1") for s in subjects]

    motion = extract_motion(subj_vis, HCP / "motion_rms_n1379.csv")
    site = load_site()

    m = cr.merge(motion, on="Subject_ID", how="left").merge(site, on="Subject_ID", how="left")
    n_full = m.dropna(subset=["avg_rel_motion", "site"]).shape[0]
    print(f"[merge] with motion+site: {n_full}/{len(m)} subjects complete")

    # context: does motion track age? does site?
    mm = m.dropna(subset=["avg_rel_motion", "Age"])
    r_ma, p_ma = stats.pearsonr(mm["Age"], mm["avg_rel_motion"])
    print(f"\n[context] motion (avg_rel) vs Age:  r={r_ma:+.3f}  p={p_ma:.2e}  (n={len(mm)})")
    print("[context] mean rel motion by site:")
    print(m.groupby("site")["avg_rel_motion"].agg(["mean", "count"]).to_string())

    print("\n" + "=" * 74)
    print(f"CR_all  age associations  (b={args.bval})   partial r [p]")
    print("=" * 74)
    print(f"{'metric':<10}  {'sex only (paper)':<22}  {'+ motion + site':<22}  {'n'}")
    print("-" * 74)
    for col, label in METRICS.items():
        if col not in m.columns:
            print(f"{label:<10}  (column {col} absent)")
            continue
        r0, p0, n0 = partial_r(m, col, ["Sex"])
        r1, p1, n1 = partial_r(m, col, ["Sex", "avg_rel_motion", "site"])
        print(f"{label:<10}  r={r0:+.3f} [{p0:.1e}]        r={r1:+.3f} [{p1:.1e}]        {n1}")
    print("=" * 74)
    print("avg_rel_motion = mean FSL-eddy restricted movement RMS vs previous volume.")
    print("site = AABC acquisition site (categorical, one-hot).")


if __name__ == "__main__":
    main()
