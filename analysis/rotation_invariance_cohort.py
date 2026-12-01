"""Validate the rotation-invariant needlet coherence on real HCP-A data.

For an age-spanning subset, recompute BOTH the original cubature-based gamma_avg
and the rotation-invariant gamma (invariant_needlet.invariant_coherence) from the
DiffusionRecommended data (T1w/ACPC space, b=1500 shell), extract CR_all ROI means
via JHU atlas registration, and compare their sex-adjusted age correlations.

Question: does the rotation-invariant reformulation preserve (or strengthen) the
corona-radiata aging signal? If invariant gamma tracks age like the original, the
descriptor can be made orientation-independent without losing its meaning.

Reads DiffusionRecommended zips from H:\\. Writes HCP/rotation_invariance_cohort.csv.
Usage: python rotation_invariance_cohort.py [n_subjects]
"""
import os
import sys
import zipfile
import tempfile
import shutil
import logging
from pathlib import Path

import numpy as np
import nibabel as nib
import pandas as pd
from scipy import stats

logging.disable(logging.INFO)
BASE = Path(__file__).resolve().parent                      # analysis/
REPO = BASE.parent                                          # repo root
sys.path.insert(0, str(REPO / "sh_needlet_computation"))    # sh_needlet_core, invariant_needlet
sys.path.insert(0, str(BASE))                               # sibling analysis modules
import sh_needlet_core as core          # noqa: E402
from invariant_needlet import invariant_coherence  # noqa: E402

ZIP_ROOT = Path(os.environ.get("HCPA_ZIP_DIR", "H:/"))   # dir holding *DiffusionRecommended.zip
ATLAS_FA = BASE / "atlases" / "JHU-ICBM-FA-1mm.nii.gz"
ATLAS_LAB = BASE / "atlases" / "JHU-ICBM-labels-1mm.nii.gz"
CR_LABELS = [23, 24, 25, 26, 27, 28]   # bilateral ACR/SCR/PCR = CR_all
SHELL, TOL = 1500, 150
N_DEFAULT = 24


def clean_age(s):
    return pd.to_numeric(pd.Series(s).astype(str).str.split().str[0].str.rstrip("+"),
                         errors="coerce")


def pick_subjects(n):
    df = pd.read_csv(BASE / "HCP" / "cr_metrics_long_b1500_n1379.csv")
    d = df[df.ROI == "CR_all"].drop_duplicates("Subject_ID").copy()
    d["age"] = clean_age(d["Age"])
    d["sexn"] = (d.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    zips = {p.name.split("_")[0]: p for p in ZIP_ROOT.glob("*DiffusionRecommended.zip")}
    d = d[d.Subject_ID.astype(str).isin(zips)].dropna(subset=["age"])
    d = d.sort_values("age")
    # even spread across the age range
    take = np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int)
    sel = d.iloc[np.unique(take)]
    return [(r.Subject_ID, r.age, r.sexn, zips[str(r.Subject_ID)],
             r.gamma_avg_mean) for r in sel.itertuples()]


def extract(zip_path, tmp):
    # T1w/Diffusion/bvecs is the final eddy-rotated, ACPC-aligned bvecs matching the
    # eddy-combined data.nii.gz (the eddylogs rotated_bvecs are pre-combination).
    want = ["T1w/Diffusion/data.nii.gz", "T1w/Diffusion/bvals",
            "T1w/Diffusion/bvecs", "T1w/Diffusion/nodif_brain_mask.nii.gz"]
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for w in want:
            match = [n for n in names if n.endswith(w)]
            if not match:
                return None
            dest = Path(tmp) / Path(w).name
            with z.open(match[0]) as src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
            out[Path(w).name] = dest
    return out


def fa_map(dwi, bvals, bvecs, mask):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    gtab = gradient_table(bvals, bvecs)
    ten = TensorModel(gtab)
    fit = ten.fit(dwi, mask=mask)
    return np.nan_to_num(fit.fa)


def process(sid, zip_path, tmp):
    f = extract(zip_path, tmp)
    if f is None:
        return None, "extract failed"
    img = nib.load(str(f["data.nii.gz"]))
    dwi = np.asarray(img.dataobj, dtype=np.float32)
    bvals = np.loadtxt(f["bvals"])
    bvecs = np.loadtxt(f["bvecs"])
    if bvecs.shape[0] != 3:
        bvecs = bvecs.T
    mask = np.asarray(nib.load(str(f["nodif_brain_mask.nii.gz"])).dataobj) > 0
    keep = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
    dwi, bvals, bvecs = dwi[..., keep], bvals[keep], bvecs[:, keep]

    from scipy.ndimage import binary_erosion
    fa = fa_map(dwi, bvals, bvecs, mask)
    wm = mask & (fa > 0.2)
    sh, nc = core.compute_spherical_harmonics_decomposition(dwi, bvals, bvecs, wm, 6)
    nlc, npl = core.compute_needlet_coefficients(sh, 6, 2.0, 3)
    g_orig = core.compute_needlet_entropy_metrics(nlc, npl, mask=wm)["gamma_avg"]
    g_inv = invariant_coherence(sh, mask=wm)

    # Registration-free deep-WM ROI (corona-radiata / centrum-semiovale territory):
    # high-FA voxels, brain mask eroded to drop cortical/peripheral WM, restricted to
    # the supratentorial slab (upper 45% in z of the brain's extent). ACPC-aligned data.
    core_mask = binary_erosion(mask, iterations=6)
    zs = np.where(mask.any(axis=(0, 1)))[0]
    z_lo = int(zs.min() + 0.55 * (zs.max() - zs.min()))
    slab = np.zeros_like(mask); slab[:, :, z_lo:] = True
    roi = core_mask & slab & (fa > 0.4)
    if roi.sum() < 300:
        return None, f"deep-WM ROI too small ({int(roi.sum())})"
    return dict(gamma_orig=float(g_orig[roi].mean()),
                gamma_inv=float(g_inv[roi].mean()),
                fa_mean=float(fa[roi].mean()), nvox=int(roi.sum()), reg_q=np.nan), "ok"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_DEFAULT
    subs = pick_subjects(n)
    print(f"processing {len(subs)} age-spanning subjects (b={SHELL})...", flush=True)
    rows = []
    for i, (sid, age, sexn, zp, g_cohort) in enumerate(subs, 1):
        tmp = tempfile.mkdtemp(prefix=f"rinv_{sid}_")
        try:
            res, msg = process(sid, zp, tmp)
        except Exception as e:
            res, msg = None, f"error: {e}"
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if res:
            res.update(Subject_ID=sid, age=age, sexn=sexn, gamma_cohort=g_cohort)
            rows.append(res)
            print(f"  [{i}/{len(subs)}] {sid} age={age:.0f} "
                  f"g_orig={res['gamma_orig']:.4f} g_inv={res['gamma_inv']:.4f} "
                  f"regQ={res['reg_q']:.2f}", flush=True)
        else:
            print(f"  [{i}/{len(subs)}] {sid} SKIP: {msg}", flush=True)

    df = pd.DataFrame(rows)
    out = BASE / "HCP" / "rotation_invariance_cohort.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out} ({len(df)} subjects)")
    if len(df) >= 8:
        def partial(y):
            X = np.column_stack([np.ones(len(df)), df.sexn])
            res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]
            return stats.pearsonr(res(y.values), res(df.age.values))
        for name, col in [("original gamma (recomputed)", "gamma_orig"),
                          ("INVARIANT gamma", "gamma_inv"),
                          ("original gamma (cohort CSV)", "gamma_cohort")]:
            r, p = partial(df[col])
            print(f"  age-r {name:<28}= {r:+.3f}  (p={p:.1e}, n={len(df)})")
        rr = np.corrcoef(df.gamma_orig, df.gamma_inv)[0, 1]
        print(f"  corr(original, invariant) gamma across subjects = {rr:+.3f}")
        rc = np.corrcoef(df.gamma_orig, df.gamma_cohort)[0, 1]
        print(f"  corr(recomputed, cohort) original gamma = {rc:+.3f}  (pipeline sanity)")


if __name__ == "__main__":
    main()
