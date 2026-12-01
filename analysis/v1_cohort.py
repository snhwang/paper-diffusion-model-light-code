"""V1 rerun of the model-light ROI cohort: one scan per participant (the V1 baseline visit),
both shells, one atlas registration per scan, all 48 JHU ICBM-DTI-81 labels.

Why: the earlier invariant recompute took "the first zip found" per subject on exFAT drives,
whose directory order is creation order, so it processed follow-up visits for most subjects
while ages and covariates came from other visits. This rerun reads the V1 zip explicitly from
the NTFS stage and takes everything (descriptors, tensor metrics, SNR, motion, outliers) from
that one scan, with age at V1 from the AABC records.

Per subject:
  - covariates from the same zip: framewise motion (mean of eddy_restricted_movement_rms col 2,
    relative to the previous volume) and eddy outlier fraction (flagged slices / all slices)
  - FA from the b=1500 shell for registration; JHU labels registered to the scan with FSL
    FLIRT+FNIRT (one registration serves both shells). Screen subjects also get a FLIRT-only
    registration, for the two-registration reproducibility screen of every label.
  - per shell: order-6 SH fit of S/S0, band-power invariants (R_aniso, H_SH_bp, H_aniso_bp,
    CDCI_bp, PR_aniso_bp, E2_frac, Ege4_frac), integral needlet coherence (gamma_inv and scales
    0-2), tensor FA/MD/AD/RD, SH-fit residual SD of S/S0; and b0 temporal SNR (shell-independent)
  - ROI mean of each map in every JHU label (label AND brain mask, no FA threshold), with nvox,
    so composite ROIs are exact voxel-weighted means of their labels.

Output (long, resumable): HCP/v1_cohort.csv, one row per subject x registration x shell x label.
Usage: python v1_cohort.py [n_subjects|all] [n_workers]     (defaults: all, 4)
Env: MODELLIGHT_DATA, RAWDWI_ROOT (dir of <id>_V1_MR_DiffusionRecommended.zip), ATLAS_DIR, SCRATCH_DIR,
     V1_OUT_CSV, V1_N_SCREEN (50). Output is participant-level: keep it out of any public repo (AABC DUT).
"""
import os
import sys
import shutil
import tempfile
import zipfile
import warnings
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent                      # analysis/
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))  # sh_needlet_core, invariant_needlet
# Data root (see README): MODELLIGHT_DATA/HCP holds the cohort CSVs. Raw DiffusionRecommended zips
# are read from RAWDWI_ROOT. JHU atlases come from ATLAS_DIR (default = FSL's JHU atlas dir).
HCP = Path(os.environ.get("MODELLIGHT_DATA", ".")) / "HCP"
ATLAS_DIR = Path(os.environ.get("ATLAS_DIR", str(Path(os.environ.get("FSLDIR", "/usr/share/fsl")) / "data" / "atlases" / "JHU")))

ATLAS_FA = ATLAS_DIR / "JHU-ICBM-FA-1mm.nii.gz"
ATLAS_LAB = ATLAS_DIR / "JHU-ICBM-labels-1mm.nii.gz"
OUT = Path(os.environ.get("V1_OUT_CSV", str(HCP / "v1_cohort.csv")))
ZIPROOT = Path(os.environ.get("RAWDWI_ROOT", "."))
SCRATCH = os.environ.get("SCRATCH_DIR") or None
N_SCREEN = int(os.environ.get("V1_N_SCREEN", "50"))
# Cohort list (subject ID + sex): the Step 2 manifest. As run, the list was read from the older ROI table
# HCP/cr_metrics_long_b1500_n1379.csv (CR_all rows), which holds the identical 1,379 subjects and sexes.
MANIFEST = HCP / "manifest_n1379_b1500.tsv"
COHORT = HCP / "cr_metrics_long_b1500_n1379.csv"
SHELLS, TOL, ORDER = (1500, 3000), 150, 6
LABELS = list(range(1, 49))
MAPS = ["R_aniso", "H_SH_bp", "H_aniso_bp", "CDCI_bp", "PR_aniso_bp", "E2_frac", "Ege4_frac",
        "gamma_inv", "gamma_inv_scale0", "gamma_inv_scale1", "gamma_inv_scale2",
        "FA", "MD", "AD", "RD", "sigres", "tsnr_b0"]
COLS = ["Subject_ID", "visit", "age", "sexn", "reg", "reg_q", "shell", "label", "nvox",
        "motion_rel", "outlier_frac"] + MAPS
WANT = {"data.nii.gz": "T1w/Diffusion/data.nii.gz", "bvals": "T1w/Diffusion/bvals",
        "bvecs": "T1w/Diffusion/bvecs", "mask.nii.gz": "T1w/Diffusion/nodif_brain_mask.nii.gz",
        "rms": "eddy_restricted_movement_rms", "olmap": "eddy_outlier_map"}


def extract(zp, tmp):
    out = {}
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        for key, suffix in WANT.items():
            m = [n for n in names if n.endswith(suffix)]
            if not m:
                if key in ("rms", "olmap"):
                    continue
                return None
            dest = Path(tmp) / key
            with z.open(m[0]) as src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
            out[key] = dest
    return out


def covariates(f):
    mot, ofr = np.nan, np.nan
    if "rms" in f:
        arr = np.array([[float(x) for x in ln.split()] for ln in f["rms"].read_text().strip().splitlines()])
        mot = float(arr[:, 1].mean())
    if "olmap" in f:
        vals = []
        for ln in f["olmap"].read_text().splitlines():
            p = ln.split()
            if p and all(x in ("0", "1") for x in p):
                vals.extend(int(x) for x in p)
        if vals:
            ofr = sum(vals) / len(vals)
    return mot, ofr


def tensor_maps(dwi, bvals, bvecs, mask, method="WLS"):
    from dipy.core.gradients import gradient_table
    from dipy.reconst.dti import TensorModel
    fit = TensorModel(gradient_table(bvals, bvecs=bvecs.T), fit_method=method).fit(dwi, mask=mask)
    return {k: np.nan_to_num(getattr(fit, k)) for k in ("fa", "md", "ad", "rd")}


def band_fracs(sh):
    c2 = sh.astype(np.float64) ** 2; E, s = [], 0
    for ell in range(0, ORDER + 1, 2):
        n = 2 * ell + 1; E.append(c2[..., s:s + n].sum(-1)); s += n
    E = np.stack(E, -1); Ea = np.maximum(E[..., 1:].sum(-1), 1e-30)
    return E[..., 1] / Ea, (E[..., 2] + E[..., 3]) / Ea


def one(args):
    """One scan. args = (sid, age, sexn, zip path, screen[, visit]). visit defaults to V1 (followup_cohort.py
    passes V2-V4 and screen=False)."""
    sid, age, sexn, zp, screen = args[:5]
    visit = args[5] if len(args) > 5 else "V1"
    import nibabel as nib
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True
    import invariant_needlet as inv
    tmp = tempfile.mkdtemp(prefix=f"v1_{sid}_", dir=SCRATCH)
    try:
        f = extract(zp, tmp)
        if f is None:
            return [{"Subject_ID": sid, "error": "extract"}]
        mot, ofr = covariates(f)
        img = nib.load(str(f["data.nii.gz"]))
        dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        b0 = bvals < 50
        s15 = b0 | (np.abs(bvals - 1500) <= TOL)
        fa_reg = tensor_maps(dwi[..., s15], bvals[s15], bvecs[:, s15], mask, method="OLS")["fa"]   # registration only
        fap = Path(tmp) / "fa.nii.gz"; mp = Path(tmp) / "m.nii.gz"
        nib.save(nib.Nifti1Image(fa_reg.astype(np.float32), img.affine, img.header), str(fap))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))
        labs, regq = {}, {}
        for name, nonlin in [("nonlin", True)] + ([("lin", False)] if screen else []):
            reg = core.register_atlas_to_subject(fap, ATLAS_FA, ATLAS_LAB, Path(tmp) / f"atlas_{name}",
                                                 use_nonlinear=nonlin, brain_mask_path=mp)
            labs[name] = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
            regq[name] = float(reg.get("quality", np.nan))
        union = np.zeros(mask.shape, bool)
        for lab in labs.values():
            union |= np.isin(lab, LABELS)
        union &= mask
        if union.sum() < 1000:
            return [{"Subject_ID": sid, "error": f"label union too small ({int(union.sum())})"}]
        xs, ys, zs = np.where(union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        dwi_c = np.ascontiguousarray(dwi[sl]); del dwi
        roi_c = union[sl]; labs_c = {k: v[sl] for k, v in labs.items()}

        s0 = dwi_c[..., b0].mean(-1); sd0 = dwi_c[..., b0].std(-1, ddof=1)
        tsnr = np.where((s0 > 0) & (sd0 > 0), s0 / np.where(sd0 > 0, sd0, 1), np.nan)
        maps = {}
        for shell in SHELLS:
            sel = b0 | (np.abs(bvals - shell) <= TOL)
            d, bv, bvec = dwi_c[..., sel], bvals[sel], bvecs[:, sel]
            sh, _ = core.compute_spherical_harmonics_decomposition(d, bv, bvec, roi_c, ORDER)
            bp = inv.sh_bandpower_invariants(sh, mask=roi_c)
            ni = inv.invariant_needlet_descriptors(sh, mask=roi_c)
            e2f, eg4 = band_fracs(sh)
            ten = tensor_maps(d, bv, bvec, roi_c)
            dw = ~(bv < 50)
            B = inv._real_sh_basis(bvec[:, dw].T, ORDER).astype(np.float64)
            y = d[roi_c][:, dw].astype(np.float64) / np.maximum(s0[roi_c], 1e-6)[:, None]
            res = y - (y @ np.linalg.pinv(B).T) @ B.T
            sres = np.full(roi_c.shape, np.nan); sres[roi_c] = np.sqrt((res ** 2).sum(1) / (dw.sum() - B.shape[1]))
            maps[shell] = {"R_aniso": bp["R_aniso"], "H_SH_bp": bp["H_SH_bp"], "H_aniso_bp": bp["H_aniso_bp"],
                           "CDCI_bp": bp["CDCI_bp"], "PR_aniso_bp": bp["PR_aniso_bp"],
                           "E2_frac": e2f, "Ege4_frac": eg4,
                           "gamma_inv": ni["gamma_inv"], "gamma_inv_scale0": ni["gamma_inv_scale0"],
                           "gamma_inv_scale1": ni["gamma_inv_scale1"], "gamma_inv_scale2": ni["gamma_inv_scale2"],
                           "FA": ten["fa"], "MD": ten["md"], "AD": ten["ad"], "RD": ten["rd"],
                           "sigres": sres, "tsnr_b0": tsnr}
        rows = []
        for regname, lab_c in labs_c.items():
            for L in LABELS:
                selL = (lab_c == L) & roi_c
                n = int(selL.sum())
                if n < 10:
                    continue
                for shell in SHELLS:
                    row = dict(Subject_ID=sid, visit=visit, age=age, sexn=sexn, reg=regname, reg_q=regq[regname],
                               shell=shell, label=L, nvox=n, motion_rel=mot, outlier_frac=ofr)
                    for k, arr in maps[shell].items():
                        row[k] = float(np.nanmean(arr[selL]))
                    rows.append(row)
        return rows
    except Exception as e:
        return [{"Subject_ID": sid, "error": f"{type(e).__name__}: {e}"}]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def v1_ages():
    import glob
    a = pd.read_csv(sorted(glob.glob(str(HCP / "AABC2_subjects_*.csv")))[-1], low_memory=False)
    a = a[a.id_event.astype(str).str.endswith("_V1")].copy()
    a["Subject_ID"] = a.id_event.str.rsplit("_", n=1).str[0]
    a["age"] = pd.to_numeric(a.age_open.astype(str).str.split().str[0].str.rstrip("+"), errors="coerce")
    return a.drop_duplicates("Subject_ID").set_index("Subject_ID")["age"]


def check_atlas():
    """The analysis uses the 48-label JHU ICBM-DTI-81 label file. Recent FSL releases (e.g. 6.0.7) ship a
    50-label version whose labels 45-50 are renumbered (1-44 are identical), so stop if labels exceed 48."""
    import nibabel as nib
    top = int(np.asarray(nib.load(str(ATLAS_LAB)).dataobj).max())
    if top != 48:
        raise SystemExit(f"{ATLAS_LAB} has labels up to {top}. The analysis expects the 48-label "
                         "JHU ICBM-DTI-81 file (see README, 'Reference images').")


def main():
    check_atlas()
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    if MANIFEST.exists():
        c = pd.read_csv(MANIFEST, sep="	").rename(columns={"subject_id": "Subject_ID", "sex": "Sex"})
        c = c.drop_duplicates("Subject_ID")
    else:
        c = pd.read_csv(COHORT)
        c = c[c.ROI == "CR_all"].drop_duplicates("Subject_ID")
    c["sexn"] = (c.Sex.astype(str).str.upper().str[0] == "M").astype(float)
    ages = v1_ages()
    c["age"] = c.Subject_ID.map(ages)
    c["zip"] = [ZIPROOT / f"{s}_V1_MR_DiffusionRecommended.zip" for s in c.Subject_ID]
    ok = c.zip.map(lambda p: p.exists() and p.stat().st_size > 100e6) & c.age.notna()
    print(f"cohort {len(c)}: V1 zip + V1 age available for {int(ok.sum())}; excluded {sorted(c[~ok].Subject_ID)}", flush=True)
    c = c[ok].sort_values("age").reset_index(drop=True)
    scr = set(c.iloc[np.linspace(0, len(c) - 1, N_SCREEN).round().astype(int)].Subject_ID) if N_SCREEN else set()
    done = set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID.astype(str)) if OUT.exists() else set()
    jobs = [(r.Subject_ID, r.age, r.sexn, str(r.zip), r.Subject_ID in scr) for r in c.itertuples()
            if r.Subject_ID not in done]
    jobs.sort(key=lambda j: not j[4])                    # screen subjects first
    if n:
        jobs = jobs[:n]
    print(f"screen subjects={len(scr)} done={len(done)} todo={len(jobs)} workers={workers}", flush=True)
    errf = OUT.with_name(OUT.stem + "_errors.csv")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                pd.DataFrame([{"Subject_ID": rows[0].get("Subject_ID") if rows else "", "error": err}]).to_csv(
                    errf, mode="a", header=not errf.exists(), index=False)
            else:
                pd.DataFrame(rows).reindex(columns=COLS).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            if i % 10 == 0 or err:
                print(f"[{i}/{len(jobs)}] {rows[0].get('Subject_ID') if rows else ''} {err}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
