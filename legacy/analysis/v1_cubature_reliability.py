"""Two-registration reliability of the cubature versus the integral needlet coherence, V1 scans.

The paper's coherence gamma is the integral (rotation-invariant) form. The natural first construction
reads gamma off a fixed cubature grid, which is only rotation-robust: its value depends on how the
voxel's profile sits relative to the grid, so a region mean can shift with registration. This script
measures that directly. For the 50 screen participants of the V1 rerun it registers the JHU labels
twice, exactly as analysis/v1_cohort.py does (FLIRT+FNIRT, and FLIRT alone), and correlates each
region mean across participants between the two registrations, for FA, R_aniso, H_SH, the integral
coherence gamma_inv, and the cubature coherence gamma_cubature. b = 1500 shell, seven core regions.

The FA, R_aniso, H_SH, and gamma_inv correlations repeat the reliability table (HCP/v1_screen.csv),
which is printed alongside as a consistency check.

Outputs:
  HCP/v1_cubature_reliability.csv           participant x registration x region means (participant-level,
                                            keep out of any public repo)
  HCP/v1_cubature_reliability_summary.csv   per-region correlations (aggregate)
Usage: MODELLIGHT_DATA=<dir holding HCP/> RAWDWI_ROOT=<V1 zips> python v1_cubature_reliability.py [n_workers]
       python v1_cubature_reliability.py --summary      # recompute the summary from the per-participant file
"""
import os
import sys
import shutil
import tempfile
import warnings
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "sh_needlet_computation"))
sys.path.insert(0, str(BASE))
from v1_cohort import extract, tensor_maps, ATLAS_FA, ATLAS_LAB, ZIPROOT, SCRATCH, HCP, TOL, ORDER  # noqa: E402

OUT = HCP / "v1_cubature_reliability.csv"
SUMMARY = HCP / "v1_cubature_reliability_summary.csv"
SHELL = 1500
ROIS = {"CR_all": [23, 24, 25, 26, 27, 28], "ACR": [23, 24], "SCR": [25, 26], "PCR": [27, 28],
        "Genu": [3], "Body": [4], "Splenium": [5]}
SCREEN_NAME = {"Genu": "GCC", "Body": "BCC", "Splenium": "SCC"}
DESC = ["FA", "R_aniso", "H_SH_bp", "gamma_inv", "gamma_cubature"]
ALL_LABELS = sorted({L for v in ROIS.values() for L in v})


def one(args):
    sid, age = args
    import nibabel as nib
    import sh_needlet_core as core
    core.FSL_FNIRT_CONFIG_OK = True
    import invariant_needlet as inv
    tmp = tempfile.mkdtemp(prefix=f"cub_{sid}_", dir=SCRATCH)
    try:
        f = extract(ZIPROOT / f"{sid}_V1_MR_DiffusionRecommended.zip", tmp)
        if f is None:
            return [{"Subject_ID": sid, "error": "extract"}]
        img = nib.load(str(f["data.nii.gz"]))
        dwi = np.asarray(img.dataobj, np.float32)
        bvals = np.loadtxt(f["bvals"]); bvecs = np.loadtxt(f["bvecs"])
        if bvecs.shape[0] != 3:
            bvecs = bvecs.T
        mask = np.asarray(nib.load(str(f["mask.nii.gz"])).dataobj) > 0
        sel = (bvals < 50) | (np.abs(bvals - SHELL) <= TOL)
        dwi, bvals, bvecs = dwi[..., sel], bvals[sel], bvecs[:, sel]
        # registration input identical to v1_cohort.py: OLS tensor FA from the b=1500 shell
        fa_reg = tensor_maps(dwi, bvals, bvecs, mask, method="OLS")["fa"]
        fap = Path(tmp) / "fa.nii.gz"; mp = Path(tmp) / "m.nii.gz"
        nib.save(nib.Nifti1Image(fa_reg.astype(np.float32), img.affine, img.header), str(fap))
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), img.affine, img.header), str(mp))
        labs = {}
        for name, nonlin in [("nonlin", True), ("lin", False)]:
            reg = core.register_atlas_to_subject(fap, ATLAS_FA, ATLAS_LAB, Path(tmp) / f"atlas_{name}",
                                                 use_nonlinear=nonlin, brain_mask_path=mp)
            labs[name] = np.asarray(nib.load(str(reg["labels"])).dataobj).astype(int)
        union = np.zeros(mask.shape, bool)
        for lab in labs.values():
            union |= np.isin(lab, ALL_LABELS)
        union &= mask
        xs, ys, zs = np.where(union)
        sl = tuple(slice(max(0, v.min() - 2), v.max() + 3) for v in (xs, ys, zs))
        d = np.ascontiguousarray(dwi[sl]); del dwi
        roi = union[sl]
        sh, _ = core.compute_spherical_harmonics_decomposition(d, bvals, bvecs, roi, ORDER)
        bp = inv.sh_bandpower_invariants(sh, mask=roi)
        ni = inv.invariant_needlet_descriptors(sh, mask=roi)
        nlc, npl = core.compute_needlet_coefficients(sh, ORDER, 2.0, 3)
        nlm = core.compute_needlet_entropy_metrics(nlc, npl, mask=roi)
        maps = {"FA": tensor_maps(d, bvals, bvecs, roi)["fa"], "R_aniso": bp["R_aniso"],
                "H_SH_bp": bp["H_SH_bp"], "gamma_inv": ni["gamma_inv"], "gamma_cubature": nlm["gamma_avg"]}
        rows = []
        for regname, lab in labs.items():
            lab = lab[sl]
            for roi_name, L in ROIS.items():
                s = np.isin(lab, L) & roi
                row = dict(Subject_ID=sid, age=age, reg=regname, ROI=roi_name, nvox=int(s.sum()))
                for k, arr in maps.items():
                    row[k] = float(np.nanmean(arr[s])) if s.any() else np.nan
                rows.append(row)
        return rows
    except Exception as e:
        return [{"Subject_ID": sid, "error": f"{type(e).__name__}: {e}"}]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarize():
    m = pd.read_csv(OUT)
    a = m[m.reg == "nonlin"].set_index(["Subject_ID", "ROI"]); b = m[m.reg == "lin"].set_index(["Subject_ID", "ROI"])
    j = a[DESC].join(b[DESC], lsuffix="_n", rsuffix="_l", how="inner")
    rows = []
    for roi in ROIS:
        s = j.xs(roi, level="ROI").dropna()
        rec = dict(ROI=roi, n=len(s))
        for c in DESC:
            rec[f"r_{c}"] = float(np.corrcoef(s[f"{c}_n"], s[f"{c}_l"])[0, 1])
        rows.append(rec)
    S = pd.DataFrame(rows)
    S.to_csv(SUMMARY, index=False)
    print(f"wrote {SUMMARY}\n")
    print("two-registration correlation (FLIRT+FNIRT vs FLIRT), b=1500")
    print(S.round(3).to_string(index=False))
    scr = HCP / "v1_screen.csv"
    if scr.exists():
        t = pd.read_csv(scr).set_index("tract")
        print("\nconsistency with the reliability table (v1_screen.csv): max |difference| per descriptor")
        for c in ["FA", "R_aniso", "H_SH_bp", "gamma_inv"]:
            diff = max(abs(S.set_index("ROI").loc[r, f"r_{c}"] - t.loc[SCREEN_NAME.get(r, r), f"r_{c}"]) for r in ROIS)
            print(f"  {c:<10} {diff:.4f}")


def main():
    if "--summary" in sys.argv:
        summarize()
        return
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    V = pd.read_csv(HCP / "v1_cohort.csv", usecols=["Subject_ID", "age", "reg"])
    scr = V[V.reg == "lin"].drop_duplicates("Subject_ID")[["Subject_ID", "age"]]
    done = set(pd.read_csv(OUT, usecols=["Subject_ID"]).Subject_ID.astype(str)) if OUT.exists() else set()
    jobs = [(r.Subject_ID, r.age) for r in scr.itertuples() if str(r.Subject_ID) not in done]
    print(f"screen participants {len(scr)}, done {len(done)}, todo {len(jobs)}, workers {workers}", flush=True)
    errf = OUT.with_name(OUT.stem + "_errors.csv")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, fu in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
            rows = fu.result()
            err = rows[0].get("error", "") if rows else "no rows"
            if err:
                pd.DataFrame([{"Subject_ID": rows[0].get("Subject_ID", ""), "error": err}]).to_csv(
                    errf, mode="a", header=not errf.exists(), index=False)
            else:
                pd.DataFrame(rows).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(f"[{i}/{len(jobs)}] {rows[0].get('Subject_ID', '')} {err}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
